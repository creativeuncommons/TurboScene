"""Live macOS MetalFX GPU upscaler and Blender AOV export smoke tests."""

import json
from pathlib import Path
import platform
import shutil
import subprocess
import tempfile
import unittest

import numpy as np

from turboscene.benchmarks.verify_ssim import compare_arrays
from turboscene.cli import find_blender_binary
from turboscene.temporal.jitter import halton_jitter_px
from turboscene.temporal.metalfx_bridge import MetalFXUpscaler, ensure_metalfx_binary
from turboscene.temporal.tonemap import hdr_to_srgb_uint8
from turboscene.temporal.upscaler_base import select_upscaler_backend

_IS_MACOS_WITH_SWIFTC = platform.system() == "Darwin" and shutil.which("swiftc") is not None
_METALFX_AVAILABLE = MetalFXUpscaler().is_available()
_BLENDER_BIN = find_blender_binary()


def _make_synthetic_checker_hdr(w: int, h: int, shift_x: float, shift_y: float) -> np.ndarray:
    xs = (np.arange(w, dtype=np.float32) + shift_x)[None, :]
    ys = (np.arange(h, dtype=np.float32) + shift_y)[:, None]
    r = 0.25 + 0.55 * (0.5 + 0.5 * np.sin(xs * 0.14) * np.cos(ys * 0.14))
    g = np.broadcast_to(0.20 + 0.45 * (ys / float(h)), (h, w))
    b = np.broadcast_to(0.30 + 0.40 * (xs / float(w)), (h, w))
    a = np.ones((h, w), dtype=np.float32)
    return np.stack([r, g, b, a], axis=-1).astype(np.float32)


class TestMetalFXIntegration(unittest.TestCase):
    @unittest.skipUnless(_IS_MACOS_WITH_SWIFTC, "Requires macOS with swiftc")
    def test_metalfx_swift_compiles_and_probe_matches_availability(self):
        exe = ensure_metalfx_binary()
        proc = subprocess.run([str(exe), "--probe"], capture_output=True, text=True, timeout=15, check=False)
        self.assertEqual(proc.returncode == 0, MetalFXUpscaler().is_available())
        if proc.returncode != 0:
            self.assertEqual(select_upscaler_backend("auto").name, "taau")

    @unittest.skipUnless(_METALFX_AVAILABLE, "Requires macOS Apple Silicon GPU with MetalFX support")
    def test_metalfx_compile_and_temporal_upscale(self):
        rw, rh = 160, 90
        tw, th = 320, 180
        scale_x = rw / float(tw)
        scale_y = rh / float(th)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            in_dir = tmp_p / "aovs"
            out_dir = tmp_p / "up"
            in_dir.mkdir()

            frames_meta = []
            # Build 3 steady frames with Halton jitter + ground truth high-res frame 2
            for f in range(3):
                jx, jy = halton_jitter_px(f)
                # Bottom-left input rows
                hi_tl = _make_synthetic_checker_hdr(tw, th, 0.0, 0.0)
                # Sample low-res at jittered positions (top-left Y has -jy)
                xs = ((np.arange(rw, dtype=np.float32) + 0.5 + jx) / scale_x - 0.5)[None, :]
                ys = ((np.arange(rh, dtype=np.float32) + 0.5 - jy) / scale_y - 0.5)[:, None]
                r = 0.25 + 0.55 * (0.5 + 0.5 * np.sin(xs * 0.14) * np.cos(ys * 0.14))
                g = np.broadcast_to(0.20 + 0.45 * (ys / float(th)), (rh, rw))
                b = np.broadcast_to(0.30 + 0.40 * (xs / float(tw)), (rh, rw))
                lo_tl = np.stack([r, g, b, np.ones((rh, rw), dtype=np.float32)], axis=-1).astype(np.float32)
                lo_bl = lo_tl[::-1, :, :]

                depth_bl = np.full((rh, rw), 4.0, dtype=np.float32)
                motion_bl = np.zeros((rh, rw, 4), dtype=np.float16)

                c_name = f"frame_{f:04d}.color.f16"
                d_name = f"frame_{f:04d}.depth.f32"
                m_name = f"frame_{f:04d}.motion.f16"
                lo_bl.astype(np.float16).tofile(in_dir / c_name)
                depth_bl.tofile(in_dir / d_name)
                motion_bl.tofile(in_dir / m_name)
                frames_meta.append(
                    {"frame": f, "color": c_name, "depth": d_name, "motion": m_name, "jitter_x": jx, "jitter_y": jy}
                )

            manifest_p = in_dir / "aov_manifest.json"
            manifest_p.write_text(
                json.dumps(
                    {
                        "render_w": rw,
                        "render_h": rh,
                        "target_w": tw,
                        "target_h": th,
                        "clip_start": 0.1,
                        "frames": frames_meta,
                    }
                ),
                encoding="utf-8",
            )

            backend = select_upscaler_backend("metalfx")
            res = backend.upscale(manifest_p, out_dir)
            self.assertEqual(res.backend, "metalfx")
            self.assertEqual(res.frames_processed, 3)

            up_manifest = json.loads(res.output_manifest.read_text(encoding="utf-8"))
            self.assertEqual(up_manifest["origin"], "top_left")
            f2_arr = np.fromfile(out_dir / up_manifest["frames"][2]["color"], dtype=np.float16).reshape((th, tw, 4))
            self.assertTrue(np.all(np.isfinite(f2_arr)))

            gt_u8 = hdr_to_srgb_uint8(hi_tl)
            up_u8 = hdr_to_srgb_uint8(f2_arr)
            qm = compare_arrays(gt_u8, up_u8)
            self.assertGreaterEqual(qm.ssim, 0.85)

    @unittest.skipUnless(_BLENDER_BIN is not None, "Blender binary not installed locally")
    def test_blender_aov_export_smoke(self):
        repo_root = Path(__file__).resolve().parent.parent
        aov_script = repo_root / "turboscene" / "temporal" / "aov_export.py"

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            blend_p = tmp_p / "tiny.blend"
            aov_dir = tmp_p / "aovs"

            setup_expr = (
                "import bpy; "
                "bpy.ops.wm.read_factory_settings(use_empty=True); "
                "s = bpy.context.scene; "
                "bpy.ops.mesh.primitive_cube_add(location=(0,0,0)); "
                "cam_d = bpy.data.cameras.new('Cam'); cam_o = bpy.data.objects.new('Cam', cam_d); "
                "s.collection.objects.link(cam_o); cam_o.location=(0,-5,2); cam_o.rotation_euler=(1.2,0,0); "
                "s.camera = cam_o; "
                "lt_d = bpy.data.lights.new('Sun', 'SUN'); lt_o = bpy.data.objects.new('Sun', lt_d); "
                "s.collection.objects.link(lt_o); "
                "s.render.engine = 'CYCLES'; s.cycles.samples = 8; "
                "s.render.resolution_x = 320; s.render.resolution_y = 180; "
                f"bpy.ops.wm.save_as_mainfile(filepath={str(blend_p)!r})"
            )
            subprocess.run(
                [_BLENDER_BIN, "-b", "--factory-startup", "--python-exit-code", "1", "--python-expr", setup_expr],
                check=True,
            )

            subprocess.run(
                [
                    _BLENDER_BIN,
                    "-b",
                    str(blend_p),
                    "--python-exit-code",
                    "1",
                    "-P",
                    str(aov_script),
                    "--",
                    "--frames",
                    "1",
                    "--scale",
                    "0.5",
                    "--out-dir",
                    str(aov_dir),
                    "--no-aux",
                ],
                check=True,
            )

            manifest_p = aov_dir / "aov_manifest.json"
            self.assertTrue(manifest_p.is_file())
            data = json.loads(manifest_p.read_text(encoding="utf-8"))
            self.assertEqual(data["render_w"], 160)
            self.assertEqual(data["render_h"], 90)
            self.assertEqual(data["target_w"], 320)
            self.assertEqual(data["target_h"], 180)
            f0 = data["frames"][0]
            color = np.fromfile(aov_dir / f0["color"], dtype=np.float16).reshape((90, 160, 4))
            depth = np.fromfile(aov_dir / f0["depth"], dtype=np.float32).reshape((90, 160))
            motion = np.fromfile(aov_dir / f0["motion"], dtype=np.float16).reshape((90, 160, 4))
            self.assertTrue(np.all(np.isfinite(color)))
            self.assertTrue(np.all(np.isfinite(depth)))
            self.assertTrue(np.all(np.isfinite(motion)))


if __name__ == "__main__":
    unittest.main()
