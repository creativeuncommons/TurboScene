"""Pure-Python unit tests for Track B temporal jitter, coordinates, TAAU, and tonemapping."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

from turboscene.temporal.jitter import (
    blender_to_metalfx_motion,
    halton,
    halton_jitter_px,
    jitter_to_blender_shift,
    linear_depth_to_reverse_z,
)
from turboscene.temporal.taau_fallback import upscale_sequence
from turboscene.temporal.tonemap import hdr_to_srgb_uint8, save_hdr_as_png
from turboscene.temporal.upscaler_base import select_upscaler_backend


class TestTemporalMath(unittest.TestCase):
    def test_halton_jitter_bounds_and_periodicity(self):
        self.assertAlmostEqual(halton(1, 2), 0.5)
        self.assertAlmostEqual(halton(2, 2), 0.25)
        self.assertAlmostEqual(halton(1, 3), 1.0 / 3.0)

        seen = []
        for idx in range(16):
            jx, jy = halton_jitter_px(idx, phase_count=16)
            self.assertGreaterEqual(jx, -0.5)
            self.assertLess(jx, 0.5)
            self.assertGreaterEqual(jy, -0.5)
            self.assertLess(jy, 0.5)
            seen.append((jx, jy))
        self.assertEqual(len(set(seen)), 16)
        self.assertEqual(halton_jitter_px(16, phase_count=16), seen[0])

    def test_blender_shift_and_coordinate_conversions(self):
        # 16:9 frame: shift must divide BOTH x and y by max(W, H) = 1920
        sx, sy = jitter_to_blender_shift(0.25, -0.5, 1920, 1080)
        self.assertAlmostEqual(sx, 0.25 / 1920.0)
        self.assertAlmostEqual(sy, -0.5 / 1920.0)

        mx, my = blender_to_metalfx_motion(3.5, -2.0)
        self.assertEqual((mx, my), (3.5, 2.0))

        z = np.array([0.05, 0.1, 1.0, 1e10, np.inf], dtype=np.float32)
        rz = linear_depth_to_reverse_z(z, clip_start=0.1)
        self.assertAlmostEqual(float(rz[0]), 1.0, places=5)
        self.assertAlmostEqual(float(rz[1]), 1.0, places=5)
        self.assertAlmostEqual(float(rz[2]), 0.1, places=5)
        self.assertEqual(float(rz[3]), 0.0)
        self.assertEqual(float(rz[4]), 0.0)

    def test_taau_fallback_and_tonemap_end_to_end(self):
        rw, rh = 64, 36
        tw, th = 128, 72
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            in_dir = tmp_p / "aovs"
            out_dir = tmp_p / "up"
            in_dir.mkdir()

            frames_meta = []
            xs = np.linspace(0.0, 2.0, rw, dtype=np.float32)[None, :, None]
            ys = np.linspace(0.0, 1.5, rh, dtype=np.float32)[:, None, None]

            for f in range(3):
                color = np.zeros((rh, rw, 4), dtype=np.float16)
                shift = f * 0.05
                color[..., 0] = np.clip(xs[..., 0] * 0.4 + shift, 0.0, 4.0).astype(np.float16)
                color[..., 1] = ys[..., 0].astype(np.float16)
                color[..., 2] = 0.25
                color[..., 3] = 1.0

                depth = np.full((rh, rw), 5.0, dtype=np.float32)
                motion = np.zeros((rh, rw, 4), dtype=np.float16)
                motion[..., 0] = 1.0  # dx_prev

                c_name = f"frame_{f:04d}.color.f16"
                d_name = f"frame_{f:04d}.depth.f32"
                m_name = f"frame_{f:04d}.motion.f16"
                color.tofile(in_dir / c_name)
                depth.tofile(in_dir / d_name)
                motion.tofile(in_dir / m_name)

                jx, jy = halton_jitter_px(f)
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

            up_manifest = upscale_sequence(manifest_p, out_dir)
            up_data = json.loads(up_manifest.read_text(encoding="utf-8"))
            self.assertEqual(up_data["backend"], "taau")
            self.assertEqual(up_data["origin"], "top_left")
            self.assertEqual(len(up_data["frames"]), 3)

            f2_path = out_dir / up_data["frames"][2]["color"]
            arr = np.fromfile(f2_path, dtype=np.float16).reshape((th, tw, 4))
            self.assertTrue(np.all(np.isfinite(arr)))
            self.assertGreater(float(np.mean(arr[..., 0])), 0.1)

            srgb = hdr_to_srgb_uint8(arr)
            self.assertEqual(srgb.dtype, np.uint8)
            self.assertEqual(srgb.shape, (th, tw, 3))

            png_p = save_hdr_as_png(f2_path, tw, th, out_dir / "frame_0002.png")
            self.assertTrue(png_p.is_file())
            self.assertGreater(png_p.stat().st_size, 200)

    def test_backend_selection_cross_platform(self):
        with mock.patch("platform.system", return_value="Linux"), mock.patch("shutil.which", return_value=None):
            backend = select_upscaler_backend("auto")
            self.assertEqual(backend.name, "taau")

        with mock.patch("platform.system", return_value="Linux"):
            with self.assertRaises(RuntimeError):
                select_upscaler_backend("metalfx")


if __name__ == "__main__":
    unittest.main()
