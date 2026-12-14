"""Tests for B2 bidirectional frame synthesis, B3 volumetric JBU, and `turboscene render`."""

from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np

from turboscene.benchmarks.verify_ssim import compare_arrays
from turboscene.cli import build_parser, find_blender_binary
from turboscene.temporal.pipeline import run_temporal_pipeline
from turboscene.temporal.tonemap import hdr_to_srgb_uint8
from turboscene.temporal.volumetric_split import composite_volumetric_hdr, joint_bilateral_upsample_volume
from turboscene.temporal.warp_synth import synthesize_midpoint_frame

_BLENDER_BIN = find_blender_binary()


class TestWarpAndVolumetric(unittest.TestCase):
    def test_synthesize_midpoint_frame_moving_box_and_disocclusion(self):
        h, w = 64, 96
        bg_val = np.array([0.2, 0.3, 0.5, 1.0], dtype=np.float32)
        fg_val = np.array([0.9, 0.2, 0.1, 1.0], dtype=np.float32)

        def make_frame(box_x0: int, vx_next: float, vx_prev: float):
            color = np.broadcast_to(bg_val, (h, w, 4)).copy()
            depth = np.full((h, w), 20.0, dtype=np.float32)
            motion = np.zeros((h, w, 4), dtype=np.float32)
            sl = (slice(16, 48), slice(box_x0, box_x0 + 24))
            color[sl] = fg_val
            depth[sl] = 3.0
            # Cycles [dx_prev, dy_prev, dx_next, dy_next]
            motion[sl[0], sl[1], 0] = vx_prev
            motion[sl[0], sl[1], 2] = vx_next
            return color, depth, motion

        # Box moves +4 px per frame: Cycles stores RG = prev - curr = -4, BA = curr - next = -4
        c0, d0, m0 = make_frame(20, vx_next=-4.0, vx_prev=-4.0)
        c_gt, _, _ = make_frame(24, vx_next=-4.0, vx_prev=-4.0)
        c2, d2, m2 = make_frame(28, vx_next=-4.0, vx_prev=-4.0)

        mid, stats = synthesize_midpoint_frame(c0, d0, m0, c2, d2, m2)
        self.assertTrue(np.all(np.isfinite(mid)))
        self.assertGreater(stats["both_valid_pct"], 80.0)

        qm = compare_arrays(hdr_to_srgb_uint8(c_gt), hdr_to_srgb_uint8(mid))
        self.assertGreaterEqual(qm.ssim, 0.95)

    def test_joint_bilateral_upsample_preserves_sharp_depth_edge(self):
        h_lo, w_lo = 16, 32
        h_hi, w_hi = 64, 128

        # Left half is near foreground column (depth=2.0, low haze=0.05)
        # Right half is distant sunlit nave (depth=30.0, bright haze=0.85)
        vol_lo = np.zeros((h_lo, w_lo, 4), dtype=np.float32)
        vol_lo[:, : w_lo // 2, :3] = 0.05
        vol_lo[:, w_lo // 2 :, :3] = 0.85
        vol_lo[..., 3] = 1.0

        d_lo = np.full((h_lo, w_lo), 30.0, dtype=np.float32)
        d_lo[:, : w_lo // 2] = 2.0

        d_hi = np.full((h_hi, w_hi), 30.0, dtype=np.float32)
        d_hi[:, : w_hi // 2] = 2.0

        vol_up = joint_bilateral_upsample_volume(vol_lo, d_lo, d_hi)
        self.assertEqual(vol_up.shape, (h_hi, w_hi, 4))

        # Pixel immediately left of the edge must NOT suffer bright halo bleed
        left_edge_val = float(np.mean(vol_up[:, (w_hi // 2) - 1, :3]))
        right_edge_val = float(np.mean(vol_up[:, (w_hi // 2), :3]))
        self.assertLess(left_edge_val, 0.12)
        self.assertGreater(right_edge_val, 0.78)

        surf = np.full((h_hi, w_hi, 4), 0.2, dtype=np.float32)
        surf[..., 3] = 1.0
        comp = composite_volumetric_hdr(surf, vol_up)
        self.assertAlmostEqual(float(comp[0, 0, 3]), 1.0)
        self.assertGreater(float(comp[0, -1, 0]), float(comp[0, 0, 0]))

    def test_joint_bilateral_upsample_gpu_matches_cpu(self):
        h_lo, w_lo = 64, 64
        h_hi, w_hi = 256, 256
        rng = np.random.default_rng(7)
        vol_lo = rng.uniform(0.0, 1.0, size=(h_lo, w_lo, 4)).astype(np.float32)
        d_lo = np.broadcast_to(np.where(np.arange(w_lo)[None, :] < 32, 3.0, 28.0), (h_lo, w_lo)).astype(np.float32)
        d_hi = np.broadcast_to(np.where(np.arange(w_hi)[None, :] < 128, 3.0, 28.0), (h_hi, w_hi)).astype(np.float32)

        up_cpu = joint_bilateral_upsample_volume(vol_lo, d_lo, d_hi, use_gpu=False)
        up_gpu = joint_bilateral_upsample_volume(vol_lo, d_lo, d_hi, use_gpu=True)
        self.assertTrue(np.allclose(up_gpu, up_cpu, atol=1e-4, rtol=1e-4))

    def test_render_cli_parser(self):
        parser = build_parser()
        ns = parser.parse_args(
            [
                "render",
                "scene.blend",
                "--frames",
                "1..6",
                "--scale",
                "0.67",
                "--frame-stride",
                "2",
                "--quarter-res-volumes",
                "--out-dir",
                "out",
            ]
        )
        self.assertEqual(ns.command, "render")
        self.assertEqual(ns.frame_stride, 2)
        self.assertTrue(ns.quarter_res_volumes)

    @unittest.skipUnless(_BLENDER_BIN is not None, "Blender binary not installed locally")
    def test_end_to_end_5frame_stride2_pipeline_in_blender(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            blend_p = tmp_p / "anim.blend"
            out_dir = tmp_p / "render_out"

            setup_expr = (
                "import bpy; "
                "bpy.ops.wm.read_factory_settings(use_empty=True); "
                "s = bpy.context.scene; "
                "bpy.ops.mesh.primitive_cube_add(location=(-1.0, 0, 0)); "
                "cube = bpy.context.active_object; "
                "cube.location = (-1.0, 0, 0); cube.keyframe_insert('location', frame=1); "
                "cube.location = (1.0, 0, 0); cube.keyframe_insert('location', frame=5); "
                "cam_d = bpy.data.cameras.new('Cam'); cam_o = bpy.data.objects.new('Cam', cam_d); "
                "s.collection.objects.link(cam_o); cam_o.location=(0,-6,2); cam_o.rotation_euler=(1.2,0,0); "
                "s.camera = cam_o; "
                "lt_d = bpy.data.lights.new('Sun', 'SUN'); lt_o = bpy.data.objects.new('Sun', lt_d); "
                "s.collection.objects.link(lt_o); "
                "s.frame_start = 1; s.frame_end = 5; "
                "s.render.engine = 'CYCLES'; s.cycles.samples = 8; "
                "s.render.resolution_x = 320; s.render.resolution_y = 180; "
                f"bpy.ops.wm.save_as_mainfile(filepath={str(blend_p)!r})"
            )
            subprocess.run(
                [_BLENDER_BIN, "-b", "--factory-startup", "--python-exit-code", "1", "--python-expr", setup_expr],
                check=True,
            )

            report = run_temporal_pipeline(
                input_blend=blend_p,
                out_dir=out_dir,
                frames=[1, 2, 3, 4, 5],
                profile="preview",
                scale=0.5,
                upscaler="auto",
                frame_stride=2,
                quarter_res_volumes=False,
                blender_bin=_BLENDER_BIN,
                skip_compile=True,
            )
            self.assertEqual(report["rendered_frames"], [1, 3, 5])
            self.assertEqual(report["total_output_frames"], 5)
            for idx in range(1, 6):
                png_p = out_dir / "frames" / f"frame_{idx:04d}.png"
                self.assertTrue(png_p.is_file())
                self.assertGreater(png_p.stat().st_size, 500)


if __name__ == "__main__":
    unittest.main()
