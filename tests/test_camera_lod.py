"""Unit tests for camera-spline perspective projection and shadow-safe LOD."""

import unittest

from turboscene.config import LodConfig
from turboscene.core.camera_lod import (
    CameraSample,
    ObjectBounds,
    plan_camera_spline_lod,
    project_aabb_screen_px,
)
from turboscene.core.mesh_signature import IDENTITY_MAT4


def _simple_ortho_proj(scale_x=1.0, scale_y=1.0):
    # Maps [-1/scale_x, 1/scale_x] x [-1/scale_y, 1/scale_y] to NDC [-1, 1]
    return (
        (scale_x, 0.0, 0.0, 0.0),
        (0.0, scale_y, 0.0, 0.0),
        (0.0, 0.0, -0.01, 0.0),
        (0.0, 0.0, 0.0, 1.0),
    )


def _simple_persp_proj(focal=2.0):
    # Camera looks down -Z; clip w = -z
    return (
        (focal, 0.0, 0.0, 0.0),
        (0.0, focal, 0.0, 0.0),
        (0.0, 0.0, -1.0, -0.2),
        (0.0, 0.0, -1.0, 0.0),
    )


class TestCameraLod(unittest.TestCase):
    def test_near_vs_distant_vs_off_frustum_decisions(self):
        cam = CameraSample(
            frame=1,
            view_matrix_4x4=IDENTITY_MAT4,
            proj_matrix_4x4=_simple_persp_proj(focal=2.0),
            res_x=1920,
            res_y=1080,
        )
        cfg = LodConfig(distant_px_threshold=24.0, off_frustum_decimate_ratio=0.25)

        bounds = [
            # Close large hero object at z=-5
            ObjectBounds("Hero_Arch", (-1.0, -1.0, -6.0), (1.0, 1.0, -4.0), poly_count=5000, subsurf_levels=2),
            # Very distant tiny trim at z=-250 (size 0.5 -> ~7 px)
            ObjectBounds("Distant_Finial", (-0.25, -0.25, -250.5), (0.25, 0.25, -250.0), poly_count=800, subsurf_levels=2),
            # Behind camera at z=+5 -> off-frustum, must become shadow/reflection proxy
            ObjectBounds("Behind_Roof", (-2.0, -2.0, 4.0), (2.0, 2.0, 8.0), poly_count=2000, subsurf_levels=1),
            # Protected object behind camera must remain untouched
            ObjectBounds("Protected_Rig", (-1.0, -1.0, 4.0), (1.0, 1.0, 6.0), poly_count=1000, subsurf_levels=2, protected=True),
        ]

        decisions = {d.object_name: d for d in plan_camera_spline_lod(bounds, [cam], cfg)}

        hero = decisions["Hero_Arch"]
        self.assertTrue(hero.in_frustum_ever)
        self.assertTrue(hero.visible_camera)
        self.assertEqual(hero.decimate_ratio, 1.0)
        self.assertEqual(hero.subsurf_cap, 2)

        dist = decisions["Distant_Finial"]
        self.assertTrue(dist.in_frustum_ever)
        self.assertTrue(dist.visible_camera)
        self.assertLess(dist.max_screen_px, 24.0)
        self.assertGreaterEqual(dist.decimate_ratio, 0.15)
        self.assertLessEqual(dist.decimate_ratio, 0.75)
        self.assertEqual(dist.subsurf_cap, 0)

        behind = decisions["Behind_Roof"]
        self.assertFalse(behind.in_frustum_ever)
        self.assertFalse(behind.visible_camera)
        self.assertEqual(behind.decimate_ratio, 0.25)
        self.assertEqual(behind.subsurf_cap, 0)
        self.assertEqual(behind.reason, "off_frustum_shadow_proxy")

        prot = decisions["Protected_Rig"]
        self.assertTrue(prot.visible_camera)
        self.assertEqual(prot.decimate_ratio, 1.0)
        self.assertEqual(prot.reason, "protected")

    def test_off_side_frustum_object_excluded(self):
        cam = CameraSample(
            frame=1,
            view_matrix_4x4=IDENTITY_MAT4,
            proj_matrix_4x4=_simple_ortho_proj(1.0, 1.0),
            res_x=1000,
            res_y=1000,
        )
        in_f, px = project_aabb_screen_px((5.0, 5.0, -5.0), (6.0, 6.0, -4.0), cam)
        self.assertFalse(in_f)
        self.assertEqual(px, 0.0)

    def test_near_plane_straddling_aabb_remains_in_frustum(self):
        cam = CameraSample(
            frame=1,
            view_matrix_4x4=IDENTITY_MAT4,
            proj_matrix_4x4=_simple_persp_proj(focal=2.0),
            res_x=1920,
            res_y=1080,
        )
        cfg = LodConfig(distant_px_threshold=24.0, off_frustum_decimate_ratio=0.25)
        bounds = [ObjectBounds("Long_Floor", (-5.0, -2.0, -5.0), (5.0, 0.0, 2.0), poly_count=500, subsurf_levels=1)]
        decs = plan_camera_spline_lod(bounds, [cam], cfg)
        self.assertEqual(len(decs), 1)
        self.assertTrue(decs[0].in_frustum_ever)
        self.assertTrue(decs[0].visible_camera)
        self.assertEqual(decs[0].decimate_ratio, 1.0)
        self.assertEqual(decs[0].subsurf_cap, 1)


if __name__ == "__main__":
    unittest.main()
