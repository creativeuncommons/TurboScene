"""Unit tests for shader surgery classification and audit scoring."""

import unittest

from turboscene.config import get_profile_config
from turboscene.core.audit_scoring import SceneMetrics, compute_bottleneck_score
from turboscene.core.shader_graph import (
    MaterialDescriptor,
    classify_foliage,
    classify_glass,
    classify_heavy_ao,
    classify_volume,
    classify_volume_detail,
    classify_water,
    plan_shader_surgery,
)


class TestShaderAndAudit(unittest.TestCase):
    def test_thin_arch_glass_vs_thick_solid_glass(self):
        thin_pane = MaterialDescriptor(
            name="Palace_Skylight",
            node_types=("BSDF_PRINCIPLED", "OUTPUT_MATERIAL"),
            transmission_weight=1.0,
            assigned_bbox_dims=((2.0, 0.02, 4.0),),
        )
        ok, reason = classify_glass(thin_pane)
        self.assertTrue(ok)
        self.assertEqual(reason, "thin_architectural_geometry")

        solid_lens = MaterialDescriptor(
            name="Crystal_Orb",
            node_types=("BSDF_GLASS", "OUTPUT_MATERIAL"),
            has_glass_bsdf=True,
            assigned_bbox_dims=((0.45, 0.45, 0.45),),
        )
        ok_solid, reason_solid = classify_glass(solid_lens, force_glass=False)
        self.assertFalse(ok_solid)
        self.assertEqual(reason_solid, "thick_solid_transmissive_excluded")

        ok_forced, _ = classify_glass(solid_lens, force_glass=True)
        self.assertTrue(ok_forced)

    def test_idempotency_skips_already_optimized_glass(self):
        already = MaterialDescriptor(
            name="Palace_Skylight",
            node_types=("GROUP", "OUTPUT_MATERIAL"),
            transmission_weight=1.0,
            has_bt_group=True,
            assigned_bbox_dims=((2.0, 0.02, 4.0),),
        )
        ok, reason = classify_glass(already)
        self.assertFalse(ok)
        self.assertEqual(reason, "already_optimized")

    def test_water_and_volume_classification(self):
        water = MaterialDescriptor(
            name="Sutro_Pool",
            transmission_weight=0.95,
            normal_z_dominance=0.98,
        )
        is_w, _ = classify_water(water)
        self.assertTrue(is_w)

        fog = MaterialDescriptor(name="Cathedral_Haze", node_types=("PRINCIPLED_VOLUME",))
        self.assertTrue(classify_volume(fog))

        homo_fog = MaterialDescriptor(
            name="Conservatory_Haze",
            node_types=("PRINCIPLED_VOLUME",),
            has_volume=True,
            volume_is_homogeneous=True,
        )
        hetero_fog = MaterialDescriptor(
            name="Patchy_Mist",
            node_types=("PRINCIPLED_VOLUME",),
            has_volume=True,
            volume_is_homogeneous=False,
        )
        self.assertEqual(classify_volume_detail(homo_fog), (True, "homogeneous_volume"))
        self.assertEqual(classify_volume_detail(hetero_fog), (True, "heterogeneous_volume"))

    def test_foliage_classification_and_skin_exclusion(self):
        palm = MaterialDescriptor(
            name="Palm_Foliage_Mat",
            node_types=("BSDF_PRINCIPLED",),
            subsurface_weight=0.35,
        )
        ok_palm, reason_palm = classify_foliage(palm)
        self.assertTrue(ok_palm)
        self.assertEqual(reason_palm, "botanical_subsurface_foliage")

        translucent_leaf = MaterialDescriptor(
            name="Ivy_Cutout",
            node_types=("BSDF_TRANSLUCENT", "BSDF_DIFFUSE"),
            has_translucent_bsdf=True,
        )
        ok_trans, reason_trans = classify_foliage(translucent_leaf)
        self.assertTrue(ok_trans)
        self.assertEqual(reason_trans, "translucent_foliage")

        skin = MaterialDescriptor(
            name="Character_Skin_Hero",
            node_types=("BSDF_PRINCIPLED",),
            subsurface_weight=0.4,
        )
        ok_skin, reason_skin = classify_foliage(skin)
        self.assertFalse(ok_skin)
        self.assertEqual(reason_skin, "character_skin_excluded")

        already = MaterialDescriptor(
            name="Palm_Foliage_Mat",
            node_types=("GROUP",),
            has_bt_group=True,
            subsurface_weight=0.35,
        )
        self.assertEqual(classify_foliage(already), (False, "already_optimized"))

        cfg_game = get_profile_config("gamedev")
        actions_game = plan_shader_surgery([palm], "gamedev", cfg_game.shader)
        self.assertNotEqual(actions_game[0].action_type, "foliage")

    def test_gamedev_skips_cycles_hacks_on_glb_materials(self):
        cfg = get_profile_config("gamedev")
        mat_with_uv = MaterialDescriptor(
            name="Cathedral_Window",
            transmission_weight=0.9,
            assigned_bbox_dims=((2.0, 0.02, 4.0),),
            has_uv_bake=True,
            is_export_glb=True,
        )
        mat_no_uv = MaterialDescriptor(
            name="Stone_Trim",
            has_uv_bake=False,
            is_export_glb=True,
        )
        actions = {a.material_name: a for a in plan_shader_surgery([mat_with_uv, mat_no_uv], "gamedev", cfg.shader)}
        self.assertEqual(actions["Cathedral_Window"].action_type, "skip")
        self.assertEqual(actions["Stone_Trim"].action_type, "uv_bake_check")

    def test_bottleneck_score_bounds_and_ordering(self):
        bad = SceneMetrics(
            mesh_objects=1000,
            unique_meshes=1000,
            estimated_duplicate_objects=950,
            evaluated_polygons=1_500_000,
            subsurf_render_modifiers=12,
            unoptimized_glass_materials=3,
            unoptimized_water_materials=1,
            unoptimized_foliage_materials=2,
            volume_materials=1,
            use_persistent_data=False,
            use_adaptive_sampling=False,
            use_light_tree=False,
            volume_bounces=2,
        )
        good = SceneMetrics(
            mesh_objects=1000,
            unique_meshes=12,
            estimated_duplicate_objects=0,
            evaluated_polygons=250_000,
            subsurf_render_modifiers=0,
            unoptimized_glass_materials=0,
            unoptimized_water_materials=0,
            volume_materials=1,
            use_persistent_data=True,
            use_adaptive_sampling=True,
            use_light_tree=True,
            volume_bounces=0,
        )
        bad_score, bad_findings = compute_bottleneck_score(bad)
        good_score, good_findings = compute_bottleneck_score(good)
        self.assertGreaterEqual(bad_score, 75)
        self.assertLessEqual(bad_score, 100)
        self.assertEqual(good_score, 0)
        self.assertEqual(good_findings, [])
        self.assertGreater(len(bad_findings), 3)

    def test_ao_classification_and_scoring(self):
        heavy = MaterialDescriptor(
            name="Weathered_Stone_AO",
            node_types=("AMBIENT_OCCLUSION", "BSDF_PRINCIPLED"),
            has_heavy_ao=True,
            max_ao_samples=8,
        )
        ok, reason = classify_heavy_ao(heavy, max_samples=2)
        self.assertTrue(ok)
        self.assertEqual(reason, "ao_samples_8_ungated")

        cfg = get_profile_config("film")
        actions = plan_shader_surgery([heavy], "film", cfg.shader)
        self.assertEqual(actions[0].action_type, "ao_cull")

        ao_metrics = SceneMetrics(
            heavy_ao_materials=3,
            use_persistent_data=True,
            use_adaptive_sampling=True,
            use_light_tree=True,
        )
        ao_score, ao_findings = compute_bottleneck_score(ao_metrics)
        self.assertEqual(ao_score, 15)
        self.assertTrue(any("Ambient Occlusion" in f for f in ao_findings))


if __name__ == "__main__":
    unittest.main()
