"""Godot / glTF asset instancing, LOD0-2, and texture bake profile."""

from __future__ import annotations

from ..config import BounceConfig, CompileConfig, DeduplicateConfig, LodConfig, ShaderConfig


def build_gamedev_config() -> CompileConfig:
    """Returns the Godot / glTF asset instancing and PBR bake preset."""
    return CompileConfig(
        profile="gamedev",
        bounces=BounceConfig(
            samples=64,
            adaptive_threshold=0.025,
            use_adaptive_sampling=True,
            use_persistent_data=True,
            use_light_tree=True,
            max_bounces=6,
            diffuse_bounces=3,
            glossy_bounces=3,
            transmission_bounces=4,
            transparent_max_bounces=12,
            volume_bounces=0,
            volume_step_rate=2.0,
            volume_max_steps=128,
            volume_biased=False,
            caustics_reflective=False,
            caustics_refractive=False,
            sample_clamp_indirect=10.0,
            denoiser="OPENIMAGEDENOISE",
            denoising_input_passes="RGB_ALBEDO_NORMAL",
            resolution_percentage=100,
        ),
        deduplicate=DeduplicateConfig(
            enabled=True,
            quantize_m=1e-4,
            geo_nodes_collapse=False,
            gn_collapse_min_cluster=32,
        ),
        lod=LodConfig(
            clean_mesh=False,
            camera_spline_lod=False,
            distant_px_threshold=24.0,
            off_frustum_decimate_ratio=0.25,
            generate_gamedev_lods=True,
            lod1_ratio=0.50,
            lod2_ratio=0.20,
        ),
        shader=ShaderConfig(
            optimize_arch_glass=False,
            force_glass=False,
            optimize_water=False,
            optimize_foliage=False,
            tune_volumetrics=True,
            skip_cycles_hacks_on_export_glb=True,
            validate_uv_bake=True,
            auto_create_uv_bake=True,
        ),
    )
