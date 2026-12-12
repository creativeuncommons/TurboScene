"""Photoreal Cycles film and archviz flythrough profile."""

from __future__ import annotations

from ..config import BounceConfig, CompileConfig, DeduplicateConfig, LodConfig, ShaderConfig


def build_film_config() -> CompileConfig:
    """Returns the balanced photoreal Cycles animation preset."""
    return CompileConfig(
        profile="film",
        bounces=BounceConfig(
            samples=96,
            adaptive_threshold=0.03,
            use_adaptive_sampling=True,
            use_persistent_data=True,
            use_light_tree=True,
            max_bounces=8,
            diffuse_bounces=3,
            glossy_bounces=4,
            transmission_bounces=6,
            transparent_max_bounces=24,
            volume_bounces=0,
            volume_step_rate=2.0,
            volume_max_steps=128,
            volume_biased=True,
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
            camera_spline_lod=True,
            distant_px_threshold=24.0,
            off_frustum_decimate_ratio=0.25,
            generate_gamedev_lods=False,
        ),
        shader=ShaderConfig(
            optimize_arch_glass=True,
            force_glass=False,
            optimize_water=True,
            optimize_foliage=True,
            tune_volumetrics=True,
            skip_cycles_hacks_on_export_glb=False,
            validate_uv_bake=False,
            auto_create_uv_bake=False,
        ),
    )
