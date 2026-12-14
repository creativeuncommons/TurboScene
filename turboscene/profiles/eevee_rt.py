"""EEVEE Next ray-traced real-time profile preset (near-instant photoreal previews)."""

from __future__ import annotations

from ..config import BounceConfig, CompileConfig, DeduplicateConfig, LodConfig, ShaderConfig


def build_eevee_rt_config() -> CompileConfig:
    """Returns a CompileConfig targeting Blender 4.2+/5.x EEVEE Next ray-traced GI."""
    return CompileConfig(
        profile="eevee-rt",
        bounces=BounceConfig(
            render_engine="EEVEE_RT",
            samples=32,
            resolution_percentage=100,
            use_persistent_data=True,
        ),
        deduplicate=DeduplicateConfig(
            enabled=True,
            quantize_m=1e-4,
            geo_nodes_collapse=False,
        ),
        lod=LodConfig(
            clean_mesh=False,
            camera_spline_lod=True,
            distant_px_threshold=18.0,
            off_frustum_decimate_ratio=0.35,
        ),
        shader=ShaderConfig(
            optimize_arch_glass=False,
            optimize_water=False,
            optimize_foliage=False,
            tune_volumetrics=False,
            optimize_ambient_occlusion=True,
            ao_max_samples=2,
        ),
    )
