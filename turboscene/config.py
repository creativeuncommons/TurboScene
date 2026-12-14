"""Configuration dataclasses and profile loader for TurboScene."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict


@dataclass
class BounceConfig:
    """Cycles / EEVEE sampling, bounce, and denoising settings."""

    render_engine: str = "CYCLES"
    samples: int = 128
    adaptive_threshold: float = 0.02
    use_adaptive_sampling: bool = True
    use_persistent_data: bool = True
    use_light_tree: bool = True
    max_bounces: int = 8
    diffuse_bounces: int = 3
    glossy_bounces: int = 4
    transmission_bounces: int = 6
    transparent_max_bounces: int = 24
    volume_bounces: int = 0
    volume_step_rate: float = 2.0
    volume_max_steps: int = 128
    volume_biased: bool = True
    caustics_reflective: bool = False
    caustics_refractive: bool = False
    sample_clamp_indirect: float = 10.0
    denoiser: str = "OPENIMAGEDENOISE"
    denoising_input_passes: str = "RGB_ALBEDO_NORMAL"
    resolution_percentage: int = 100


@dataclass
class DeduplicateConfig:
    """Canonical mesh deduplication and Geometry Nodes instancing settings."""

    enabled: bool = True
    quantize_m: float = 1e-4
    geo_nodes_collapse: bool = False
    gn_collapse_min_cluster: int = 32


@dataclass
class LodConfig:
    """Geometry hygiene, camera-spline LOD, and real-time LOD chain settings."""

    clean_mesh: bool = False
    merge_distance_m: float = 1e-5
    camera_spline_lod: bool = True
    distant_px_threshold: float = 24.0
    off_frustum_decimate_ratio: float = 0.25
    generate_gamedev_lods: bool = False
    lod1_ratio: float = 0.50
    lod2_ratio: float = 0.20


@dataclass
class ShaderConfig:
    """Shader, volumetric, and real-time texture bake settings."""

    optimize_arch_glass: bool = True
    force_glass: bool = False
    optimize_water: bool = True
    optimize_foliage: bool = True
    tune_volumetrics: bool = True
    optimize_ambient_occlusion: bool = True
    ao_max_samples: int = 2
    skip_cycles_hacks_on_export_glb: bool = False
    validate_uv_bake: bool = False
    auto_create_uv_bake: bool = False


@dataclass
class CompileConfig:
    """Top-level compilation configuration for a TurboScene pass."""

    profile: str = "film"
    in_place: bool = False
    export_glb: str = ""
    bounces: BounceConfig = field(default_factory=BounceConfig)
    deduplicate: DeduplicateConfig = field(default_factory=DeduplicateConfig)
    lod: LodConfig = field(default_factory=LodConfig)
    shader: ShaderConfig = field(default_factory=ShaderConfig)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CompileConfig":
        return cls(
            profile=str(data.get("profile", "film")),
            in_place=bool(data.get("in_place", False)),
            export_glb=str(data.get("export_glb", "")),
            bounces=BounceConfig(**dict(data.get("bounces", {}))),
            deduplicate=DeduplicateConfig(**dict(data.get("deduplicate", {}))),
            lod=LodConfig(**dict(data.get("lod", {}))),
            shader=ShaderConfig(**dict(data.get("shader", {}))),
        )


def get_profile_config(profile_name: str) -> CompileConfig:
    """Returns a CompileConfig initialized from a named profile preset."""
    from .profiles import PROFILE_BUILDERS

    key = profile_name.strip().lower()
    if key not in PROFILE_BUILDERS:
        valid = ", ".join(sorted(PROFILE_BUILDERS))
        raise ValueError(f"Unknown profile {profile_name!r}; expected one of: {valid}")
    return PROFILE_BUILDERS[key]()
