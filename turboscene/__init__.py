"""TurboScene: Universal scene compiler and render accelerator for Blender."""

from .config import (
    BounceConfig,
    CompileConfig,
    DeduplicateConfig,
    LodConfig,
    ShaderConfig,
    get_profile_config,
)
from .report import CompileReport, SceneMetrics

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "BounceConfig",
    "CompileConfig",
    "CompileReport",
    "DeduplicateConfig",
    "LodConfig",
    "SceneMetrics",
    "ShaderConfig",
    "get_profile_config",
]
