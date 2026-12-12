"""Temporal super-resolution, AOV extraction, and frame synthesis for TurboScene."""

from .jitter import (
    blender_to_metalfx_motion,
    halton,
    halton_jitter_px,
    jitter_to_blender_shift,
    linear_depth_to_reverse_z,
)
from .upscaler_base import UpscalerBackend, UpscalerResult, select_upscaler_backend

__all__ = [
    "UpscalerBackend",
    "UpscalerResult",
    "blender_to_metalfx_motion",
    "halton",
    "halton_jitter_px",
    "jitter_to_blender_shift",
    "linear_depth_to_reverse_z",
    "select_upscaler_backend",
]
