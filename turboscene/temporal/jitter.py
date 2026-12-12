"""Halton(2,3) subpixel camera jitter and Cycles-to-MetalFX coordinate converters."""

from __future__ import annotations

from typing import Tuple

import numpy as np


def halton(index: int, base: int) -> float:
    """Computes the 1-based Halton low-discrepancy sequence value in [0, 1)."""
    if index < 1:
        raise ValueError("Halton index must be >= 1")
    if base < 2:
        raise ValueError("Halton base must be >= 2")
    result = 0.0
    f = 1.0 / float(base)
    i = int(index)
    while i > 0:
        result += f * float(i % base)
        i //= base
        f /= float(base)
    return result


def halton_jitter_px(frame_index: int, phase_count: int = 16) -> Tuple[float, float]:
    """Returns deterministic centered subpixel jitter (jx, jy) in [-0.5, +0.5)."""
    if phase_count < 1:
        raise ValueError("phase_count must be >= 1")
    phase = (int(frame_index) % phase_count) + 1
    jx = halton(phase, 2) - 0.5
    jy = halton(phase, 3) - 0.5
    return (jx, jy)


def jitter_to_blender_shift(
    jx: float,
    jy: float,
    render_w: int,
    render_h: int,
) -> Tuple[float, float]:
    """Converts pixel jitter to Blender camera shift_x/y (normalized by max(W, H))."""
    sensor_px = float(max(1, int(render_w), int(render_h)))
    return (float(jx) / sensor_px, float(jy) / sensor_px)


def blender_to_metalfx_motion(dx_prev: float, dy_prev: float) -> Tuple[float, float]:
    """Maps Cycles bottom-left Vector (R=dx_prev, G=dy_prev = prev-curr) to MetalFX top-left (R, -G)."""
    return (float(dx_prev), -float(dy_prev))


def linear_depth_to_reverse_z(z_meters: np.ndarray, clip_start: float) -> np.ndarray:
    """Converts linear Cycles camera-space Z meters to reverse-Z [0, 1] (sky=0)."""
    z_arr = np.asarray(z_meters, dtype=np.float32)
    cs = max(float(clip_start), 1e-5)
    valid = np.isfinite(z_arr) & (z_arr > 0.0) & (z_arr < 1.0e9)
    out = np.zeros_like(z_arr, dtype=np.float32)
    out[valid] = np.clip(cs / np.maximum(z_arr[valid], cs), 0.0, 1.0)
    return out
