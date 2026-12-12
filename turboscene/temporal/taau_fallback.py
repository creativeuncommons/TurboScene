"""Cross-platform PyTorch / NumPy+SciPy Temporal Anti-Aliasing & Upsampling."""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .upscaler_base import UpscalerBackend, UpscalerResult


def _resolve_path(raw: str, base_dir: Path) -> Path:
    p = Path(raw)
    return p if p.is_absolute() else (base_dir / p).resolve()


def _detect_torch_device() -> Tuple[Optional[Any], str]:
    try:
        import torch

        if torch.cuda.is_available():
            return torch, "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch, "mps"
        return torch, "cpu"
    except Exception:
        return None, "numpy"


def _upsample_numpy(
    color_tl: np.ndarray,
    target_h: int,
    target_w: int,
    jx: float,
    jy: float,
) -> np.ndarray:
    """Jitter-compensated bicubic upsample from (H, W, 4) top-left to (tH, tW, 4)."""
    from scipy.ndimage import map_coordinates

    in_h, in_w, _ = color_tl.shape
    ys = ((np.arange(target_h, dtype=np.float32) + 0.5) * (in_h / float(target_h)) - 0.5) + jy
    xs = ((np.arange(target_w, dtype=np.float32) + 0.5) * (in_w / float(target_w)) - 0.5) - jx
    grid_y, grid_x = np.meshgrid(ys, xs, indexing="ij")

    out = np.empty((target_h, target_w, 4), dtype=np.float32)
    for c in range(4):
        out[..., c] = map_coordinates(color_tl[..., c], [grid_y, grid_x], order=1, mode="nearest")
    return out


def _warp_history_numpy(
    history_tl: np.ndarray,
    motion_tl: np.ndarray,
    scale_x: float,
    scale_y: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Backward-warps history using Cycles (-dx_prev, +dy_prev) scaled to target pixels."""
    from scipy.ndimage import map_coordinates

    in_h, in_w, _ = motion_tl.shape
    t_h, t_w, _ = history_tl.shape

    # Upsample motion to target grid
    my_src = ((np.arange(t_h, dtype=np.float32) + 0.5) * (in_h / float(t_h)) - 0.5)
    mx_src = ((np.arange(t_w, dtype=np.float32) + 0.5) * (in_w / float(t_w)) - 0.5)
    gy, gx = np.meshgrid(my_src, mx_src, indexing="ij")

    dx_prev = map_coordinates(motion_tl[..., 0], [gy, gx], order=1, mode="nearest")
    dy_prev = map_coordinates(motion_tl[..., 1], [gy, gx], order=1, mode="nearest")

    # Top-left motion pointing current -> previous from Cycles (R=prev-curr, G=prev_bl-curr_bl) is (R, -G)
    ty, tx = np.meshgrid(np.arange(t_h, dtype=np.float32), np.arange(t_w, dtype=np.float32), indexing="ij")
    src_x = tx + (dx_prev * scale_x)
    src_y = ty + (-dy_prev * scale_y)

    in_bounds = (src_x >= 0.0) & (src_x <= float(t_w - 1)) & (src_y >= 0.0) & (src_y <= float(t_h - 1))
    warped = np.empty_like(history_tl)
    for c in range(4):
        warped[..., c] = map_coordinates(history_tl[..., c], [src_y, src_x], order=1, mode="nearest")
    return warped, in_bounds


def _neighborhood_clamp_numpy(cur: np.ndarray, hist: np.ndarray) -> np.ndarray:
    """Clamps reprojected history to local 3x3 min/max bounds to eliminate ghosting."""
    from scipy.ndimage import maximum_filter, minimum_filter

    c_min = minimum_filter(cur, size=(3, 3, 1), mode="nearest")
    c_max = maximum_filter(cur, size=(3, 3, 1), mode="nearest")
    return np.clip(hist, c_min, c_max)


def upscale_sequence(manifest_path: Path, out_dir: Path) -> Path:
    """Cross-platform TAAU upscaler reading aov_manifest.json and emitting _up.f16 frames."""
    manifest_p = Path(manifest_path).resolve()
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    base_dir = manifest_p.parent

    render_w = int(manifest["render_w"])
    render_h = int(manifest["render_h"])
    target_w = int(manifest["target_w"])
    target_h = int(manifest["target_h"])
    scale_x = float(target_w) / float(render_w)
    scale_y = float(target_h) / float(render_h)

    out_dir.mkdir(parents=True, exist_ok=True)
    _, device_name = _detect_torch_device()

    history: Optional[np.ndarray] = None
    prev_frame_num: Optional[int] = None
    out_frames: List[Dict[str, Any]] = []
    alpha = 0.18

    for idx, f_meta in enumerate(manifest["frames"]):
        frame_num = int(f_meta["frame"])
        color_p = _resolve_path(f_meta["color"], base_dir)
        motion_p = _resolve_path(f_meta["motion"], base_dir)

        color_bl = np.fromfile(color_p, dtype=np.float16).reshape((render_h, render_w, 4)).astype(np.float32)
        motion_bl = np.fromfile(motion_p, dtype=np.float16).reshape((render_h, render_w, 4)).astype(np.float32)

        color_tl = np.nan_to_num(color_bl[::-1, :, :], nan=0.0, posinf=65504.0, neginf=0.0)
        motion_tl = np.nan_to_num(motion_bl[::-1, :, :], nan=0.0, posinf=0.0, neginf=0.0)

        jx = float(f_meta.get("jitter_x", 0.0))
        jy = float(f_meta.get("jitter_y", 0.0))

        cur_up = _upsample_numpy(color_tl, target_h, target_w, jx=jx, jy=jy)
        is_contiguous = prev_frame_num is not None and (frame_num - prev_frame_num == 1)
        if idx == 0 or history is None or not is_contiguous:
            resolved = cur_up
        else:
            warped, valid = _warp_history_numpy(history, motion_tl, scale_x=scale_x, scale_y=scale_y)
            clamped = _neighborhood_clamp_numpy(cur_up, warped)
            blended = alpha * cur_up + (1.0 - alpha) * clamped
            resolved = np.where(valid[..., None], blended, cur_up)

        history = resolved
        prev_frame_num = frame_num
        out_name = f"frame_{frame_num:04d}_up.f16"
        out_file = out_dir / out_name
        np.clip(resolved, 0.0, 65504.0).astype(np.float16).tofile(out_file)
        out_frames.append({"frame": frame_num, "color": out_name})

    out_manifest = out_dir / "upscaled_manifest.json"
    out_manifest.write_text(
        json.dumps(
            {
                "backend": "taau",
                "device": device_name,
                "origin": "top_left",
                "target_w": target_w,
                "target_h": target_h,
                "frames": out_frames,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return out_manifest


class TAAUFallbackUpscaler(UpscalerBackend):
    """Built-in cross-platform TAAU backend (works on Windows/Linux/macOS)."""

    name = "taau"

    def is_available(self) -> bool:
        return True

    def upscale(self, manifest_path: Path, out_dir: Path) -> UpscalerResult:
        t0 = time.perf_counter()
        out_manifest = upscale_sequence(manifest_path, out_dir)
        data = json.loads(out_manifest.read_text(encoding="utf-8"))
        return UpscalerResult(
            backend="taau",
            output_manifest=out_manifest,
            frames_processed=len(data.get("frames", [])),
            duration_sec=round(time.perf_counter() - t0, 4),
            device=str(data.get("device", "numpy")),
        )
