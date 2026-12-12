"""Linear HDR to sRGB/ACES tone-mapping and FFmpeg video assembly."""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess

import numpy as np
from PIL import Image


def hdr_to_srgb_uint8(hdr_rgba: np.ndarray, exposure: float = 1.0) -> np.ndarray:
    """Applies ACES-filmic tone mapping + exact sRGB OETF to linear HDR arrays."""
    rgb = np.maximum(0.0, np.asarray(hdr_rgba[..., :3], dtype=np.float32) * float(exposure))
    # ACES Filmic approximation (Narkowicz 2015)
    mapped = np.clip((rgb * (2.51 * rgb + 0.03)) / (rgb * (2.43 * rgb + 0.59) + 0.14), 0.0, 1.0)
    # Exact IEC 61966-2-1 sRGB OETF
    srgb = np.where(
        mapped <= 0.0031308,
        12.92 * mapped,
        1.055 * np.power(np.maximum(mapped, 1e-6), 1.0 / 2.4) - 0.055,
    )
    return np.clip(np.round(srgb * 255.0), 0.0, 255.0).astype(np.uint8)


def save_hdr_as_png(
    f16_path: Path,
    width: int,
    height: int,
    out_png: Path,
    exposure: float = 1.0,
) -> Path:
    """Loads a top-left float16 RGBA buffer and saves a tone-mapped 8-bit PNG."""
    arr = np.fromfile(f16_path, dtype=np.float16).reshape((int(height), int(width), 4))
    rgb_u8 = hdr_to_srgb_uint8(arr, exposure=exposure)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb_u8, mode="RGB").save(out_png)
    return out_png


def mux_frames_to_video(
    frame_dir: Path,
    pattern: str,
    out_mp4: Path,
    fps: int = 24,
    frame_count: int | None = None,
) -> Path:
    """Assembles sequential PNG frames into H.264 MP4 via ffmpeg."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg executable not found on PATH")
    if int(fps) <= 0:
        raise ValueError("fps must be positive")
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg,
        "-y",
        "-framerate",
        str(int(fps)),
        "-i",
        str(frame_dir / pattern),
    ]
    if frame_count is not None and frame_count > 0:
        cmd.extend(["-frames:v", str(int(frame_count))])
    cmd.extend(["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "16", str(out_mp4)])
    subprocess.run(cmd, check=True)
    return out_mp4
