"""End-to-end Track A + Track B (B1 + B2 + B3) orchestration pipeline."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import time
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
from scipy.ndimage import zoom

from ..cli import build_blender_subprocess_cmd, find_blender_binary
from .tonemap import mux_frames_to_video, save_hdr_as_png
from .upscaler_base import select_upscaler_backend, upscale_with_fallback
from .volumetric_split import composite_volumetric_hdr, joint_bilateral_upsample_volume
from .warp_synth import synthesize_stride2_sequence


def parse_frame_range(raw: str) -> List[int]:
    """Parses '1..12' or '1,3,5' into an ordered list of frame integers."""
    s = raw.strip()
    if ".." in s:
        a, b = s.split("..", 1)
        start, end = int(a), int(b)
        step = 1 if end >= start else -1
        return list(range(start, end + step, step))
    return [int(x.strip()) for x in s.split(",") if x.strip()]


def _select_render_frames(frames: Sequence[int], stride: int) -> List[int]:
    if stride <= 1 or len(frames) <= 2:
        return list(frames)
    selected = list(frames[::stride])
    if frames[-1] not in selected:
        selected.append(frames[-1])
    return selected


def _apply_volumetric_composite(
    aov_manifest_path: Path,
    upscaled_manifest_path: Path,
    vol_manifest_path: Path,
) -> None:
    aov_data = json.loads(aov_manifest_path.read_text(encoding="utf-8"))
    up_data = json.loads(upscaled_manifest_path.read_text(encoding="utf-8"))
    vol_data = json.loads(vol_manifest_path.read_text(encoding="utf-8"))

    rw, rh = int(aov_data["render_w"]), int(aov_data["render_h"])
    tw, th = int(up_data["target_w"]), int(up_data["target_h"])
    vw, vh = int(vol_data["vol_w"]), int(vol_data["vol_h"])

    aov_by_f = {int(r["frame"]): r for r in aov_data["frames"]}
    vol_by_f = {int(r["frame"]): r for r in vol_data["frames"]}

    aov_dir = aov_manifest_path.parent
    up_dir = upscaled_manifest_path.parent
    vol_dir = vol_manifest_path.parent

    for rec in up_data["frames"]:
        f = int(rec["frame"])
        if f not in vol_by_f or f not in aov_by_f:
            continue
        up_p = Path(rec["color"])
        if not up_p.is_absolute():
            up_p = up_dir / up_p

        surf_tl = np.fromfile(up_p, dtype=np.float16).reshape((th, tw, 4)).astype(np.float32)
        depth_bl = np.fromfile(aov_dir / aov_by_f[f]["depth"], dtype=np.float32).reshape((rh, rw))
        depth_hi_tl = np.flipud(depth_bl)
        if (rh, rw) != (th, tw):
            depth_hi_tl = zoom(depth_hi_tl, (th / float(rh), tw / float(rw)), order=1, mode="nearest", prefilter=False, grid_mode=True)

        vol_lo_tl = np.flipud(np.fromfile(vol_dir / vol_by_f[f]["volume"], dtype=np.float16).reshape((vh, vw, 4))).astype(np.float32)
        vol_depth_tl = np.flipud(np.fromfile(vol_dir / vol_by_f[f]["depth"], dtype=np.float32).reshape((vh, vw)))

        vol_up = joint_bilateral_upsample_volume(vol_lo_tl, vol_depth_tl, depth_hi_tl)
        comp = composite_volumetric_hdr(surf_tl, vol_up)
        np.clip(comp, 0.0, 65504.0).astype(np.float16).tofile(up_p)


def run_temporal_pipeline(
    input_blend: Path,
    out_dir: Path,
    frames: Sequence[int],
    profile: str = "film",
    scale: float = 0.67,
    upscaler: str = "auto",
    frame_stride: int = 1,
    quarter_res_volumes: bool = False,
    out_video: str = "",
    fps: int = 24,
    blender_bin: Optional[str] = None,
    skip_compile: bool = False,
    quiet: bool = False,
    samples: Optional[int] = None,
    geo_nodes_collapse: bool = False,
) -> Dict[str, Any]:
    """Runs Track A compile + Track B temporal upscaling, volumes, synthesis, and PNG/MP4 output."""
    t_start = time.perf_counter()
    frames_list = [int(f) for f in frames]
    if not frames_list:
        raise ValueError("frames must be non-empty")
    if profile.strip().lower() == "eevee-rt":
        raise ValueError(
            "Track B temporal AOV pipeline requires a Cycles profile (film, preview, gamedev); "
            "use `turboscene compile --profile eevee-rt` for EEVEE Next RT renders."
        )
    if not (0.25 <= float(scale) <= 1.0):
        raise ValueError(f"scale must be in [0.25, 1.0], got {scale}")
    if int(fps) <= 0:
        raise ValueError(f"fps must be positive, got {fps}")
    if frame_stride == 2 and len(frames_list) >= 2:
        if any(b - a != 1 for a, b in zip(frames_list, frames_list[1:])):
            raise ValueError("frame_stride=2 requires a contiguous ascending frame range (e.g. 1..12)")

    # Fail fast before expensive Blender renders
    backend = select_upscaler_backend(upscaler)
    if out_video and shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg executable is required when --out-video is specified")

    resolved_blender = find_blender_binary(blender_bin)
    if resolved_blender is None:
        raise RuntimeError("Blender binary not found; pass --blender or install Blender LTS.")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    in_blend = Path(input_blend).resolve()

    sub_kwargs: Dict[str, Any] = {"check": True}
    if quiet:
        sub_kwargs.update({"capture_output": True, "text": True})

    if skip_compile:
        work_blend = in_blend
    else:
        work_blend = out_dir / f"{in_blend.stem}_{profile}.blend"
        compile_rep = out_dir / "compile_report.json"
        compile_tail = [
            "--mode",
            "compile",
            "--input",
            str(in_blend),
            "--output",
            str(work_blend),
            "--profile",
            profile,
            "--report",
            str(compile_rep),
        ]
        if geo_nodes_collapse:
            compile_tail.append("--geo-nodes-collapse")
        cmd_compile = build_blender_subprocess_cmd(resolved_blender, str(in_blend), compile_tail)
        subprocess.run(cmd_compile, **sub_kwargs)

    effective_samples = int(samples) if (samples is not None and int(samples) > 0) else (
        40 if (float(scale) < 0.99 and profile.strip().lower() == "film") else 0
    )

    render_frames = _select_render_frames(frames_list, stride=frame_stride)
    frames_csv = ",".join(str(f) for f in render_frames)

    aov_dir = out_dir / "aovs"
    aov_script = Path(__file__).resolve().parent / "aov_export.py"
    aov_cmd = [
        resolved_blender,
        "-b",
        str(work_blend),
        "--python-exit-code",
        "1",
        "-P",
        str(aov_script),
        "--",
        "--frames",
        frames_csv,
        "--scale",
        str(scale),
        "--out-dir",
        str(aov_dir),
    ]
    if effective_samples > 0:
        aov_cmd.extend(["--samples", str(effective_samples)])
    if quarter_res_volumes:
        aov_cmd.append("--mute-volumes")
    subprocess.run(aov_cmd, **sub_kwargs)
    aov_manifest = aov_dir / "aov_manifest.json"

    up_dir = out_dir / "upscaled"
    up_res = upscale_with_fallback(upscaler, aov_manifest, up_dir)

    if quarter_res_volumes:
        vol_dir = out_dir / "volumes"
        vol_script = Path(__file__).resolve().parent / "volumetric_split.py"
        subprocess.run(
            [
                resolved_blender,
                "-b",
                str(work_blend),
                "--python-exit-code",
                "1",
                "-P",
                str(vol_script),
                "--",
                "--frames",
                frames_csv,
                "--scale",
                "0.25",
                "--out-dir",
                str(vol_dir),
            ],
            **sub_kwargs,
        )
        _apply_volumetric_composite(aov_manifest, up_res.output_manifest, vol_dir / "vol_manifest.json")

    if frame_stride == 2 and len(render_frames) >= 2:
        synth_dir = out_dir / "synthesized"
        final_manifest = synthesize_stride2_sequence(aov_manifest, up_res.output_manifest, synth_dir)
    else:
        final_manifest = up_res.output_manifest

    final_data = json.loads(final_manifest.read_text(encoding="utf-8"))
    out_frame_nums = [int(r["frame"]) for r in final_data["frames"]]
    if out_frame_nums != frames_list:
        raise RuntimeError(f"Output frame mismatch: expected {frames_list}, got {out_frame_nums}")

    tw, th = int(final_data["target_w"]), int(final_data["target_h"])
    png_dir = out_dir / "frames"
    if png_dir.is_dir():
        for old_png in png_dir.glob("frame_*.png"):
            old_png.unlink()
    png_paths: List[str] = []

    for seq_idx, rec in enumerate(final_data["frames"], start=1):
        src_p = Path(rec["color"])
        if not src_p.is_absolute():
            src_p = final_manifest.parent / src_p
        png_p = png_dir / f"frame_{seq_idx:04d}.png"
        save_hdr_as_png(src_p, tw, th, png_p)
        png_paths.append(str(png_p))

    video_out_path = ""
    if out_video:
        video_out_path = str(
            mux_frames_to_video(png_dir, "frame_%04d.png", Path(out_video), fps=fps, frame_count=len(png_paths))
        )

    report = {
        "input_blend": str(in_blend),
        "compiled_blend": str(work_blend),
        "profile": profile,
        "scale": scale,
        "upscaler_backend": up_res.backend,
        "upscaler_device": up_res.device,
        "frame_stride": frame_stride,
        "quarter_res_volumes": quarter_res_volumes,
        "effective_samples": effective_samples or None,
        "geo_nodes_collapse": bool(geo_nodes_collapse),
        "rendered_frames": render_frames,
        "total_output_frames": len(png_paths),
        "target_w": tw,
        "target_h": th,
        "png_dir": str(png_dir),
        "out_video": video_out_path or None,
        "duration_sec": round(time.perf_counter() - t_start, 3),
    }
    (out_dir / "pipeline_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
