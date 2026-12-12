"""Depth-aware, motion-compensated frame synthesis for stride-2 rendering.

All in-memory frame arrays use a top-left origin. Cycles motion vectors retain
their original bottom-left pixel convention until the splat coordinates are
computed.

Raw frame files contain contiguous, row-major arrays without headers.
Relative input paths are resolved against their respective manifest directories.
"""

from __future__ import annotations

import json
from contextlib import contextmanager
from math import prod
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import BinaryIO, Iterator

import numpy as np

__all__ = ["synthesize_midpoint_frame", "synthesize_stride2_sequence"]

_Anchor = tuple[np.ndarray, np.ndarray, np.ndarray]


def _forward_splat(
    color: np.ndarray,
    depth: np.ndarray,
    dx: np.ndarray,
    dy: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Scatter source pixels into a nearest-pixel, depth-buffered target."""
    height, width = depth.shape

    xs = np.arange(width, dtype=np.float32)[None, :]
    ys = np.arange(height, dtype=np.float32)[:, None]

    tx = np.rint(xs + dx)
    ty = np.rint(ys + dy)

    # Filter before integer conversion to safely discard non-finite motion
    # and coordinates outside the representable image domain.
    in_bounds = (
        (tx >= 0)
        & (tx < width)
        & (ty >= 0)
        & (ty < height)
        & (depth >= 0)
    )

    color_out = np.zeros((height, width, 4), dtype=np.float32)
    depth_out = np.zeros((height, width), dtype=np.float32)
    valid_out = np.zeros((height, width), dtype=bool)

    src = np.flatnonzero(in_bounds)
    if src.size == 0:
        return color_out, depth_out, valid_out

    # Preserve sky pixels, including positive-infinity depth representations,
    # while keeping subsequent relative-depth arithmetic finite.
    depth_vals = np.minimum(
        depth.ravel()[src],
        np.finfo(np.float32).max,
    )

    # Stable back-to-front ordering lets nearer surfaces overwrite farther
    # surfaces at shared target coordinates.
    order = np.argsort(-depth_vals, kind="stable")
    src = src[order]
    depth_vals = depth_vals[order]

    tx = tx.ravel()[src].astype(np.int32)
    ty = ty.ravel()[src].astype(np.int32)

    color_out[ty, tx] = color.reshape(-1, 4)[src]
    depth_out[ty, tx] = depth_vals
    valid_out[ty, tx] = True

    return color_out, depth_out, valid_out


def synthesize_midpoint_frame(
    color_prev: np.ndarray,
    depth_prev: np.ndarray,
    motion_prev: np.ndarray,
    color_next: np.ndarray,
    depth_next: np.ndarray,
    motion_next: np.ndarray,
    depth_rel_tol: float = 0.05,
) -> tuple[np.ndarray, dict]:
    """Synthesize the midpoint between two rendered frames two frames apart.

    Color and motion arrays have shape (H, W, 4). Depth arrays have shape
    (H, W) and contain distances in meters. All arrays use a top-left origin.

    Cycles motion channels are ordered as
    [dx_prev, dy_prev, dx_next, dy_next] in bottom-left pixel units.
    Each displacement already spans one frame.

    Compatible surfaces are averaged. At depth discontinuities, the nearer
    surface wins. Remaining holes are filled from the nearest valid pixel.
    If neither splat covers any pixel, the unwarped anchors are averaged.

    Returns
    -------
    tuple[np.ndarray, dict]
        Float32 RGBA image and coverage percentages measured before infill.
    """
    if depth_prev.ndim != 2 or depth_prev.size == 0:
        raise ValueError("depth_prev must have nonempty shape (H, W)")

    height, width = depth_prev.shape
    rgba_shape = (height, width, 4)

    if depth_next.shape != depth_prev.shape:
        raise ValueError(
            f"depth_next must have shape {depth_prev.shape}, "
            f"got {depth_next.shape}"
        )

    for name, array in (
        ("color_prev", color_prev),
        ("motion_prev", motion_prev),
        ("color_next", color_next),
        ("motion_next", motion_next),
    ):
        if array.shape != rgba_shape:
            raise ValueError(
                f"{name} must have shape {rgba_shape}, got {array.shape}"
            )

    if not np.isfinite(depth_rel_tol) or depth_rel_tol < 0:
        raise ValueError("depth_rel_tol must be finite and nonnegative")

    # Cycles stores RG = prev - curr, BA = curr - next in bottom-left pixel units.
    # Top-left forward (f -> f+1) = (-B, +A); top-left backward (f+2 -> f+1) = (+R, -G).
    c_fwd, z_fwd, v_fwd = _forward_splat(
        color_prev,
        depth_prev,
        -motion_prev[..., 2],
        motion_prev[..., 3],
    )
    c_bwd, z_bwd, v_bwd = _forward_splat(
        color_next,
        depth_next,
        motion_next[..., 0],
        -motion_next[..., 1],
    )

    both_valid = v_fwd & v_bwd
    any_valid = v_fwd | v_bwd

    total = height * width
    both_count = int(np.count_nonzero(both_valid))
    valid_count = int(np.count_nonzero(any_valid))
    missing_count = total - valid_count

    stats = {
        "both_valid_pct": 100.0 * both_count / total,
        "single_side_pct": 100.0 * (valid_count - both_count) / total,
        "infilled_pct": 100.0 * missing_count / total,
    }

    if valid_count == 0:
        # A nearest-valid-pixel lookup is undefined without any valid seed.
        mid_color = np.add(color_prev, color_next, dtype=np.float32)
        mid_color *= np.float32(0.5)
        return mid_color, stats

    # Compute relative separation only where both anchors contributed.
    rel_depth = np.zeros((height, width), dtype=np.float32)
    min_depth = np.maximum(np.minimum(z_fwd, z_bwd), np.float32(1e-3))

    with np.errstate(over="ignore"):
        np.divide(
            np.abs(z_fwd - z_bwd),
            min_depth,
            out=rel_depth,
            where=both_valid,
        )

    blend = both_valid & (rel_depth < depth_rel_tol)
    use_bwd = v_bwd & (~v_fwd | (z_bwd < z_fwd)) & ~blend

    # Reuse the forward color buffer. Forward-only pixels and closer
    # forward surfaces already contain their final values.
    mid_color = c_fwd
    np.copyto(mid_color, c_bwd, where=use_bwd[..., None])

    np.add(
        mid_color,
        c_bwd,
        out=mid_color,
        where=blend[..., None],
    )
    np.multiply(
        mid_color,
        np.float32(0.5),
        out=mid_color,
        where=blend[..., None],
    )

    if missing_count:
        from scipy.ndimage import distance_transform_edt

        missing = ~any_valid
        nearest = distance_transform_edt(
            missing,
            return_distances=False,
            return_indices=True,
        )
        mid_color[missing] = mid_color[
            nearest[0][missing],
            nearest[1][missing],
        ]

    return mid_color.astype(np.float32, copy=False), stats


def _read_manifest(path: Path) -> dict:
    """Read a JSON manifest and validate its top-level structure."""
    with path.open("r", encoding="utf-8") as stream:
        manifest = json.load(stream)

    if not isinstance(manifest, dict):
        raise ValueError(f"{path} must contain a JSON object")

    if not isinstance(manifest.get("frames"), list):
        raise ValueError(f"{path} must contain a frames array")

    return manifest


def _dimension(manifest: dict, key: str, path: Path) -> int:
    """Return a validated positive integer image dimension."""
    value = manifest.get(key)
    if type(value) is not int or value <= 0:
        raise ValueError(f"{path} requires a positive integer {key}")
    return value


def _index_frames(
    manifest: dict,
    manifest_path: Path,
    required_paths: tuple[str, ...],
) -> dict[int, dict[str, Path]]:
    """Index frame records and resolve their file paths."""
    indexed: dict[int, dict[str, Path]] = {}

    for index, record in enumerate(manifest["frames"]):
        if not isinstance(record, dict):
            raise ValueError(
                f"{manifest_path} has an invalid frame record at index {index}"
            )

        frame = record.get("frame")
        if type(frame) is not int:
            raise ValueError(
                f"{manifest_path} requires an integer frame at index {index}"
            )

        if frame in indexed:
            raise ValueError(f"{manifest_path} contains duplicate frame {frame}")

        paths: dict[str, Path] = {}
        for key in required_paths:
            value = record.get(key)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(
                    f"{manifest_path} frame {frame} requires a {key} path"
                )

            path = Path(value)
            if not path.is_absolute():
                path = manifest_path.parent / path

            paths[key] = path

        indexed[frame] = paths

    return indexed


def _read_raw(
    path: Path,
    dtype: np.dtype,
    shape: tuple[int, ...],
) -> np.ndarray:
    """Read a headerless array and reject truncated or oversized files."""
    dtype = np.dtype(dtype)
    count = prod(shape)
    expected_bytes = count * dtype.itemsize

    actual_bytes = path.stat().st_size
    if actual_bytes != expected_bytes:
        raise ValueError(
            f"{path} contains {actual_bytes} bytes, expected "
            f"{expected_bytes} bytes for shape {shape} and dtype {dtype}"
        )

    data = np.fromfile(path, dtype=dtype, count=count)
    if data.size != count:
        raise ValueError(f"Incomplete read from {path}")

    return data.reshape(shape)


def _load_anchor(
    color_path: Path,
    depth_path: Path,
    motion_path: Path,
    render_w: int,
    render_h: int,
    target_w: int,
    target_h: int,
) -> _Anchor:
    """Load an upscaled color frame and align its render-resolution AOVs."""
    color = _read_raw(
        color_path,
        np.float16,
        (target_h, target_w, 4),
    ).astype(np.float32)

    depth = _read_raw(
        depth_path,
        np.float32,
        (render_h, render_w),
    )
    motion = _read_raw(
        motion_path,
        np.float16,
        (render_h, render_w, 4),
    )

    # Flip storage orientation while preserving Cycles vector conventions.
    depth = np.flipud(depth)
    motion = np.flipud(motion).astype(np.float32)

    scale_x = target_w / render_w
    scale_y = target_h / render_h

    if (render_h, render_w) != (target_h, target_w):
        from scipy.ndimage import zoom

        # Map pixel centers consistently across the full image extent.
        depth = zoom(
            depth,
            (scale_y, scale_x),
            order=1,
            mode="nearest",
            prefilter=False,
            grid_mode=True,
        )
        motion = zoom(
            motion,
            (scale_y, scale_x, 1.0),
            order=1,
            mode="nearest",
            prefilter=False,
            grid_mode=True,
        )
    else:
        depth = np.ascontiguousarray(depth)

    # Motion remains measured in pixels, now at the target resolution.
    motion *= np.array(
        [scale_x, scale_y, scale_x, scale_y],
        dtype=np.float32,
    )

    return color, depth, motion


@contextmanager
def _atomic_output(path: Path) -> Iterator[BinaryIO]:
    """Publish a completed file using an atomic same-directory replacement."""
    temporary = NamedTemporaryFile(
        mode="wb",
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
        delete=False,
    )
    temporary_path = Path(temporary.name)

    try:
        with temporary as stream:
            yield stream
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def _write_frame(
    out_dir: Path,
    frame: int,
    color: np.ndarray,
    *,
    synthesized: bool,
    stats: dict | None = None,
) -> dict:
    """Write a top-left float16 RGBA frame and return its manifest record."""
    path = out_dir / f"frame_{frame:04d}_final.f16"

    with _atomic_output(path) as stream:
        np.ascontiguousarray(color, dtype=np.float16).tofile(stream)

    record = {
        "frame": frame,
        "color": str(path.resolve()),
        "synthesized": synthesized,
    }

    if stats is not None:
        record.update(stats)

    return record


def synthesize_stride2_sequence(
    aov_manifest_path: Path,
    upscaled_manifest_path: Path,
    out_dir: Path,
) -> Path:
    """Emit rendered anchors and synthesize missing stride-2 midpoints.

    The AOV manifest supplies bottom-left float32 depth and float16 motion
    files at render resolution. The upscaled manifest supplies top-left
    float16 RGBA files at target resolution.

    Only consecutive rendered frames separated by exactly two frame numbers
    produce a midpoint. Other gaps are preserved.

    Processing retains at most two loaded anchors at a time. Output color
    paths are absolute, and synthesized records include coverage statistics.

    Returns
    -------
    pathlib.Path
        Path to the completed synthesized_manifest.json file.
    """
    aov_manifest_path = Path(aov_manifest_path)
    upscaled_manifest_path = Path(upscaled_manifest_path)
    out_dir = Path(out_dir)

    aov_manifest = _read_manifest(aov_manifest_path)
    upscaled_manifest = _read_manifest(upscaled_manifest_path)

    if upscaled_manifest.get("origin") != "top_left":
        raise ValueError(
            f"{upscaled_manifest_path} must declare origin='top_left'"
        )

    render_w = _dimension(aov_manifest, "render_w", aov_manifest_path)
    render_h = _dimension(aov_manifest, "render_h", aov_manifest_path)
    target_w = _dimension(aov_manifest, "target_w", aov_manifest_path)
    target_h = _dimension(aov_manifest, "target_h", aov_manifest_path)

    upscaled_w = _dimension(
        upscaled_manifest, "target_w", upscaled_manifest_path
    )
    upscaled_h = _dimension(
        upscaled_manifest, "target_h", upscaled_manifest_path
    )

    if (target_w, target_h) != (upscaled_w, upscaled_h):
        raise ValueError(
            "Manifest target dimensions disagree: "
            f"AOV {target_w}x{target_h}, "
            f"upscaled {upscaled_w}x{upscaled_h}"
        )

    aov_frames = _index_frames(
        aov_manifest,
        aov_manifest_path,
        ("depth", "motion"),
    )
    color_frames = _index_frames(
        upscaled_manifest,
        upscaled_manifest_path,
        ("color",),
    )

    if aov_frames.keys() != color_frames.keys():
        missing_colors = sorted(aov_frames.keys() - color_frames.keys())
        missing_aovs = sorted(color_frames.keys() - aov_frames.keys())
        raise ValueError(
            "Manifest frame sets disagree: "
            f"missing colors for {missing_colors}, "
            f"missing AOVs for {missing_aovs}"
        )

    out_dir.mkdir(parents=True, exist_ok=True)

    records: list[dict] = []
    previous_frame: int | None = None
    previous_anchor: _Anchor | None = None

    for frame in sorted(aov_frames):
        aov = aov_frames[frame]

        current_anchor = _load_anchor(
            color_path=color_frames[frame]["color"],
            depth_path=aov["depth"],
            motion_path=aov["motion"],
            render_w=render_w,
            render_h=render_h,
            target_w=target_w,
            target_h=target_h,
        )

        if (
            previous_frame is not None
            and previous_anchor is not None
            and frame == previous_frame + 2
        ):
            mid_color, stats = synthesize_midpoint_frame(
                *previous_anchor,
                *current_anchor,
            )

            records.append(
                _write_frame(
                    out_dir,
                    previous_frame + 1,
                    mid_color,
                    synthesized=True,
                    stats=stats,
                )
            )
            del mid_color

        records.append(
            _write_frame(
                out_dir,
                frame,
                current_anchor[0],
                synthesized=False,
            )
        )

        previous_frame = frame
        previous_anchor = current_anchor

    manifest = {
        "origin": "top_left",
        "target_w": target_w,
        "target_h": target_h,
        "frames": records,
    }

    manifest_path = out_dir / "synthesized_manifest.json"
    payload = json.dumps(manifest, indent=2, allow_nan=False) + "\n"

    with _atomic_output(manifest_path) as stream:
        stream.write(payload.encode("utf-8"))

    return manifest_path
