"""Quarter-resolution volumetric split pass and Depth-Guided Joint Bilateral Upsampler."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

_PKG_ROOT = str(Path(__file__).resolve().parents[2])
if _PKG_ROOT not in sys.path:
    sys.path.insert(0, _PKG_ROOT)


def _joint_bilateral_upsample_torch(
    vol_lo: np.ndarray,
    d_lo: np.ndarray,
    d_hi: np.ndarray,
    sigma_spatial: float,
    sigma_depth_rel: float,
) -> Optional[np.ndarray]:
    """GPU MPS/CUDA depth-guided joint bilateral upsampler returning float32 numpy or None."""
    try:
        import torch

        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            dev = torch.device("mps")
        elif torch.cuda.is_available():
            dev = torch.device("cuda")
        else:
            return None

        h_lo, w_lo = d_lo.shape
        h_hi, w_hi = d_hi.shape
        channels = vol_lo.shape[2]

        t_vol = torch.from_numpy(np.ascontiguousarray(vol_lo)).to(device=dev, dtype=torch.float32)
        t_d_lo = torch.from_numpy(np.ascontiguousarray(d_lo)).to(device=dev, dtype=torch.float32)
        t_d_hi = torch.from_numpy(np.ascontiguousarray(d_hi)).to(device=dev, dtype=torch.float32)

        is_sky_hi = (~torch.isfinite(t_d_hi)) | (t_d_hi <= 0.0) | (t_d_hi >= 1.0e9)
        is_sky_lo = (~torch.isfinite(t_d_lo)) | (t_d_lo <= 0.0) | (t_d_lo >= 1.0e9)
        d_hi_eff = torch.where(is_sky_hi, torch.tensor(1.0e6, device=dev), torch.clamp(t_d_hi, min=1.0e-3))
        d_lo_eff = torch.where(is_sky_lo, torch.tensor(1.0e6, device=dev), torch.clamp(t_d_lo, min=1.0e-3))

        y_cont = (torch.arange(h_hi, device=dev, dtype=torch.float32) + 0.5) * (h_lo / float(h_hi)) - 0.5
        x_cont = (torch.arange(w_hi, device=dev, dtype=torch.float32) + 0.5) * (w_lo / float(w_hi)) - 0.5
        yc_grid, xc_grid = torch.meshgrid(y_cont, x_cont, indexing="ij")
        yc_center = torch.round(yc_grid).to(torch.int64)
        xc_center = torch.round(xc_grid).to(torch.int64)

        accum = torch.zeros((h_hi, w_hi, channels), device=dev, dtype=torch.float32)
        weight_sum = torch.zeros((h_hi, w_hi), device=dev, dtype=torch.float32)

        inv_2s2 = 1.0 / (2.0 * max(float(sigma_spatial), 1e-3) ** 2)
        inv_2d2 = 1.0 / (2.0 * max(float(sigma_depth_rel), 1e-4) ** 2)

        for dy in (-1, 0, 1):
            ny = torch.clamp(yc_center + dy, 0, h_lo - 1)
            dist_y2 = (ny.to(torch.float32) - yc_grid) ** 2
            for dx in (-1, 0, 1):
                nx = torch.clamp(xc_center + dx, 0, w_lo - 1)
                dist_x2 = (nx.to(torch.float32) - xc_grid) ** 2
                w_spatial = torch.exp(-(dist_x2 + dist_y2) * inv_2s2)

                d_sample = d_lo_eff[ny, nx]
                sky_sample = is_sky_lo[ny, nx]
                rel_diff = torch.abs(d_hi_eff - d_sample) / torch.clamp(torch.minimum(d_hi_eff, d_sample), min=1.0e-2)
                w_depth = torch.exp(-(rel_diff ** 2) * inv_2d2)
                w_depth = torch.where(is_sky_hi != sky_sample, torch.tensor(1.0e-9, device=dev), w_depth)

                w = w_spatial * w_depth
                accum = accum + t_vol[ny, nx] * w.unsqueeze(-1)
                weight_sum = weight_sum + w

        fb_y = torch.clamp(yc_center, 0, h_lo - 1)
        fb_x = torch.clamp(xc_center, 0, w_lo - 1)
        fallback = t_vol[fb_y, fb_x]
        safe_w = torch.clamp(weight_sum, min=1.0e-8)
        result = torch.where((weight_sum > 1.0e-8).unsqueeze(-1), accum / safe_w.unsqueeze(-1), fallback)
        return result.detach().cpu().numpy().astype(np.float32, copy=False)
    except Exception:
        return None


def joint_bilateral_upsample_volume(
    vol_lo_tl: np.ndarray,
    depth_lo_tl: np.ndarray,
    depth_hi_tl: np.ndarray,
    sigma_spatial: float = 1.5,
    sigma_depth_rel: float = 0.08,
    use_gpu: bool = True,
) -> np.ndarray:
    """Upsamples a low-res HDR volume buffer guided by high-res surface depth (top-left)."""
    vol_lo = np.asarray(vol_lo_tl, dtype=np.float32)
    d_lo = np.asarray(depth_lo_tl, dtype=np.float32)
    d_hi = np.asarray(depth_hi_tl, dtype=np.float32)

    h_lo, w_lo = d_lo.shape
    h_hi, w_hi = d_hi.shape
    if vol_lo.shape[:2] != (h_lo, w_lo):
        raise ValueError(f"vol_lo shape {vol_lo.shape[:2]} does not match depth_lo {(h_lo, w_lo)}")

    if use_gpu and (h_hi * w_hi >= 65536):
        gpu_res = _joint_bilateral_upsample_torch(
            vol_lo, d_lo, d_hi, sigma_spatial=sigma_spatial, sigma_depth_rel=sigma_depth_rel
        )
        if gpu_res is not None:
            return gpu_res

    channels = vol_lo.shape[2]
    is_sky_hi = (~np.isfinite(d_hi)) | (d_hi <= 0.0) | (d_hi >= 1.0e9)
    is_sky_lo = (~np.isfinite(d_lo)) | (d_lo <= 0.0) | (d_lo >= 1.0e9)
    d_hi_eff = np.where(is_sky_hi, 1.0e6, np.maximum(d_hi, 1.0e-3))
    d_lo_eff = np.where(is_sky_lo, 1.0e6, np.maximum(d_lo, 1.0e-3))

    y_cont = (np.arange(h_hi, dtype=np.float32) + 0.5) * (h_lo / float(h_hi)) - 0.5
    x_cont = (np.arange(w_hi, dtype=np.float32) + 0.5) * (w_lo / float(w_hi)) - 0.5
    yc_grid, xc_grid = np.meshgrid(y_cont, x_cont, indexing="ij")

    yc_center = np.rint(yc_grid).astype(np.int32)
    xc_center = np.rint(xc_grid).astype(np.int32)

    accum = np.zeros((h_hi, w_hi, channels), dtype=np.float32)
    weight_sum = np.zeros((h_hi, w_hi), dtype=np.float32)

    inv_2s2 = 1.0 / (2.0 * max(float(sigma_spatial), 1e-3) ** 2)
    inv_2d2 = 1.0 / (2.0 * max(float(sigma_depth_rel), 1e-4) ** 2)

    for dy in (-1, 0, 1):
        ny = np.clip(yc_center + dy, 0, h_lo - 1)
        dist_y2 = (ny.astype(np.float32) - yc_grid) ** 2
        for dx in (-1, 0, 1):
            nx = np.clip(xc_center + dx, 0, w_lo - 1)
            dist_x2 = (nx.astype(np.float32) - xc_grid) ** 2

            w_spatial = np.exp(-(dist_x2 + dist_y2) * inv_2s2)

            d_sample = d_lo_eff[ny, nx]
            sky_sample = is_sky_lo[ny, nx]
            rel_diff = np.abs(d_hi_eff - d_sample) / np.maximum(np.minimum(d_hi_eff, d_sample), 1.0e-2)
            w_depth = np.exp(-(rel_diff ** 2) * inv_2d2)
            w_depth = np.where(is_sky_hi != sky_sample, 1.0e-9, w_depth)

            w = w_spatial * w_depth
            accum += vol_lo[ny, nx] * w[..., None]
            weight_sum += w

    fallback = vol_lo[yc_center.clip(0, h_lo - 1), xc_center.clip(0, w_lo - 1)]
    safe_w = np.maximum(weight_sum, 1.0e-8)
    result = np.where((weight_sum > 1.0e-8)[..., None], accum / safe_w[..., None], fallback)
    return result.astype(np.float32, copy=False)


def composite_volumetric_hdr(surface_hdr_tl: np.ndarray, vol_up_tl: np.ndarray) -> np.ndarray:
    """Adds upsampled linear HDR volume scattering onto surface HDR RGBA."""
    out = np.array(surface_hdr_tl, dtype=np.float32, copy=True)
    out[..., :3] += np.maximum(0.0, vol_up_tl[..., :3])
    return out


def _is_volume_only_material(mat) -> bool:
    if mat is None or not getattr(mat, "use_nodes", False) or mat.node_tree is None:
        return False
    nodes = mat.node_tree.nodes
    has_vol = any(n.type in {"PRINCIPLED_VOLUME", "VOLUME_SCATTER", "VOLUME_ABSORPTION"} for n in nodes)
    if not has_vol:
        return False
    for n in nodes:
        if n.type == "OUTPUT_MATERIAL" and getattr(n, "is_active_output", True):
            surf = n.inputs.get("Surface")
            if surf is not None and surf.is_linked:
                return False
    return True


def is_volume_only_object(obj) -> bool:
    """Returns True if object is a native VOLUME object or volume-only MESH."""
    obj_type = getattr(obj, "type", "")
    if obj_type == "VOLUME":
        return True
    if obj_type != "MESH":
        return False
    mats = [slot.material for slot in getattr(obj, "material_slots", []) if slot.material is not None]
    if not mats:
        return False
    return all(_is_volume_only_material(m) for m in mats)


def _make_exr_output_node(nt, pass_dir: Path, pass_name: str, src_socket) -> None:
    pass_dir.mkdir(parents=True, exist_ok=True)
    fo = nt.nodes.new("CompositorNodeOutputFile")
    if hasattr(fo.format, "media_type"):
        fo.format.media_type = "IMAGE"
    fo.format.file_format = "OPEN_EXR"
    fo.format.color_depth = "32"
    if hasattr(fo, "file_output_items"):
        fo.directory = str(pass_dir)
        fo.file_name = f"{pass_name}_"
        fo.file_output_items.clear()
        fo.file_output_items.new("RGBA", pass_name)
        nt.links.new(src_socket, fo.inputs[pass_name])
    else:
        fo.base_path = str(pass_dir)
        fo.file_slots[0].path = f"{pass_name}_"
        nt.links.new(src_socket, fo.inputs[0])


def _read_exr_rgba(exr_path: Path, expected_w: int, expected_h: int) -> np.ndarray:
    import bpy

    img = bpy.data.images.load(str(exr_path), check_existing=False)
    try:
        w, h = int(img.size[0]), int(img.size[1])
        buf = np.empty(w * h * 4, dtype=np.float32)
        img.pixels.foreach_get(buf)
        return buf.reshape((h, w, 4))
    finally:
        bpy.data.images.remove(img)


def export_quarter_res_volumes(
    frames: Sequence[int],
    out_dir: Path,
    scale: float = 0.25,
) -> Path:
    """Renders 1/4-res volumetric pass with opaque holdouts and writes binary buffers."""
    import bpy

    scene = bpy.context.scene
    vl = bpy.context.view_layer
    cam = scene.camera
    if cam is None:
        raise RuntimeError("Active scene.camera is required for volumetric export")

    target_w = int(scene.render.resolution_x * (scene.render.resolution_percentage / 100.0))
    target_h = int(scene.render.resolution_y * (scene.render.resolution_percentage / 100.0))
    vol_w = max(2, int(round(target_w * max(0.125, min(0.5, float(scale))))))
    vol_h = max(2, int(round(target_h * max(0.125, min(0.5, float(scale))))))
    vol_w -= vol_w % 2
    vol_h -= vol_h % 2

    orig_res_x = scene.render.resolution_x
    orig_res_y = scene.render.resolution_y
    orig_res_pct = scene.render.resolution_percentage
    orig_mblur = scene.render.use_motion_blur
    orig_comp_group = getattr(scene, "compositing_node_group", None)
    orig_frame = scene.frame_current
    orig_holdouts: List[tuple] = []
    temp_vol_group = None

    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_frames: List[Dict[str, Any]] = []

    try:
        for obj in bpy.data.objects:
            if obj.type == "MESH" and not is_volume_only_object(obj):
                orig_holdouts.append((obj, bool(obj.is_holdout)))
                obj.is_holdout = True

        scene.render.use_motion_blur = False
        scene.render.resolution_x = vol_w
        scene.render.resolution_y = vol_h
        scene.render.resolution_percentage = 100
        vl.use_pass_z = True
        if hasattr(vl, "cycles"):
            if hasattr(vl.cycles, "use_pass_volume_direct"):
                vl.cycles.use_pass_volume_direct = True
            if hasattr(vl.cycles, "use_pass_volume_indirect"):
                vl.cycles.use_pass_volume_indirect = True

        if hasattr(scene, "compositing_node_group"):
            temp_vol_group = bpy.data.node_groups.new("BT_Vol_Comp", "CompositorNodeTree")
            scene.compositing_node_group = temp_vol_group
            comp_nt = temp_vol_group
        else:
            scene.use_nodes = True
            comp_nt = scene.node_tree

        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            for frame in frames:
                scene.frame_set(int(frame))
                frame_tmp = tmp_root / f"v_{frame:04d}"
                comp_nt.nodes.clear()

                rl = comp_nt.nodes.new("CompositorNodeRLayers")
                pass_dirs: Dict[str, Path] = {}
                for key, sock_names in (
                    ("vol_dir", ("Volume Direct", "VolumeDir")),
                    ("vol_ind", ("Volume Indirect", "VolumeInd")),
                    ("depth", ("Depth",)),
                ):
                    sock = next((rl.outputs.get(sn) for sn in sock_names if rl.outputs.get(sn) is not None), None)
                    if sock is not None:
                        pdir = frame_tmp / key
                        _make_exr_output_node(comp_nt, pdir, key, sock)
                        pass_dirs[key] = pdir

                if "vol_dir" not in pass_dirs and "vol_ind" not in pass_dirs:
                    raise RuntimeError("Cycles Volume Direct/Indirect passes unavailable on ViewLayer")

                bpy.ops.render.render(write_still=False)

                vol_accum = np.zeros((vol_h, vol_w, 4), dtype=np.float32)
                for vkey in ("vol_dir", "vol_ind"):
                    if vkey in pass_dirs:
                        exrs = sorted(pass_dirs[vkey].glob("*.exr"))
                        if exrs:
                            vol_accum += _read_exr_rgba(exrs[0], vol_w, vol_h)

                depth_arr = np.full((vol_h, vol_w), 1.0e10, dtype=np.float32)
                if "depth" in pass_dirs:
                    exrs = sorted(pass_dirs["depth"].glob("*.exr"))
                    if exrs:
                        depth_arr = np.nan_to_num(
                            _read_exr_rgba(exrs[0], vol_w, vol_h)[..., 0],
                            nan=1.0e10,
                            posinf=1.0e10,
                            neginf=0.0,
                        ).astype(np.float32)

                vol_name = f"frame_{frame:04d}.vol.f16"
                depth_name = f"frame_{frame:04d}.vol_depth.f32"
                clean_vol = np.nan_to_num(vol_accum, nan=0.0, posinf=65504.0, neginf=0.0)
                np.clip(clean_vol, 0.0, 65504.0).astype(np.float16).tofile(out_dir / vol_name)
                depth_arr.tofile(out_dir / depth_name)

                shutil.rmtree(frame_tmp, ignore_errors=True)
                manifest_frames.append({"frame": int(frame), "volume": vol_name, "depth": depth_name})
    finally:
        for obj, prev in orig_holdouts:
            obj.is_holdout = prev
        scene.render.resolution_x = orig_res_x
        scene.render.resolution_y = orig_res_y
        scene.render.resolution_percentage = orig_res_pct
        scene.render.use_motion_blur = orig_mblur
        if hasattr(scene, "compositing_node_group"):
            scene.compositing_node_group = orig_comp_group
            if temp_vol_group is not None:
                bpy.data.node_groups.remove(temp_vol_group)
        scene.frame_set(orig_frame)

    manifest_path = out_dir / "vol_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "origin": "bottom_left",
                "vol_w": vol_w,
                "vol_h": vol_h,
                "frames": manifest_frames,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return manifest_path


def _parse_frames_arg(raw: str) -> List[int]:
    if ".." in raw:
        a, b = raw.split("..", 1)
        return list(range(int(a), int(b) + 1))
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def main() -> int:
    tail = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else sys.argv[1:]
    parser = argparse.ArgumentParser(description="Export quarter-res volumetric pass")
    parser.add_argument("--frames", required=True)
    parser.add_argument("--scale", type=float, default=0.25)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args(tail)

    manifest = export_quarter_res_volumes(
        frames=_parse_frames_arg(args.frames),
        out_dir=Path(args.out_dir),
        scale=args.scale,
    )
    print(f"Exported volumetric manifest -> {manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
