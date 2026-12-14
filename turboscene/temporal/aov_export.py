"""In-Blender headless AOV and Halton-jitter binary exporter for Track B."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys
import tempfile
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

# Ensure TurboScene package root is importable when invoked via `blender -b -P`
_PKG_ROOT = str(Path(__file__).resolve().parents[2])
if _PKG_ROOT not in sys.path:
    sys.path.insert(0, _PKG_ROOT)

from turboscene.temporal.jitter import halton_jitter_px, jitter_to_blender_shift  # noqa: E402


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
        if w != expected_w or h != expected_h:
            raise RuntimeError(
                f"EXR size mismatch for {exr_path.name}: got {w}x{h}, expected {expected_w}x{expected_h}"
            )
        buf = np.empty(w * h * 4, dtype=np.float32)
        img.pixels.foreach_get(buf)
        return buf.reshape((h, w, 4))
    finally:
        bpy.data.images.remove(img)


def _setup_compositor_tree(nt, frame_tmp_dir: Path, include_albedo_normal: bool) -> Dict[str, Path]:
    nt.nodes.clear()
    rl = nt.nodes.new("CompositorNodeRLayers")
    pass_dirs: Dict[str, Path] = {}

    pass_map = [
        ("color", "Image"),
        ("depth", "Depth"),
        ("motion", "Vector"),
    ]
    if include_albedo_normal:
        pass_map.extend([("albedo", "Diffuse Color"), ("normal", "Normal")])

    for key, out_name in pass_map:
        out_sock = rl.outputs.get(out_name)
        if out_sock is None:
            continue
        pdir = frame_tmp_dir / key
        _make_exr_output_node(nt, pdir, key, out_sock)
        pass_dirs[key] = pdir

    return pass_dirs


def export_aov_sequence(
    frames: Sequence[int],
    out_dir: Path,
    scale: float = 0.67,
    include_albedo_normal: bool = True,
    mute_volumes: bool = False,
    samples: int = 0,
) -> Path:
    """Renders frames at scaled resolution with Halton jitter and writes binary AOVs."""
    import bpy
    from turboscene.temporal.volumetric_split import is_volume_only_object

    scene = bpy.context.scene
    vl = bpy.context.view_layer
    cam = scene.camera
    if cam is None:
        raise RuntimeError("Active scene.camera is required for AOV export")

    target_w = int(scene.render.resolution_x * (scene.render.resolution_percentage / 100.0))
    target_h = int(scene.render.resolution_y * (scene.render.resolution_percentage / 100.0))
    target_w = max(2, target_w - (target_w % 2))
    target_h = max(2, target_h - (target_h % 2))

    eff_scale = max(0.25, min(1.0, float(scale)))
    render_w = max(2, int(round(target_w * eff_scale)))
    render_h = max(2, int(round(target_h * eff_scale)))
    render_w -= render_w % 2
    render_h -= render_h % 2

    # Preserve caller scene state cleanly
    orig_res_x = scene.render.resolution_x
    orig_res_y = scene.render.resolution_y
    orig_res_pct = scene.render.resolution_percentage
    orig_mblur = scene.render.use_motion_blur
    orig_shift_x = cam.data.shift_x
    orig_shift_y = cam.data.shift_y
    orig_comp_group = getattr(scene, "compositing_node_group", None)
    orig_frame = scene.frame_current
    orig_samples = getattr(getattr(scene, "cycles", None), "samples", None)
    orig_adapt = getattr(getattr(scene, "cycles", None), "adaptive_threshold", None)
    orig_vol_hide: List[tuple] = []
    orig_world_vol_links: List[tuple] = []
    temp_comp_group = None

    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_frames: List[Dict[str, Any]] = []

    try:
        if mute_volumes:
            for obj in bpy.data.objects:
                if is_volume_only_object(obj):
                    orig_vol_hide.append((obj, bool(obj.hide_render)))
                    obj.hide_render = True
            world = getattr(scene, "world", None)
            if world is not None and getattr(world, "use_nodes", False) and world.node_tree is not None:
                for node in world.node_tree.nodes:
                    if node.type == "OUTPUT_WORLD":
                        vol_in = node.inputs.get("Volume")
                        if vol_in is not None and vol_in.is_linked:
                            for lnk in list(vol_in.links):
                                orig_world_vol_links.append((lnk.from_socket, vol_in))
                                world.node_tree.links.remove(lnk)

        if hasattr(scene, "compositing_node_group"):
            temp_comp_group = bpy.data.node_groups.new("BT_AOV_Comp", "CompositorNodeTree")
            scene.compositing_node_group = temp_comp_group
            comp_nt = temp_comp_group
        else:
            scene.use_nodes = True
            comp_nt = scene.node_tree

        # Mandatory Cycles requirement: motion blur must be disabled for Vector pass
        scene.render.use_motion_blur = False
        scene.render.resolution_x = render_w
        scene.render.resolution_y = render_h
        scene.render.resolution_percentage = 100
        if int(samples) > 0 and hasattr(scene, "cycles"):
            scene.cycles.samples = int(samples)
            if hasattr(scene.cycles, "adaptive_threshold"):
                scene.cycles.adaptive_threshold = max(float(scene.cycles.adaptive_threshold), 0.04)

        vl.use_pass_combined = True
        vl.use_pass_z = True
        vl.use_pass_vector = True
        if include_albedo_normal:
            vl.use_pass_diffuse_color = True
            vl.use_pass_normal = True

        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            for idx, frame in enumerate(frames):
                jx, jy = halton_jitter_px(idx)
                dsx, dsy = jitter_to_blender_shift(jx, jy, render_w, render_h)

                scene.frame_set(int(frame))
                cam.data.shift_x = orig_shift_x + dsx
                cam.data.shift_y = orig_shift_y + dsy

                frame_tmp = tmp_root / f"f_{frame:04d}"
                pass_dirs = _setup_compositor_tree(comp_nt, frame_tmp, include_albedo_normal)
                bpy.ops.render.render(write_still=False)

                frame_entry: Dict[str, Any] = {
                    "frame": int(frame),
                    "jitter_x": round(jx, 6),
                    "jitter_y": round(jy, 6),
                }

                for key in ("color", "depth", "motion", "albedo", "normal"):
                    pdir = pass_dirs.get(key)
                    if pdir is None:
                        continue
                    exr_files = sorted(pdir.glob("*.exr"))
                    if not exr_files:
                        raise RuntimeError(f"Missing {key} EXR output in {pdir}")
                    arr = _read_exr_rgba(exr_files[0], render_w, render_h)

                    if key == "depth":
                        fname = f"frame_{frame:04d}.depth.f32"
                        depth_f32 = np.nan_to_num(arr[..., 0], nan=1e10, posinf=1e10, neginf=0.0).astype(np.float32)
                        depth_f32.tofile(out_dir / fname)
                    else:
                        fname = f"frame_{frame:04d}.{key}.f16"
                        clean = np.nan_to_num(arr, nan=0.0, posinf=65504.0, neginf=-65504.0)
                        np.clip(clean, -65504.0, 65504.0).astype(np.float16).tofile(out_dir / fname)
                    frame_entry[key] = fname

                shutil.rmtree(frame_tmp, ignore_errors=True)
                manifest_frames.append(frame_entry)

    finally:
        for obj, prev_hide in orig_vol_hide:
            obj.hide_render = prev_hide
        world = getattr(scene, "world", None)
        if orig_world_vol_links and world is not None and world.node_tree is not None:
            for from_sock, to_sock in orig_world_vol_links:
                world.node_tree.links.new(from_sock, to_sock)
        scene.render.resolution_x = orig_res_x
        scene.render.resolution_y = orig_res_y
        scene.render.resolution_percentage = orig_res_pct
        if hasattr(scene, "cycles"):
            if orig_samples is not None:
                scene.cycles.samples = orig_samples
            if orig_adapt is not None:
                scene.cycles.adaptive_threshold = orig_adapt
        scene.render.use_motion_blur = orig_mblur
        cam.data.shift_x = orig_shift_x
        cam.data.shift_y = orig_shift_y
        if hasattr(scene, "compositing_node_group"):
            scene.compositing_node_group = orig_comp_group
            if temp_comp_group is not None:
                bpy.data.node_groups.remove(temp_comp_group)
        scene.frame_set(orig_frame)

    manifest = {
        "origin": "bottom_left",
        "render_w": render_w,
        "render_h": render_h,
        "target_w": target_w,
        "target_h": target_h,
        "clip_start": float(cam.data.clip_start),
        "clip_end": float(cam.data.clip_end),
        "frames": manifest_frames,
    }
    manifest_path = out_dir / "aov_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest_path


def _parse_frames_arg(raw: str) -> List[int]:
    if ".." in raw:
        a, b = raw.split("..", 1)
        return list(range(int(a), int(b) + 1))
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def main() -> int:
    tail = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else sys.argv[1:]
    parser = argparse.ArgumentParser(description="Export Cycles binary AOV bundle")
    parser.add_argument("--frames", required=True, help="e.g. 1,2,3 or 1..6")
    parser.add_argument("--scale", type=float, default=0.67)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--no-aux", action="store_true", help="Skip albedo and normal passes")
    parser.add_argument("--mute-volumes", action="store_true", help="Hide volume domains for surface pass")
    parser.add_argument("--samples", type=int, default=0, help="Override Cycles samples for AOV pass (0=keep)")
    args = parser.parse_args(tail)

    manifest = export_aov_sequence(
        frames=_parse_frames_arg(args.frames),
        out_dir=Path(args.out_dir),
        scale=args.scale,
        include_albedo_normal=not args.no_aux,
        mute_volumes=bool(args.mute_volumes),
        samples=int(args.samples),
    )
    print(f"Exported AOV manifest -> {manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
