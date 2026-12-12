"""Stage 3: Mesh hygiene, camera-spline angular LOD, and GameDev LOD0-2 chains."""

from __future__ import annotations

from typing import List

from ..config import LodConfig
from ..core.camera_lod import CameraSample, ObjectBounds, plan_camera_spline_lod
from .audit import _get_protection_reason


def _clean_static_meshes(merge_distance_m: float) -> int:
    import bpy
    import bmesh

    cleaned = 0
    seen_meshes = set()
    for obj in bpy.data.objects:
        if obj.type != "MESH" or obj.data is None:
            continue
        if obj.name.startswith("BT_GN_Instances_") or obj.name.startswith("BT_Template_"):
            continue
        if _get_protection_reason(obj) is not None:
            continue
        mesh = obj.data
        if mesh.name in seen_meshes:
            continue
        seen_meshes.add(mesh.name)

        bm = bmesh.new()
        bm.from_mesh(mesh)
        bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=merge_distance_m)

        loose_verts = [v for v in bm.verts if not v.link_faces]
        if loose_verts:
            bmesh.ops.delete(bm, geom=loose_verts, context="VERTS")

        zero_faces = [f for f in bm.faces if f.calc_area() <= 1e-10]
        if zero_faces:
            bmesh.ops.delete(bm, geom=zero_faces, context="FACES")

        bm.to_mesh(mesh)
        bm.free()
        mesh.update()
        cleaned += 1
    return cleaned


def _sample_cameras(scene) -> List[CameraSample]:
    import bpy

    cam_objs = []
    if scene.camera is not None and scene.camera.type == "CAMERA":
        cam_objs.append(scene.camera)
    else:
        cam_objs.extend(o for o in bpy.data.objects if o.type == "CAMERA")

    if not cam_objs:
        return []

    orig_frame = scene.frame_current
    f_start = int(scene.frame_start)
    f_end = max(f_start, int(scene.frame_end))
    total_frames = max(1, f_end - f_start + 1)
    step = max(1, total_frames // 48)
    sample_frames = sorted(set(list(range(f_start, f_end + 1, step)) + [f_start, f_end]))

    res_x = int(scene.render.resolution_x * (scene.render.resolution_percentage / 100.0))
    res_y = int(scene.render.resolution_y * (scene.render.resolution_percentage / 100.0))
    res_x = max(1, res_x)
    res_y = max(1, res_y)

    samples: List[CameraSample] = []
    try:
        for frame in sample_frames:
            scene.frame_set(frame)
            depsgraph = bpy.context.evaluated_depsgraph_get()
            for cam in cam_objs:
                view_mat = cam.matrix_world.normalized().inverted()
                proj_mat = cam.calc_matrix_camera(
                    depsgraph,
                    x=res_x,
                    y=res_y,
                    scale_x=float(getattr(scene.render, "pixel_aspect_x", 1.0)),
                    scale_y=float(getattr(scene.render, "pixel_aspect_y", 1.0)),
                )
                samples.append(
                    CameraSample(
                        frame=frame,
                        view_matrix_4x4=tuple(tuple(float(view_mat[r][c]) for c in range(4)) for r in range(4)),  # type: ignore[arg-type]
                        proj_matrix_4x4=tuple(tuple(float(proj_mat[r][c]) for c in range(4)) for r in range(4)),  # type: ignore[arg-type]
                        res_x=res_x,
                        res_y=res_y,
                    )
                )
    finally:
        scene.frame_set(orig_frame)

    return samples


def _extract_object_bounds() -> List[ObjectBounds]:
    import bpy
    from mathutils import Vector

    bounds: List[ObjectBounds] = []
    for obj in bpy.data.objects:
        if obj.type != "MESH" or obj.data is None:
            continue
        if obj.name.startswith("BT_GN_Instances_") or obj.name.startswith("BT_Template_"):
            continue
        corners = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
        xs = [c.x for c in corners]
        ys = [c.y for c in corners]
        zs = [c.z for c in corners]

        subsurf_lvl = 0
        for mod in obj.modifiers:
            if mod.type == "SUBSURF" and mod.show_render:
                subsurf_lvl = max(subsurf_lvl, int(mod.render_levels))

        bounds.append(
            ObjectBounds(
                name=obj.name,
                aabb_min=(min(xs), min(ys), min(zs)),
                aabb_max=(max(xs), max(ys), max(zs)),
                poly_count=len(obj.data.polygons),
                subsurf_levels=subsurf_lvl,
                protected=_get_protection_reason(obj) is not None,
            )
        )
    return bounds


def _apply_gamedev_lods(cfg: LodConfig) -> int:
    import bpy

    created = 0
    scene_col = bpy.context.scene.collection
    candidates = [
        o
        for o in list(bpy.data.objects)
        if o.type == "MESH"
        and o.data is not None
        and _get_protection_reason(o) is None
        and not o.name.endswith(("_lod0", "_lod1", "_lod2"))
        and len(o.data.polygons) >= 32
    ]

    for obj in candidates:
        base_name = obj.name
        obj.name = f"{base_name}_lod0"
        target_cols = list(obj.users_collection) or [scene_col]

        for suffix, ratio in (("_lod1", cfg.lod1_ratio), ("_lod2", cfg.lod2_ratio)):
            lod_obj = obj.copy()
            lod_obj.name = f"{base_name}{suffix}"
            lod_obj.data = obj.data
            mod = lod_obj.modifiers.new(name="BT_GameLOD", type="DECIMATE")
            mod.decimate_type = "COLLAPSE"
            mod.ratio = float(ratio)
            if hasattr(mod, "delimit"):
                mod.delimit = {"UV", "SHARP", "MATERIAL"}
            for col in target_cols:
                col.objects.link(lod_obj)
            created += 1

    return created


def apply_geometry_lod(cfg: LodConfig) -> List[str]:
    """Executes Stage 3 mesh cleanup, camera-spline LOD, or GameDev LOD chains."""
    import bpy

    actions_log: List[str] = []

    if cfg.clean_mesh:
        cleaned = _clean_static_meshes(cfg.merge_distance_m)
        actions_log.append(f"Cleaned {cleaned} static mesh datablock(s) via bmesh")

    if cfg.camera_spline_lod:
        scene = bpy.context.scene
        cam_samples = _sample_cameras(scene)
        bounds_list = _extract_object_bounds()
        decisions = plan_camera_spline_lod(bounds_list, cam_samples, cfg)

        off_frustum_count = 0
        decimated_count = 0
        for dec in decisions:
            obj = bpy.data.objects.get(dec.object_name)
            if obj is None:
                continue
            if not dec.visible_camera:
                obj.visible_camera = False
                off_frustum_count += 1
            for mod in obj.modifiers:
                if mod.type == "SUBSURF" and mod.render_levels > dec.subsurf_cap:
                    mod.render_levels = dec.subsurf_cap
            if dec.decimate_ratio < 0.99 and len(obj.data.polygons) >= 64:
                existing = obj.modifiers.get("BT_AutoLOD")
                if existing is None:
                    existing = obj.modifiers.new(name="BT_AutoLOD", type="DECIMATE")
                existing.decimate_type = "COLLAPSE"
                existing.ratio = float(dec.decimate_ratio)
                decimated_count += 1

        actions_log.append(
            f"Camera-spline LOD: {decimated_count} decimated, {off_frustum_count} off-frustum shadow/reflection proxies"
        )

    if cfg.generate_gamedev_lods:
        created = _apply_gamedev_lods(cfg)
        actions_log.append(f"Generated {created} GameDev LOD1/LOD2 object(s)")

    return actions_log
