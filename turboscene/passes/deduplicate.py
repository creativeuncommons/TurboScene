"""Stage 2: Canonical mesh deduplication and optional Geometry Nodes instancing."""

from __future__ import annotations

from typing import Iterable, List, Tuple

from ..config import DeduplicateConfig
from ..core.mesh_signature import DeduplicationPlan, plan_deduplication
from .audit import extract_mesh_records


def _batch_remove_ids(bpy_mod, ids: Iterable[object], collection_fallback=None) -> int:
    """Removes Blender datablocks in C batch when supported, with safe fallback."""
    seen: set[int] = set()
    unique_items: list[object] = []
    for item in ids:
        if item is None:
            continue
        ident = id(item)
        if ident not in seen:
            seen.add(ident)
            unique_items.append(item)

    if not unique_items:
        return 0

    if hasattr(bpy_mod.data, "batch_remove"):
        bpy_mod.data.batch_remove(ids=unique_items)
        return len(unique_items)

    if collection_fallback is not None:
        for item in unique_items:
            try:
                collection_fallback.remove(item, do_unlink=True)
            except TypeError:
                collection_fallback.remove(item)
        return len(unique_items)

    return 0


def _build_gn_instance_group(group_name: str, template_obj):
    """Builds a Blender 4.x Geometry Nodes graph instancing template_obj on points."""
    import bpy

    existing = bpy.data.node_groups.get(group_name)
    if existing is not None:
        return existing

    ng = bpy.data.node_groups.new(name=group_name, type="GeometryNodeTree")
    ng.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")

    nodes = ng.nodes
    links = ng.links

    group_in = nodes.new("NodeGroupInput")
    group_in.location = (-500, 0)
    group_out = nodes.new("NodeGroupOutput")
    group_out.location = (400, 0)

    obj_info = nodes.new("GeometryNodeObjectInfo")
    obj_info.location = (-250, -180)
    obj_info.inputs["Object"].default_value = template_obj
    if "As Instance" in obj_info.inputs:
        obj_info.inputs["As Instance"].default_value = True

    named_rot = nodes.new("GeometryNodeInputNamedAttribute")
    named_rot.data_type = "FLOAT_VECTOR"
    named_rot.inputs["Name"].default_value = "bt_rot"
    named_rot.location = (-250, -340)

    named_scale = nodes.new("GeometryNodeInputNamedAttribute")
    named_scale.data_type = "FLOAT_VECTOR"
    named_scale.inputs["Name"].default_value = "bt_scale"
    named_scale.location = (-250, -480)

    inst_on_pts = nodes.new("GeometryNodeInstanceOnPoints")
    inst_on_pts.location = (80, 0)

    links.new(group_in.outputs["Geometry"], inst_on_pts.inputs["Points"])
    links.new(obj_info.outputs["Geometry"], inst_on_pts.inputs["Instance"])
    links.new(named_rot.outputs["Attribute"], inst_on_pts.inputs["Rotation"])
    links.new(named_scale.outputs["Attribute"], inst_on_pts.inputs["Scale"])
    links.new(inst_on_pts.outputs["Instances"], group_out.inputs["Geometry"])

    return ng


def apply_deduplication(cfg: DeduplicateConfig) -> Tuple[DeduplicationPlan, List[str]]:
    """Executes Stage 2 mesh deduplication and optional GN instancing collapse."""
    if not cfg.enabled:
        return DeduplicationPlan(), ["Mesh deduplication skipped by config"]

    import bpy
    from mathutils import Matrix, Vector

    records = extract_mesh_records()
    plan = plan_deduplication(
        records,
        quantize_m=cfg.quantize_m,
        gn_collapse_min_cluster=cfg.gn_collapse_min_cluster,
    )
    actions_log: List[str] = []
    objects_by_name = {o.name: o for o in bpy.data.objects}
    meshes_by_name = {m.name: m for m in bpy.data.meshes}

    for act in plan.actions:
        obj = objects_by_name.get(act.object_name)
        canon_mesh = meshes_by_name.get(act.canonical_mesh_name)
        if obj is None or canon_mesh is None:
            continue
        obj.data = canon_mesh
        dx, dy, dz = act.local_centroid_delta
        if abs(dx) > 1e-8 or abs(dy) > 1e-8 or abs(dz) > 1e-8:
            obj.matrix_world = obj.matrix_world @ Matrix.Translation(Vector((dx, dy, dz)))

    if plan.actions:
        # Batch-purge orphaned mesh datablocks freed by deduplication (avoids O(N^2) depsgraph churn)
        orphans = [mesh for mesh in list(bpy.data.meshes) if mesh.users == 0]
        orphan_names = {m.name for m in orphans}
        removed = _batch_remove_ids(bpy, orphans, bpy.data.meshes)
        for mname in orphan_names:
            meshes_by_name.pop(mname, None)
        actions_log.append(
            f"Deduplicated {plan.duplicate_objects_collapsed} mesh object(s) "
            f"(unique meshes {plan.unique_before} -> {plan.unique_after}, purged {removed} orphans)"
        )

    if cfg.geo_nodes_collapse and plan.gn_collapse_clusters:
        scene_col = bpy.context.scene.collection
        tmpl_col = bpy.data.collections.get("BT_Templates")
        if tmpl_col is None:
            tmpl_col = bpy.data.collections.new("BT_Templates")
            scene_col.children.link(tmpl_col)
        tmpl_col.hide_viewport = True
        tmpl_col.hide_render = True

        objects_to_remove = []
        for mesh_name, obj_names in plan.gn_collapse_clusters.items():
            cluster_objs = [objects_by_name.get(n) for n in obj_names]
            cluster_objs = [o for o in cluster_objs if o is not None and o.type == "MESH"]
            if len(cluster_objs) < cfg.gn_collapse_min_cluster:
                continue

            # Only collapse clean static un-parented, un-animated, un-constrained, shear-free objects
            def _is_gn_eligible(o) -> bool:
                if o.parent is not None or len(o.modifiers) > 0:
                    return False
                if getattr(o, "animation_data", None) is not None or len(o.constraints) > 0:
                    return False
                _, quat, scl = o.matrix_world.decompose()
                rebuilt = quat.to_matrix() @ Matrix.Diagonal(scl)
                orig = o.matrix_world.to_3x3()
                max_err = max(abs(rebuilt[r][c] - orig[r][c]) for r in range(3) for c in range(3))
                return max_err <= 1e-4

            eligible = [o for o in cluster_objs if _is_gn_eligible(o)]
            if len(eligible) < cfg.gn_collapse_min_cluster:
                continue

            canon_mesh = meshes_by_name.get(mesh_name)
            if canon_mesh is None:
                continue

            tmpl_obj = bpy.data.objects.new(f"BT_Template_{mesh_name}", canon_mesh)
            tmpl_col.objects.link(tmpl_obj)
            tmpl_obj.hide_viewport = True
            tmpl_obj.hide_render = True

            pts = []
            flat_rots: List[float] = []
            flat_scales: List[float] = []
            for o in eligible:
                loc, quat, scl = o.matrix_world.decompose()
                eul = quat.to_euler("XYZ")
                pts.append((loc.x, loc.y, loc.z))
                flat_rots.extend((eul.x, eul.y, eul.z))
                flat_scales.extend((scl.x, scl.y, scl.z))

            pc_mesh = bpy.data.meshes.new(f"BT_PointCloud_{mesh_name}")
            pc_mesh.from_pydata(pts, [], [])
            pc_mesh.update()

            rot_attr = pc_mesh.attributes.new(name="bt_rot", type="FLOAT_VECTOR", domain="POINT")
            scl_attr = pc_mesh.attributes.new(name="bt_scale", type="FLOAT_VECTOR", domain="POINT")
            rot_attr.data.foreach_set("vector", flat_rots)
            scl_attr.data.foreach_set("vector", flat_scales)

            pc_obj = bpy.data.objects.new(f"BT_GN_Instances_{mesh_name}", pc_mesh)
            scene_col.objects.link(pc_obj)

            gn_mod = pc_obj.modifiers.new(name="BT_Instances", type="NODES")
            gn_mod.node_group = _build_gn_instance_group(f"BT_GN_{mesh_name}", tmpl_obj)

            objects_to_remove.extend(eligible)
            actions_log.append(
                f"Collapsed {len(eligible)} instances of {mesh_name!r} into Geometry Nodes point cloud"
            )

        if objects_to_remove:
            _batch_remove_ids(bpy, objects_to_remove, bpy.data.objects)

    return plan, actions_log
