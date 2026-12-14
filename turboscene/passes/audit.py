"""Stage 1: Read-only Blender scene inspection and bottleneck telemetry."""

from __future__ import annotations

from typing import List, Optional, Tuple

from ..core.audit_scoring import SceneMetrics, compute_bottleneck_score
from ..core.mesh_signature import MeshRecord, Vec3, plan_deduplication
from ..core.shader_graph import (
    MaterialDescriptor,
    classify_foliage,
    classify_glass,
    classify_heavy_ao,
    classify_volume,
    classify_volume_detail,
    classify_water,
)


def _socket_value(socket, default: float = 0.0) -> float:
    try:
        val = socket.default_value
        return float(val)
    except Exception:
        return default


def _get_input_socket(inputs, *names: str):
    for name in names:
        sock = inputs.get(name)
        if sock is not None:
            return sock
    return None


def _get_protection_reason(obj) -> Optional[str]:
    if obj.get("bt_preserve"):
        return "bt_preserve"
    mesh = obj.data
    if mesh is None:
        return "no_mesh_data"
    if len(mesh.vertices) == 0:
        return "empty_mesh"
    for mod in obj.modifiers:
        if mod.type in {"ARMATURE", "CLOTH", "FLUID", "SOFT_BODY"}:
            return f"modifier:{mod.type}"
    if getattr(mesh, "shape_keys", None) is not None and len(mesh.shape_keys.key_blocks) > 0:
        return "shape_keys"
    if getattr(mesh, "animation_data", None) is not None:
        return "mesh_animation_data"
    return None


def extract_mesh_records() -> List[MeshRecord]:
    """Extracts normalized MeshRecord snapshots from active Blender mesh objects."""
    import bpy

    records: List[MeshRecord] = []
    for obj in bpy.data.objects:
        if obj.type != "MESH" or obj.data is None:
            continue
        mesh = obj.data
        verts = tuple((float(v.co.x), float(v.co.y), float(v.co.z)) for v in mesh.vertices)
        faces = tuple(tuple(int(vi) for vi in p.vertices) for p in mesh.polygons)
        mat_slots = tuple(slot.material.name if slot.material else "" for slot in obj.material_slots)
        face_mats = tuple(int(p.material_index) for p in mesh.polygons)

        sharp_count = 0
        sharp_attr = mesh.attributes.get("sharp_edge") if hasattr(mesh, "attributes") else None
        if sharp_attr is not None and hasattr(sharp_attr, "data"):
            sharp_count = sum(1 for item in sharp_attr.data if getattr(item, "value", False))
        else:
            sharp_count = sum(1 for e in mesh.edges if getattr(e, "use_edge_sharp", False))

        mw = obj.matrix_world
        mat4 = tuple(tuple(float(mw[r][c]) for c in range(4)) for r in range(4))

        records.append(
            MeshRecord(
                object_name=obj.name,
                mesh_name=mesh.name,
                verts=verts,
                faces=faces,
                edge_count=len(mesh.edges),
                material_slots=mat_slots,
                face_material_indices=face_mats,
                uv_layer_count=len(mesh.uv_layers),
                sharp_edge_count=sharp_count,
                protected_reason=_get_protection_reason(obj),
                world_matrix_4x4=mat4,  # type: ignore[arg-type]
            )
        )
    return records


def extract_material_descriptors() -> List[MaterialDescriptor]:
    """Extracts normalized MaterialDescriptor snapshots from active Blender materials."""
    import bpy
    from mathutils import Vector

    mat_bbox_dims: dict[str, List[Vec3]] = {}
    mat_z_dom: dict[str, List[float]] = {}
    mat_has_uv: dict[str, bool] = {}

    for obj in bpy.data.objects:
        if obj.type != "MESH" or obj.data is None:
            continue
        mesh = obj.data
        has_uv_bake = "UV_Bake" in mesh.uv_layers or len(mesh.uv_layers) > 0
        corners = [obj.matrix_world @ Vector(corner) for corner in obj.bound_box]
        xs = [c.x for c in corners]
        ys = [c.y for c in corners]
        zs = [c.z for c in corners]
        dims: Vec3 = (max(xs) - min(xs), max(ys) - min(ys), max(zs) - min(zs))

        z_dom = 0.0
        if len(mesh.polygons) > 0:
            # World-space vector area: |det(A)| * ||A^-T @ (area * n_local)||
            inv_t = obj.matrix_world.to_3x3().inverted_safe().transposed()
            total_area = 0.0
            z_area = 0.0
            for poly in mesh.polygons:
                w_vec = inv_t @ (poly.normal * float(poly.area))
                w_area = max(float(w_vec.length), 1e-10)
                wn_z = abs(float(w_vec.z)) / w_area
                total_area += w_area
                if wn_z >= 0.90:
                    z_area += w_area
            if total_area > 0.0:
                z_dom = z_area / total_area

        for slot in obj.material_slots:
            if slot.material is None:
                continue
            mname = slot.material.name
            mat_bbox_dims.setdefault(mname, []).append(dims)
            mat_z_dom.setdefault(mname, []).append(z_dom)
            mat_has_uv[mname] = mat_has_uv.get(mname, True) and has_uv_bake

    descriptors: List[MaterialDescriptor] = []
    for mat in bpy.data.materials:
        if not mat.use_nodes or mat.node_tree is None:
            continue
        nodes = mat.node_tree.nodes
        node_types = tuple(n.type for n in nodes)
        transmission = 0.0
        subsurface = 0.0
        has_glass_bsdf = False
        has_translucent_bsdf = False
        has_alpha_cutout = False
        has_bt_group = False
        has_lp = False
        has_vol = False
        vol_homogeneous = False
        has_ungated_ao = False
        max_ao_samples = 0

        for node in nodes:
            if node.type == "BSDF_PRINCIPLED":
                sock = _get_input_socket(node.inputs, "Transmission Weight", "Transmission")
                if sock is not None:
                    transmission = max(transmission, _socket_value(sock, 0.0))
                sub_sock = _get_input_socket(node.inputs, "Subsurface Weight", "Subsurface")
                if sub_sock is not None:
                    subsurface = max(subsurface, _socket_value(sub_sock, 0.0))
                alpha_sock = _get_input_socket(node.inputs, "Alpha")
                if alpha_sock is not None:
                    if alpha_sock.is_linked or _socket_value(alpha_sock, 1.0) < 0.99:
                        has_alpha_cutout = True
            elif node.type == "BSDF_GLASS":
                has_glass_bsdf = True
            elif node.type == "BSDF_TRANSLUCENT":
                has_translucent_bsdf = True
            elif node.type == "BSDF_TRANSPARENT":
                if "BSDF_DIFFUSE" in node_types or "BSDF_PRINCIPLED" in node_types:
                    has_alpha_cutout = True
            elif node.type == "LIGHT_PATH":
                has_lp = True
            elif node.type == "GROUP" and node.node_tree is not None:
                if node.node_tree.name.startswith("BT_"):
                    has_bt_group = True
            elif node.type in {"PRINCIPLED_VOLUME", "VOLUME_SCATTER", "VOLUME_ABSORPTION"}:
                has_vol = True
                dens_sock = _get_input_socket(node.inputs, "Density")
                if dens_sock is None or not dens_sock.is_linked:
                    vol_homogeneous = True
            elif node.type == "AMBIENT_OCCLUSION":
                ao_samples = int(getattr(node, "samples", 16))
                max_ao_samples = max(max_ao_samples, ao_samples)
                if not node.get("bt_ao_optimized"):
                    has_ungated_ao = True

        z_list = mat_z_dom.get(mat.name, [])
        avg_z = sum(z_list) / len(z_list) if z_list else 0.0

        descriptors.append(
            MaterialDescriptor(
                name=mat.name,
                node_types=node_types,
                transmission_weight=transmission,
                has_glass_bsdf=has_glass_bsdf,
                has_bt_group=has_bt_group,
                has_light_path_bypass=has_lp,
                has_volume=has_vol,
                subsurface_weight=subsurface,
                has_translucent_bsdf=has_translucent_bsdf,
                has_alpha_cutout=has_alpha_cutout,
                volume_is_homogeneous=vol_homogeneous,
                has_heavy_ao=bool(has_ungated_ao and (max_ao_samples > 2 or not has_lp)),
                max_ao_samples=max_ao_samples,
                assigned_bbox_dims=tuple(mat_bbox_dims.get(mat.name, ())),
                normal_z_dominance=avg_z,
                has_uv_bake=mat_has_uv.get(mat.name, False),
                is_export_glb=True,
            )
        )
    return descriptors


def audit_scene() -> Tuple[SceneMetrics, int, List[str]]:
    """Collects read-only SceneMetrics and computes the 0-100 bottleneck score."""
    import bpy

    scene = bpy.context.scene
    cycles = getattr(scene, "cycles", None)

    records = extract_mesh_records()
    dedup_plan = plan_deduplication(records)

    mesh_objects = len(records)
    unique_meshes = len({r.mesh_name for r in records})
    evaluated_polygons = sum(len(r.faces) for r in records)

    subsurf_mods = 0
    bool_mods = 0
    for obj in bpy.data.objects:
        if obj.type != "MESH":
            continue
        for mod in obj.modifiers:
            if mod.type == "SUBSURF" and mod.show_render and mod.render_levels > 0:
                subsurf_mods += 1
            elif mod.type == "BOOLEAN" and mod.show_render:
                bool_mods += 1

    descriptors = extract_material_descriptors()
    glass_unopt = sum(1 for d in descriptors if classify_glass(d)[0])
    water_unopt = sum(1 for d in descriptors if classify_water(d)[0])
    foliage_unopt = sum(1 for d in descriptors if classify_foliage(d)[0])
    ao_heavy = sum(1 for d in descriptors if classify_heavy_ao(d)[0])
    vol_mats = sum(1 for d in descriptors if classify_volume(d))
    homo_vol_mats = sum(
        1 for d in descriptors if classify_volume_detail(d) == (True, "homogeneous_volume")
    )

    device = "CPU"
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        device = str(getattr(prefs, "compute_device_type", "CPU") or "CPU")
    except Exception:
        pass

    metrics = SceneMetrics(
        mesh_objects=mesh_objects,
        unique_meshes=unique_meshes,
        estimated_duplicate_objects=dedup_plan.duplicate_objects_collapsed,
        evaluated_polygons=evaluated_polygons,
        subsurf_render_modifiers=subsurf_mods,
        unapplied_boolean_modifiers=bool_mods,
        unoptimized_glass_materials=glass_unopt,
        unoptimized_water_materials=water_unopt,
        unoptimized_foliage_materials=foliage_unopt,
        heavy_ao_materials=ao_heavy,
        volume_materials=vol_mats,
        homogeneous_volume_materials=homo_vol_mats,
        use_persistent_data=bool(getattr(scene.render, "use_persistent_data", False)),
        use_adaptive_sampling=bool(getattr(cycles, "use_adaptive_sampling", False)) if cycles else False,
        use_light_tree=bool(getattr(cycles, "use_light_tree", False)) if cycles else False,
        max_bounces=int(getattr(cycles, "max_bounces", 12)) if cycles else 12,
        transmission_bounces=int(getattr(cycles, "transmission_bounces", 12)) if cycles else 12,
        volume_bounces=int(getattr(cycles, "volume_bounces", 0)) if cycles else 0,
        samples=int(getattr(cycles, "samples", 4096)) if cycles else 0,
        cycles_device=device,
    )
    score, findings = compute_bottleneck_score(metrics)
    return metrics, score, findings
