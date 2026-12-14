"""Stage 4: Architectural glass, water, volumetric, and UV_Bake shader surgery."""

from __future__ import annotations

from typing import List, Optional

from ..config import ShaderConfig
from ..core.shader_graph import plan_shader_surgery
from .audit import _get_input_socket, extract_material_descriptors


def _get_typed_socket(sockets, name: str, socket_type: str):
    for sock in sockets:
        if sock.name == name and sock.type == socket_type:
            return sock
    return sockets[name]


def _ensure_arch_glass_group(
    group_name: str = "BT_ArchGlass_Opt",
    shadow_tint_mix: float = 0.15,
    default_ior: float = 1.45,
):
    """Creates idempotent Blender 4.x/5.x Light-Path thin architectural glass node group."""
    import bpy

    existing = bpy.data.node_groups.get(group_name)
    if existing is not None:
        return existing

    ng = bpy.data.node_groups.new(name=group_name, type="ShaderNodeTree")
    ng.interface.new_socket(name="Shader", in_out="OUTPUT", socket_type="NodeSocketShader")
    base_in = ng.interface.new_socket(name="Base Color", in_out="INPUT", socket_type="NodeSocketColor")
    base_in.default_value = (0.92, 0.96, 0.98, 1.0)
    rough_in = ng.interface.new_socket(name="Roughness", in_out="INPUT", socket_type="NodeSocketFloat")
    rough_in.default_value = 0.05
    rough_in.min_value = 0.0
    rough_in.max_value = 1.0
    ior_in = ng.interface.new_socket(name="IOR", in_out="INPUT", socket_type="NodeSocketFloat")
    ior_in.default_value = default_ior
    ior_in.min_value = 1.0
    ior_in.max_value = 2.5
    ng.interface.new_socket(name="Normal", in_out="INPUT", socket_type="NodeSocketVector")

    nodes = ng.nodes
    links = ng.links

    g_in = nodes.new("NodeGroupInput")
    g_in.location = (-800, 0)
    g_out = nodes.new("NodeGroupOutput")
    g_out.location = (760, 0)

    lp = nodes.new("ShaderNodeLightPath")
    lp.location = (-520, 280)

    max_node = nodes.new("ShaderNodeMath")
    max_node.operation = "MAXIMUM"
    max_node.location = (-260, 280)
    links.new(lp.outputs["Is Shadow Ray"], max_node.inputs[0])
    links.new(lp.outputs["Is Diffuse Ray"], max_node.inputs[1])

    geom = nodes.new("ShaderNodeNewGeometry")
    geom.location = (-520, 480)

    # Fall back to Geometry.Normal when Group Input Normal is unlinked (0,0,0)
    vec_len = nodes.new("ShaderNodeVectorMath")
    vec_len.operation = "LENGTH"
    vec_len.location = (-640, -420)
    links.new(g_in.outputs["Normal"], vec_len.inputs[0])

    has_norm = nodes.new("ShaderNodeMath")
    has_norm.operation = "GREATER_THAN"
    has_norm.location = (-480, -420)
    has_norm.inputs[1].default_value = 0.001
    links.new(vec_len.outputs["Value"], has_norm.inputs[0])

    norm_mix = nodes.new("ShaderNodeMix")
    norm_mix.data_type = "VECTOR"
    norm_mix.location = (-320, -420)
    links.new(has_norm.outputs["Value"], _get_typed_socket(norm_mix.inputs, "Factor", "VALUE"))
    links.new(geom.outputs["Normal"], _get_typed_socket(norm_mix.inputs, "A", "VECTOR"))
    links.new(g_in.outputs["Normal"], _get_typed_socket(norm_mix.inputs, "B", "VECTOR"))
    eff_normal_out = _get_typed_socket(norm_mix.outputs, "Result", "VECTOR")

    tint_mix = nodes.new("ShaderNodeMix")
    tint_mix.data_type = "RGBA"
    tint_mix.location = (-440, 60)
    _get_typed_socket(tint_mix.inputs, "Factor", "VALUE").default_value = shadow_tint_mix
    _get_typed_socket(tint_mix.inputs, "A", "RGBA").default_value = (1.0, 1.0, 1.0, 1.0)
    links.new(g_in.outputs["Base Color"], _get_typed_socket(tint_mix.inputs, "B", "RGBA"))

    shadow_transp = nodes.new("ShaderNodeBsdfTransparent")
    shadow_transp.location = (-120, 120)
    links.new(_get_typed_socket(tint_mix.outputs, "Result", "RGBA"), shadow_transp.inputs["Color"])

    cam_transp = nodes.new("ShaderNodeBsdfTransparent")
    cam_transp.location = (-160, -120)
    links.new(g_in.outputs["Base Color"], cam_transp.inputs["Color"])

    glossy = nodes.new("ShaderNodeBsdfGlossy")
    glossy.location = (-160, -320)
    glossy.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    links.new(g_in.outputs["Roughness"], glossy.inputs["Roughness"])
    links.new(eff_normal_out, glossy.inputs["Normal"])

    fresnel = nodes.new("ShaderNodeFresnel")
    fresnel.location = (-440, -240)
    links.new(g_in.outputs["IOR"], fresnel.inputs["IOR"])
    links.new(eff_normal_out, fresnel.inputs["Normal"])

    cam_mix = nodes.new("ShaderNodeMixShader")
    cam_mix.location = (100, -160)
    links.new(fresnel.outputs["Fac"], cam_mix.inputs["Fac"])
    links.new(cam_transp.outputs["BSDF"], cam_mix.inputs[1])
    links.new(glossy.outputs["BSDF"], cam_mix.inputs[2])

    ray_mix = nodes.new("ShaderNodeMixShader")
    ray_mix.location = (320, 40)
    links.new(max_node.outputs["Value"], ray_mix.inputs["Fac"])
    links.new(cam_mix.outputs["Shader"], ray_mix.inputs[1])
    links.new(shadow_transp.outputs["BSDF"], ray_mix.inputs[2])

    # Exit backfaces of thin 2-sided panes pass through cleanly without fake TIR or double tint
    exit_transp = nodes.new("ShaderNodeBsdfTransparent")
    exit_transp.location = (320, 280)
    exit_transp.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)

    backface_mix = nodes.new("ShaderNodeMixShader")
    backface_mix.location = (540, 120)
    links.new(geom.outputs["Backfacing"], backface_mix.inputs["Fac"])
    links.new(ray_mix.outputs["Shader"], backface_mix.inputs[1])
    links.new(exit_transp.outputs["BSDF"], backface_mix.inputs[2])
    links.new(backface_mix.outputs["Shader"], g_out.inputs["Shader"])

    return ng


def _find_surface_output(mat) -> Optional[object]:
    for node in mat.node_tree.nodes:
        if node.type == "OUTPUT_MATERIAL" and getattr(node, "is_active_output", True):
            return node
    for node in mat.node_tree.nodes:
        if node.type == "OUTPUT_MATERIAL":
            return node
    return None


def _wrap_material_with_group(mat, group, is_water: bool) -> bool:
    out_node = _find_surface_output(mat)
    if out_node is None:
        return False
    surf_in = out_node.inputs.get("Surface")
    if surf_in is None or not surf_in.is_linked:
        return False

    src_socket = surf_in.links[0].from_socket
    src_node = src_socket.node
    if src_node.type == "GROUP" and src_node.node_tree is not None and src_node.node_tree.name.startswith("BT_"):
        return False

    nodes = mat.node_tree.nodes
    links = mat.node_tree.links

    grp_node = nodes.new("ShaderNodeGroup")
    grp_node.node_tree = group
    grp_node.name = f"BT_{'Water' if is_water else 'ArchGlass'}"
    grp_node.location = (out_node.location.x - 240, out_node.location.y)

    # Preserve upstream Base Color, Roughness, and Normal links/values when available
    base_sock = _get_input_socket(src_node.inputs, "Base Color", "Color")
    rough_sock = _get_input_socket(src_node.inputs, "Roughness")
    norm_sock = _get_input_socket(src_node.inputs, "Normal")

    if base_sock is not None:
        if base_sock.is_linked:
            links.new(base_sock.links[0].from_socket, grp_node.inputs["Base Color"])
        else:
            grp_node.inputs["Base Color"].default_value = tuple(base_sock.default_value)

    if rough_sock is not None:
        if rough_sock.is_linked:
            links.new(rough_sock.links[0].from_socket, grp_node.inputs["Roughness"])
        else:
            grp_node.inputs["Roughness"].default_value = float(rough_sock.default_value)

    if norm_sock is not None and norm_sock.is_linked:
        links.new(norm_sock.links[0].from_socket, grp_node.inputs["Normal"])

    ior_sock = _get_input_socket(src_node.inputs, "IOR")
    if is_water:
        grp_node.inputs["IOR"].default_value = 1.333
    elif ior_sock is not None and not ior_sock.is_linked:
        grp_node.inputs["IOR"].default_value = float(ior_sock.default_value)
    else:
        grp_node.inputs["IOR"].default_value = 1.45

    links.new(grp_node.outputs["Shader"], surf_in)
    return True


def _ensure_foliage_group(group_name: str = "BT_Foliage_Opt"):
    """Creates idempotent Blender 4.x/5.x Light-Path foliage translucency bypass group."""
    import bpy

    existing = bpy.data.node_groups.get(group_name)
    if existing is not None:
        return existing

    ng = bpy.data.node_groups.new(name=group_name, type="ShaderNodeTree")
    ng.interface.new_socket(name="Shader", in_out="OUTPUT", socket_type="NodeSocketShader")
    ng.interface.new_socket(name="Shader", in_out="INPUT", socket_type="NodeSocketShader")
    base_in = ng.interface.new_socket(name="Base Color", in_out="INPUT", socket_type="NodeSocketColor")
    base_in.default_value = (0.18, 0.34, 0.14, 1.0)
    alpha_in = ng.interface.new_socket(name="Alpha", in_out="INPUT", socket_type="NodeSocketFloat")
    alpha_in.default_value = 1.0
    alpha_in.min_value = 0.0
    alpha_in.max_value = 1.0

    nodes = ng.nodes
    links = ng.links

    g_in = nodes.new("NodeGroupInput")
    g_in.location = (-600, 0)
    g_out = nodes.new("NodeGroupOutput")
    g_out.location = (540, 0)

    lp = nodes.new("ShaderNodeLightPath")
    lp.location = (-360, 260)

    max_node = nodes.new("ShaderNodeMath")
    max_node.operation = "MAXIMUM"
    max_node.location = (-120, 260)
    links.new(lp.outputs["Is Diffuse Ray"], max_node.inputs[0])
    links.new(lp.outputs["Is Shadow Ray"], max_node.inputs[1])

    transp = nodes.new("ShaderNodeBsdfTransparent")
    transp.location = (-120, -100)
    transp.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)

    diff = nodes.new("ShaderNodeBsdfDiffuse")
    diff.location = (-120, -260)
    links.new(g_in.outputs["Base Color"], diff.inputs["Color"])

    alpha_mix = nodes.new("ShaderNodeMixShader")
    alpha_mix.location = (120, -160)
    links.new(g_in.outputs["Alpha"], alpha_mix.inputs["Fac"])
    links.new(transp.outputs["BSDF"], alpha_mix.inputs[1])
    links.new(diff.outputs["BSDF"], alpha_mix.inputs[2])

    final_mix = nodes.new("ShaderNodeMixShader")
    final_mix.location = (340, 40)
    links.new(max_node.outputs["Value"], final_mix.inputs["Fac"])
    links.new(g_in.outputs["Shader"], final_mix.inputs[1])
    links.new(alpha_mix.outputs["Shader"], final_mix.inputs[2])
    links.new(final_mix.outputs["Shader"], g_out.inputs["Shader"])

    return ng


def _wrap_foliage_with_group(mat, group) -> bool:
    out_node = _find_surface_output(mat)
    if out_node is None:
        return False
    surf_in = out_node.inputs.get("Surface")
    if surf_in is None or not surf_in.is_linked:
        return False

    src_socket = surf_in.links[0].from_socket
    src_node = src_socket.node
    if src_node.type == "GROUP" and src_node.node_tree is not None and src_node.node_tree.name.startswith("BT_"):
        return False

    nodes = mat.node_tree.nodes
    links = mat.node_tree.links

    grp_node = nodes.new("ShaderNodeGroup")
    grp_node.node_tree = group
    grp_node.name = "BT_Foliage"
    grp_node.location = (out_node.location.x - 240, out_node.location.y)

    links.new(src_socket, grp_node.inputs["Shader"])

    # Locate Base Color / Alpha on source node or fallback BSDF inside the material
    color_node = src_node
    if _get_input_socket(color_node.inputs, "Base Color", "Color") is None:
        for cand in nodes:
            if cand.type in {"BSDF_PRINCIPLED", "BSDF_DIFFUSE", "BSDF_TRANSLUCENT"}:
                color_node = cand
                break

    base_sock = _get_input_socket(color_node.inputs, "Base Color", "Color")
    if base_sock is not None:
        if base_sock.is_linked:
            links.new(base_sock.links[0].from_socket, grp_node.inputs["Base Color"])
        else:
            grp_node.inputs["Base Color"].default_value = tuple(base_sock.default_value)

    alpha_sock = _get_input_socket(color_node.inputs, "Alpha")
    if alpha_sock is not None:
        if alpha_sock.is_linked:
            links.new(alpha_sock.links[0].from_socket, grp_node.inputs["Alpha"])
        else:
            grp_node.inputs["Alpha"].default_value = float(alpha_sock.default_value)

    links.new(grp_node.outputs["Shader"], surf_in)
    return True


def _tune_material_volume(mat, is_homogeneous: bool, profile_name: str) -> str:
    m_cycles = getattr(mat, "cycles", None)
    if m_cycles is None:
        return "material_cycles_unavailable"
    is_prev = profile_name.strip().lower() == "preview"
    if is_homogeneous:
        if hasattr(m_cycles, "volume_sampling"):
            try:
                m_cycles.volume_sampling = "EQUIANGULAR"
            except Exception:
                pass
        if hasattr(m_cycles, "volume_step_rate"):
            m_cycles.volume_step_rate = 6.0 if is_prev else 4.0
        return f"equiangular_step_{m_cycles.volume_step_rate:.1f}"
    if hasattr(m_cycles, "volume_step_rate"):
        m_cycles.volume_step_rate = 4.0 if is_prev else 2.0
    return f"heterogeneous_step_{getattr(m_cycles, 'volume_step_rate', 2.0):.1f}"


def _tune_world_volume(profile_name: str) -> Optional[str]:
    import bpy

    world = getattr(bpy.context.scene, "world", None)
    if world is None or not world.use_nodes or world.node_tree is None:
        return None
    has_vol = any(
        n.type in {"PRINCIPLED_VOLUME", "VOLUME_SCATTER", "VOLUME_ABSORPTION"}
        for n in world.node_tree.nodes
    )
    if not has_vol:
        return None
    w_cycles = getattr(world, "cycles", None)
    if w_cycles is None:
        return None
    is_prev = profile_name.strip().lower() == "preview"
    if hasattr(w_cycles, "volume_sampling"):
        try:
            w_cycles.volume_sampling = "EQUIANGULAR"
        except Exception:
            pass
    if hasattr(w_cycles, "volume_step_size"):
        w_cycles.volume_step_size = 4.0 if is_prev else 2.0
    return f"Tuned world volume (EQUIANGULAR, step_size={getattr(w_cycles, 'volume_step_size', 2.0):.1f})"


def _optimize_ao_nodes(mat, max_samples: int = 2) -> int:
    """Caps Ambient Occlusion samples and culls secondary bounce AO rays via Is Camera Ray."""
    nt = mat.node_tree
    nodes = nt.nodes
    links = nt.links

    ao_nodes = [
        n for n in nodes if n.type == "AMBIENT_OCCLUSION" and not n.get("bt_ao_optimized")
    ]
    if not ao_nodes:
        return 0

    lp = next((n for n in nodes if n.type == "LIGHT_PATH"), None)
    if lp is None:
        lp = nodes.new("ShaderNodeLightPath")
        lp.location = (-400, 320)

    optimized = 0
    for ao_node in ao_nodes:
        if hasattr(ao_node, "samples"):
            ao_node.samples = min(int(ao_node.samples), max(1, int(max_samples)))

        ao_sock = ao_node.outputs.get("AO")
        if ao_sock is not None and ao_sock.is_linked:
            targets = [lnk.to_socket for lnk in list(ao_sock.links)]
            for lnk in list(ao_sock.links):
                links.remove(lnk)
            mix_f = nodes.new("ShaderNodeMix")
            mix_f.data_type = "FLOAT"
            mix_f.location = (ao_node.location.x + 190, ao_node.location.y + 40)
            _get_typed_socket(mix_f.inputs, "A", "VALUE").default_value = 1.0
            links.new(lp.outputs["Is Camera Ray"], _get_typed_socket(mix_f.inputs, "Factor", "VALUE"))
            links.new(ao_sock, _get_typed_socket(mix_f.inputs, "B", "VALUE"))
            res_f = _get_typed_socket(mix_f.outputs, "Result", "VALUE")
            for dst in targets:
                links.new(res_f, dst)

        col_sock = ao_node.outputs.get("Color")
        if col_sock is not None and col_sock.is_linked:
            targets = [lnk.to_socket for lnk in list(col_sock.links)]
            for lnk in list(col_sock.links):
                links.remove(lnk)
            mix_c = nodes.new("ShaderNodeMix")
            mix_c.data_type = "RGBA"
            mix_c.location = (ao_node.location.x + 190, ao_node.location.y - 120)
            ao_col_in = ao_node.inputs.get("Color")
            if ao_col_in is not None and ao_col_in.is_linked:
                links.new(ao_col_in.links[0].from_socket, _get_typed_socket(mix_c.inputs, "A", "RGBA"))
            else:
                _get_typed_socket(mix_c.inputs, "A", "RGBA").default_value = (1.0, 1.0, 1.0, 1.0)
            links.new(lp.outputs["Is Camera Ray"], _get_typed_socket(mix_c.inputs, "Factor", "VALUE"))
            links.new(col_sock, _get_typed_socket(mix_c.inputs, "B", "RGBA"))
            res_c = _get_typed_socket(mix_c.outputs, "Result", "RGBA")
            for dst in targets:
                links.new(res_c, dst)

        ao_node["bt_ao_optimized"] = True
        optimized += 1

    return optimized


def _ensure_uv_bake_on_materials(material_names: set[str], auto_create: bool) -> int:
    import bpy

    fixed = 0
    for obj in bpy.data.objects:
        if obj.type != "MESH" or obj.data is None:
            continue
        mesh = obj.data
        uses_target = any(
            slot.material is not None and slot.material.name in material_names
            for slot in obj.material_slots
        )
        if not uses_target:
            continue
        if "UV_Bake" not in mesh.uv_layers and auto_create:
            mesh.uv_layers.new(name="UV_Bake")
            fixed += 1
    return fixed


def apply_shader_surgery(profile_name: str, cfg: ShaderConfig) -> List[str]:
    """Executes Stage 4 shader, water, volumetric, and UV_Bake optimization."""
    import bpy

    descriptors = extract_material_descriptors()
    actions = plan_shader_surgery(descriptors, profile_name=profile_name, cfg=cfg)
    actions_log: List[str] = []

    glass_group = None
    water_group = None
    foliage_group = None
    uv_check_mats = set()

    for act in actions:
        mat = bpy.data.materials.get(act.material_name)
        if mat is None or not mat.use_nodes or mat.node_tree is None:
            continue

        if act.action_type == "arch_glass":
            if glass_group is None:
                glass_group = _ensure_arch_glass_group("BT_ArchGlass_Opt", shadow_tint_mix=0.15, default_ior=1.45)
            if _wrap_material_with_group(mat, glass_group, is_water=False):
                actions_log.append(f"Optimized thin glass shader: {mat.name} ({act.reason})")

        elif act.action_type == "water":
            if water_group is None:
                water_group = _ensure_arch_glass_group("BT_Water_Opt", shadow_tint_mix=0.35, default_ior=1.333)
            if _wrap_material_with_group(mat, water_group, is_water=True):
                actions_log.append(f"Optimized water shader: {mat.name} ({act.reason})")

        elif act.action_type == "foliage":
            if foliage_group is None:
                foliage_group = _ensure_foliage_group("BT_Foliage_Opt")
            if _wrap_foliage_with_group(mat, foliage_group):
                actions_log.append(f"Optimized foliage shader: {mat.name} ({act.reason})")

        elif act.action_type == "volume":
            detail = _tune_material_volume(
                mat,
                is_homogeneous=(act.reason == "homogeneous_volume"),
                profile_name=profile_name,
            )
            actions_log.append(f"Tuned volumetric shader: {mat.name} ({act.reason}, {detail})")

        elif act.action_type == "ao_cull":
            cnt = _optimize_ao_nodes(mat, max_samples=cfg.ao_max_samples)
            if cnt > 0:
                actions_log.append(
                    f"Culled indirect AO rays: {mat.name} ({cnt} node(s), samples<={cfg.ao_max_samples}, camera-ray gated)"
                )

        elif act.action_type == "uv_bake_check":
            uv_check_mats.add(mat.name)

    if cfg.tune_volumetrics:
        world_msg = _tune_world_volume(profile_name)
        if world_msg:
            actions_log.append(world_msg)

    if uv_check_mats:
        created_uvs = _ensure_uv_bake_on_materials(uv_check_mats, auto_create=cfg.auto_create_uv_bake)
        actions_log.append(
            f"Validated UV_Bake across {len(uv_check_mats)} GameDev material(s) (created {created_uvs} layer(s))"
        )

    return actions_log
