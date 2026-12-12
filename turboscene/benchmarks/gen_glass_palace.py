"""Self-contained procedural Glass Palace & Pool stress scene generator (bpy)."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys
from typing import Tuple


def _create_uninstanced_box(
    name: str,
    location: Tuple[float, float, float],
    scale: Tuple[float, float, float],
    material,
    collection,
):
    import bpy
    import bmesh

    mesh = bpy.data.meshes.new(f"{name}_mesh")
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new(name, mesh)
    obj.location = location
    obj.scale = scale
    obj.data.materials.append(material)
    collection.objects.link(obj)
    return obj


def _make_naive_glass_material(name: str):
    import bpy

    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    bsdf = next((n for n in nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf is not None:
        bsdf.inputs["Base Color"].default_value = (0.86, 0.94, 0.97, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.04
        sock = bsdf.inputs.get("Transmission Weight") or bsdf.inputs.get("Transmission")
        if sock is not None:
            sock.default_value = 1.0
    return mat


def _make_iron_material(name: str):
    import bpy

    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    bsdf = next((n for n in nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf is not None:
        bsdf.inputs["Base Color"].default_value = (0.12, 0.14, 0.16, 1.0)
        bsdf.inputs["Metallic"].default_value = 0.85
        bsdf.inputs["Roughness"].default_value = 0.42
    return mat


def _make_water_material(name: str, with_ripples: bool = False):
    import bpy

    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    bsdf = next((n for n in nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf is not None:
        bsdf.inputs["Base Color"].default_value = (0.18, 0.36, 0.42, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.02
        sock = bsdf.inputs.get("Transmission Weight") or bsdf.inputs.get("Transmission")
        if sock is not None:
            sock.default_value = 0.95
        if with_ripples:
            tex_coord = nodes.new("ShaderNodeTexCoord")
            noise = nodes.new("ShaderNodeTexNoise")
            noise.inputs["Scale"].default_value = 18.0
            noise.inputs["Detail"].default_value = 4.0
            bump = nodes.new("ShaderNodeBump")
            bump.inputs["Strength"].default_value = 0.08
            links.new(tex_coord.outputs["Object"], noise.inputs["Vector"])
            links.new(noise.outputs["Fac"], bump.inputs["Height"])
            links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def _make_foliage_material(name: str):
    import bpy

    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    bsdf = next((n for n in nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf is not None:
        bsdf.inputs["Base Color"].default_value = (0.14, 0.34, 0.12, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.45
        sub_sock = bsdf.inputs.get("Subsurface Weight") or bsdf.inputs.get("Subsurface")
        if sub_sock is not None:
            sub_sock.default_value = 0.35
    return mat


def _make_haze_material(name: str):
    import bpy

    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    nodes.clear()
    out_node = nodes.new("ShaderNodeOutputMaterial")
    vol_node = nodes.new("ShaderNodeVolumePrincipled")
    vol_node.inputs["Density"].default_value = 0.008
    if "Anisotropy" in vol_node.inputs:
        vol_node.inputs["Anisotropy"].default_value = 0.55
    links.new(vol_node.outputs["Volume"], out_node.inputs["Volume"])
    return mat


def _make_stone_material(name: str):
    import bpy

    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    bsdf = next((n for n in nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf is not None:
        bsdf.inputs["Base Color"].default_value = (0.36, 0.34, 0.31, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.78
    return mat


def generate_glass_palace(
    output_path: Path,
    bays_x: int = 24,
    bays_y: int = 10,
    with_haze_and_foliage: bool = False,
) -> int:
    """Builds an uninstanced iron-and-glass hall + pool stress .blend."""
    import bpy

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    col = scene.collection

    mat_glass = _make_naive_glass_material("Palace_Glass_Pane")
    mat_iron = _make_iron_material("Cast_Iron_Rib")
    mat_water = _make_water_material("Reflecting_Pool_Water", with_ripples=with_haze_and_foliage)
    mat_stone = _make_stone_material("Plinth_Stone")

    # Floor & reflecting pool
    _create_uninstanced_box("Hall_Floor", (0.0, 0.0, -0.25), (60.0, 28.0, 0.5), mat_stone, col)
    _create_uninstanced_box("Central_Pool", (0.0, 0.0, 0.02), (34.0, 8.0, 0.04), mat_water, col)

    obj_count = 2
    bay_w = 2.2
    span_y = 18.0
    height_z = 11.0

    # Generate intentionally uninstanced columns, mullions, trusses, and thin glass panes
    for ix in range(-bays_x // 2, bays_x // 2):
        x = ix * bay_w
        for side in (-1.0, 1.0):
            y = side * (span_y * 0.5)
            _create_uninstanced_box(f"Column_{obj_count}", (x, y, height_z * 0.5), (0.28, 0.28, height_z), mat_iron, col)
            _create_uninstanced_box(f"Mullion_{obj_count}", (x + bay_w * 0.5, y, height_z * 0.5), (0.08, 0.08, height_z), mat_iron, col)
            _create_uninstanced_box(f"WallGlass_{obj_count}", (x + bay_w * 0.5, y, height_z * 0.5), (bay_w - 0.12, 0.02, height_z - 0.4), mat_glass, col)
            obj_count += 3

        for iy in range(-bays_y // 2, bays_y // 2):
            y_mid = (iy + 0.5) * (span_y / bays_y)
            arch_z = height_z + 3.2 * math.cos((y_mid / (span_y * 0.5)) * (math.pi * 0.45))
            _create_uninstanced_box(f"RoofRib_{obj_count}", (x, y_mid, arch_z), (0.12, (span_y / bays_y), 0.18), mat_iron, col)
            _create_uninstanced_box(f"RoofGlass_{obj_count}", (x + bay_w * 0.5, y_mid, arch_z + 0.08), (bay_w - 0.1, (span_y / bays_y) - 0.08, 0.02), mat_glass, col)
            _create_uninstanced_box(f"Purlin_{obj_count}", (x + bay_w * 0.5, y_mid, arch_z - 0.06), (bay_w, 0.07, 0.07), mat_iron, col)
            obj_count += 3

    # Sunlit Nishita sky world
    world = bpy.data.worlds.new("Palace_Sky")
    scene.world = world
    world.use_nodes = True
    wnodes = world.node_tree.nodes
    wlinks = world.node_tree.links
    wnodes.clear()
    w_out = wnodes.new("ShaderNodeOutputWorld")
    w_bg = wnodes.new("ShaderNodeBackground")
    w_sky = wnodes.new("ShaderNodeTexSky")
    sky_items = {item.identifier for item in w_sky.bl_rna.properties["sky_type"].enum_items}
    for candidate_sky in ("MULTIPLE_SCATTERING", "NISHITA", "SINGLE_SCATTERING", "HOSEK_WILKIE"):
        if candidate_sky in sky_items:
            w_sky.sky_type = candidate_sky
            break
    if hasattr(w_sky, "sun_elevation"):
        w_sky.sun_elevation = math.radians(28.0)
    if hasattr(w_sky, "sun_rotation"):
        w_sky.sun_rotation = math.radians(38.0)
    wlinks.new(w_sky.outputs["Color"], w_bg.inputs["Color"])
    wlinks.new(w_bg.outputs["Background"], w_out.inputs["Surface"])

    # 12-frame architectural wide-angle (28mm) flythrough camera down the nave
    cam_data = bpy.data.cameras.new("FlythroughCam")
    cam_data.lens = 28.0
    cam_obj = bpy.data.objects.new("FlythroughCam", cam_data)
    col.objects.link(cam_obj)
    scene.camera = cam_obj
    scene.frame_start = 1
    scene.frame_end = 12

    for f, pos_x, pos_y, pos_z, rot_x, rot_z in (
        (1, -20.0, -2.5, 3.5, 95.0, -83.0),
        (12, -8.0, -1.5, 4.0, 94.0, -86.0),
    ):
        scene.frame_set(f)
        cam_obj.location = (pos_x, pos_y, pos_z)
        cam_obj.rotation_euler = (math.radians(rot_x), 0.0, math.radians(rot_z))
        cam_obj.keyframe_insert(data_path="location", frame=f)
        cam_obj.keyframe_insert(data_path="rotation_euler", frame=f)

    # Naive unoptimized Cycles defaults on the same GPU backend for apples-to-apples comparison
    if with_haze_and_foliage:
        mat_haze = _make_haze_material("Conservatory_Haze")
        _create_uninstanced_box("Haze_Domain", (0.0, 0.0, 6.5), (55.0, 20.0, 14.0), mat_haze, col)
        mat_palm = _make_foliage_material("Palm_Foliage_Mat")
        for idx in range(12):
            px = -14.0 + (idx // 2) * 4.5
            py = -5.5 if (idx % 2 == 0) else 5.5
            frond = _create_uninstanced_box(
                f"Palm_Frond_{idx}",
                (px, py, 2.2),
                (1.6, 0.55, 0.06),
                mat_palm,
                col,
            )
            frond.rotation_euler = (math.radians(18.0), math.radians(-12.0), math.radians(idx * 35.0))
        obj_count += 13

    pkg_root = str(Path(__file__).resolve().parents[2])
    if pkg_root not in sys.path:
        sys.path.insert(0, pkg_root)
    from turboscene.passes.cycles_tuner import _configure_best_cycles_device

    _configure_best_cycles_device(scene)
    scene.render.engine = "CYCLES"
    scene.render.resolution_x = 1280
    scene.render.resolution_y = 720
    scene.render.use_persistent_data = False
    scene.cycles.samples = 256
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.use_light_tree = False

    output_path.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(output_path))
    return obj_count


def main() -> int:
    tail = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else sys.argv[1:]
    parser = argparse.ArgumentParser(description="Generate Glass Palace stress .blend")
    parser.add_argument("--output", required=True)
    parser.add_argument("--bays-x", type=int, default=24)
    parser.add_argument("--bays-y", type=int, default=10)
    parser.add_argument("--with-haze-and-foliage", action="store_true")
    args = parser.parse_args(tail)

    count = generate_glass_palace(
        Path(args.output),
        bays_x=args.bays_x,
        bays_y=args.bays_y,
        with_haze_and_foliage=bool(args.with_haze_and_foliage),
    )
    print(f"Generated Glass Palace stress scene ({count} objects) -> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
