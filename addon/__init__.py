"""Blender 4.2+ Extension UI for TurboScene (View3D -> Sidebar -> TurboScene)."""

from pathlib import Path
import sys
import time


def _ensure_turboscene_on_path() -> None:
    ext_dir = Path(__file__).resolve().parent
    for candidate in (str(ext_dir), str(ext_dir.parent)):
        if candidate not in sys.path:
            sys.path.insert(0, candidate)


def _register_impl():
    import bpy
    from bpy.props import BoolProperty, EnumProperty, IntProperty, StringProperty
    from bpy.types import Operator, Panel, PropertyGroup

    class TURBOSCENE_Props(PropertyGroup):
        profile: EnumProperty(
            name="Profile",
            description="Target compilation profile",
            items=[
                ("FILM", "Film", "Balanced photoreal Cycles flythrough preset"),
                ("PREVIEW", "Preview", "Rapid 3-6s AI look-dev preview preset"),
                ("GAMEDEV", "GameDev", "Godot/glTF instancing, LOD0-2, and UV_Bake preset"),
                ("EEVEE-RT", "EEVEE-RT", "Near-instant EEVEE Next ray-traced GI preset"),
            ],
            default="FILM",
        )
        geo_nodes_collapse: BoolProperty(
            name="Geometry Nodes Collapse",
            description="Collapse large identical static clusters (>=32) into Geometry Nodes point clouds",
            default=False,
        )
        clean_mesh: BoolProperty(
            name="Clean Static Meshes",
            description="Run bmesh merge-by-distance and strip loose/degenerate geometry",
            default=False,
        )
        force_glass: BoolProperty(
            name="Force Thin Glass",
            description="Optimize all transmissive materials even on thick meshes",
            default=False,
        )
        last_score: IntProperty(name="Bottleneck Score", default=-1)
        last_unique_summary: StringProperty(name="Mesh Summary", default="Not audited")
        last_action_summary: StringProperty(name="Last Action", default="")

    class TURBOSCENE_OT_audit(Operator):
        bl_idname = "turboscene.audit_scene"
        bl_label = "Audit Scene"
        bl_description = "Run a read-only bottleneck inspection of the current scene"
        bl_options = {"REGISTER"}

        def execute(self, context):
            _ensure_turboscene_on_path()
            from turboscene.passes.audit import audit_scene

            props = context.scene.turboscene_props
            metrics, score, findings = audit_scene()
            props.last_score = score
            props.last_unique_summary = (
                f"{metrics.unique_meshes}/{metrics.mesh_objects} unique | "
                f"{metrics.unoptimized_glass_materials} glass"
            )
            props.last_action_summary = findings[0] if findings else "Scene looks clean"
            self.report({"INFO"}, f"TurboScene Audit: score={score}/100 ({props.last_unique_summary})")
            return {"FINISHED"}

    class TURBOSCENE_OT_compile_copy(Operator):
        bl_idname = "turboscene.compile_copy"
        bl_label = "Compile & Save Copy"
        bl_description = "Optimize scene and save a non-destructive *_turbo.blend copy"
        bl_options = {"REGISTER", "UNDO"}

        def execute(self, context):
            _ensure_turboscene_on_path()
            from turboscene.config import get_profile_config
            from turboscene.runner import compile_active_scene

            props = context.scene.turboscene_props
            profile_key = props.profile.lower()
            cfg = get_profile_config(profile_key)
            cfg.deduplicate.geo_nodes_collapse = bool(props.geo_nodes_collapse)
            cfg.lod.clean_mesh = bool(props.clean_mesh)
            cfg.shader.force_glass = bool(props.force_glass)

            src_path = bpy.data.filepath
            out_path = ""
            if src_path:
                src_p = Path(src_path)
                out_path = str(src_p.with_name(f"{src_p.stem}_turbo.blend"))

            t0 = time.perf_counter()
            report = compile_active_scene(cfg, input_path=src_path or "<unsaved>", output_path=out_path or None)
            elapsed = time.perf_counter() - t0
            props.last_score = report.after_score if report.after_score is not None else report.before_score
            if report.after is not None:
                props.last_unique_summary = (
                    f"{report.after.unique_meshes}/{report.after.mesh_objects} unique | "
                    f"{report.after.unoptimized_glass_materials} glass"
                )
            props.last_action_summary = f"Compiled ({profile_key}) in {elapsed:.2f}s"
            msg = f"TurboScene: {props.last_action_summary}"
            if out_path:
                msg += f" -> {Path(out_path).name}"
            self.report({"INFO"}, msg)
            return {"FINISHED"}

    class TURBOSCENE_PT_panel(Panel):
        bl_label = "TurboScene"
        bl_idname = "TURBOSCENE_PT_panel"
        bl_space_type = "VIEW_3D"
        bl_region_type = "UI"
        bl_category = "TurboScene"

        def draw(self, context):
            layout = self.layout
            props = context.scene.turboscene_props

            layout.prop(props, "profile")
            col = layout.column(align=True)
            col.prop(props, "geo_nodes_collapse")
            col.prop(props, "clean_mesh")
            col.prop(props, "force_glass")

            layout.separator()
            row = layout.row(align=True)
            row.operator("turboscene.audit_scene", icon="VIEWZOOM")
            row.operator("turboscene.compile_copy", icon="PLAY")

            if props.last_score >= 0:
                box = layout.box()
                box.label(text=f"Bottleneck Score: {props.last_score}/100")
                box.label(text=props.last_unique_summary)
                if props.last_action_summary:
                    box.label(text=props.last_action_summary)

    classes = (
        TURBOSCENE_Props,
        TURBOSCENE_OT_audit,
        TURBOSCENE_OT_compile_copy,
        TURBOSCENE_PT_panel,
    )
    return classes


_REGISTERED_CLASSES = ()


def register() -> None:
    global _REGISTERED_CLASSES
    import bpy

    _REGISTERED_CLASSES = _register_impl()
    for cls in _REGISTERED_CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.turboscene_props = bpy.props.PointerProperty(type=_REGISTERED_CLASSES[0])


def unregister() -> None:
    global _REGISTERED_CLASSES
    import bpy

    if hasattr(bpy.types.Scene, "turboscene_props"):
        del bpy.types.Scene.turboscene_props
    for cls in reversed(_REGISTERED_CLASSES):
        bpy.utils.unregister_class(cls)
    _REGISTERED_CLASSES = ()
