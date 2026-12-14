"""Shader and volumetric classification rules (zero bpy dependency)."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import List, Sequence, Tuple

from ..config import ShaderConfig
from .mesh_signature import Vec3


_GLASS_HINT_RE = re.compile(r"(?:glass|window|pane|skylight|glazing|vitrine)", re.IGNORECASE)
_WATER_HINT_RE = re.compile(r"(?:water|pool|basin|pond|fountain|lagoon|bath)", re.IGNORECASE)
_FOLIAGE_HINT_RE = re.compile(
    r"(?:leaf|leaves|frond|palm|fern|foliage|plant|tree|ivy|shrub|grass|bush|vine|canopy)",
    re.IGNORECASE,
)
_SKIN_EXCLUDE_RE = re.compile(r"(?:skin|face|body|human|character|portrait|flesh)", re.IGNORECASE)


@dataclass(frozen=True)
class MaterialDescriptor:
    """Normalized shader and mesh-context summary for one Blender material."""

    name: str
    node_types: Tuple[str, ...] = ()
    transmission_weight: float = 0.0
    has_glass_bsdf: bool = False
    has_bt_group: bool = False
    has_light_path_bypass: bool = False
    has_volume: bool = False
    subsurface_weight: float = 0.0
    has_translucent_bsdf: bool = False
    has_alpha_cutout: bool = False
    volume_is_homogeneous: bool = False
    has_heavy_ao: bool = False
    max_ao_samples: int = 0
    assigned_bbox_dims: Tuple[Vec3, ...] = ()
    normal_z_dominance: float = 0.0
    has_uv_bake: bool = False
    is_export_glb: bool = False


@dataclass(frozen=True)
class ShaderAction:
    """Planned shader or UV action for a material."""

    material_name: str
    action_type: str  # arch_glass | water | foliage | volume | uv_bake_check | skip
    reason: str


def _is_thin_architecture(dims: Vec3) -> bool:
    sorted_dims = sorted(max(0.0, float(d)) for d in dims)
    min_dim, _, max_dim = sorted_dims[0], sorted_dims[1], sorted_dims[2]
    if max_dim <= 1e-6:
        return False
    if min_dim <= 0.08:
        return True
    if (max_dim / max(min_dim, 1e-4)) >= 12.0:
        return True
    return False


def classify_glass(
    desc: MaterialDescriptor,
    force_glass: bool = False,
) -> Tuple[bool, str]:
    """Returns (should_optimize, reason) for architectural thin glass."""
    if desc.has_bt_group or desc.has_light_path_bypass:
        return False, "already_optimized"

    is_transmissive = desc.has_glass_bsdf or desc.transmission_weight >= 0.5
    if not is_transmissive:
        return False, "not_transmissive"

    if force_glass:
        return True, "forced_glass_override"

    has_thin_mesh = any(_is_thin_architecture(dims) for dims in desc.assigned_bbox_dims)
    has_name_hint = bool(_GLASS_HINT_RE.search(desc.name))

    if has_thin_mesh:
        return True, "thin_architectural_geometry"
    if has_name_hint and not desc.assigned_bbox_dims:
        return True, "glass_name_hint_without_bounds"
    if has_name_hint and any(min(d) <= 0.15 for d in desc.assigned_bbox_dims):
        return True, "glass_name_hint_thin"
    return False, "thick_solid_transmissive_excluded"


def classify_water(desc: MaterialDescriptor) -> Tuple[bool, str]:
    """Detects flat horizontal transmissive water surfaces."""
    if desc.has_bt_group or desc.has_light_path_bypass:
        return False, "already_optimized"
    is_transmissive = desc.has_glass_bsdf or desc.transmission_weight >= 0.5
    if not is_transmissive:
        return False, "not_transmissive"
    if desc.normal_z_dominance >= 0.85:
        return True, "horizontal_water_surface"
    if _WATER_HINT_RE.search(desc.name) and desc.normal_z_dominance >= 0.5:
        return True, "water_name_hint"
    return False, "not_water"


def classify_foliage(desc: MaterialDescriptor) -> Tuple[bool, str]:
    """Detects overlapping foliage/botanical translucency and alpha cutouts safely."""
    if desc.has_bt_group or desc.has_light_path_bypass:
        return False, "already_optimized"
    if _SKIN_EXCLUDE_RE.search(desc.name):
        return False, "character_skin_excluded"
    if desc.has_translucent_bsdf or "BSDF_TRANSLUCENT" in desc.node_types:
        return True, "translucent_foliage"
    if _FOLIAGE_HINT_RE.search(desc.name):
        if desc.subsurface_weight >= 0.05:
            return True, "botanical_subsurface_foliage"
        if desc.has_alpha_cutout:
            return True, "botanical_alpha_cutout"
    return False, "not_foliage"


def classify_volume(desc: MaterialDescriptor) -> bool:
    """Returns True if the material uses volumetric shading nodes."""
    return desc.has_volume or any(
        nt in ("PRINCIPLED_VOLUME", "VOLUME_SCATTER", "VOLUME_ABSORPTION")
        for nt in desc.node_types
    )


def classify_volume_detail(desc: MaterialDescriptor) -> Tuple[bool, str]:
    """Classifies volumetric materials as homogeneous vs. heterogeneous."""
    if not classify_volume(desc):
        return False, "not_volume"
    if desc.volume_is_homogeneous:
        return True, "homogeneous_volume"
    return True, "heterogeneous_volume"


def classify_heavy_ao(desc: MaterialDescriptor, max_samples: int = 2) -> Tuple[bool, str]:
    """Detects ShaderNodeAmbientOcclusion ray-multipliers needing camera-ray gating."""
    if desc.has_heavy_ao or ("AMBIENT_OCCLUSION" in desc.node_types and desc.max_ao_samples > max_samples):
        return True, f"ao_samples_{max(desc.max_ao_samples, 1)}_ungated"
    return False, "ao_clean"


def plan_shader_surgery(
    descriptors: Sequence[MaterialDescriptor],
    profile_name: str,
    cfg: ShaderConfig,
) -> List[ShaderAction]:
    """Plans non-destructive shader optimization actions for a target profile."""
    actions: List[ShaderAction] = []
    is_gamedev = profile_name.strip().lower() == "gamedev"

    for desc in descriptors:
        if is_gamedev:
            if cfg.skip_cycles_hacks_on_export_glb and desc.is_export_glb:
                if cfg.validate_uv_bake and not desc.has_uv_bake:
                    actions.append(
                        ShaderAction(
                            material_name=desc.name,
                            action_type="uv_bake_check",
                            reason="missing_uv_bake_on_gamedev_material",
                        )
                    )
                else:
                    actions.append(
                        ShaderAction(
                            material_name=desc.name,
                            action_type="skip",
                            reason="gamedev_preserves_clean_gltf_pbr",
                        )
                    )
                continue

        did_surface_or_vol = False
        if cfg.optimize_water:
            is_water, w_reason = classify_water(desc)
            if is_water:
                actions.append(
                    ShaderAction(
                        material_name=desc.name,
                        action_type="water",
                        reason=w_reason,
                    )
                )
                did_surface_or_vol = True

        if not did_surface_or_vol and cfg.optimize_arch_glass:
            is_glass, g_reason = classify_glass(desc, force_glass=cfg.force_glass)
            if is_glass:
                actions.append(
                    ShaderAction(
                        material_name=desc.name,
                        action_type="arch_glass",
                        reason=g_reason,
                    )
                )
                did_surface_or_vol = True

        if not did_surface_or_vol and cfg.optimize_foliage:
            is_foliage, f_reason = classify_foliage(desc)
            if is_foliage:
                actions.append(
                    ShaderAction(
                        material_name=desc.name,
                        action_type="foliage",
                        reason=f_reason,
                    )
                )
                did_surface_or_vol = True

        if not did_surface_or_vol and cfg.tune_volumetrics:
            is_vol, v_reason = classify_volume_detail(desc)
            if is_vol:
                actions.append(
                    ShaderAction(
                        material_name=desc.name,
                        action_type="volume",
                        reason=v_reason,
                    )
                )
                did_surface_or_vol = True

        did_ao = False
        if cfg.optimize_ambient_occlusion:
            is_ao, ao_reason = classify_heavy_ao(desc, max_samples=cfg.ao_max_samples)
            if is_ao:
                actions.append(
                    ShaderAction(
                        material_name=desc.name,
                        action_type="ao_cull",
                        reason=ao_reason,
                    )
                )
                did_ao = True

        if did_surface_or_vol or did_ao:
            continue

        if cfg.validate_uv_bake and not desc.has_uv_bake:
            actions.append(
                ShaderAction(
                    material_name=desc.name,
                    action_type="uv_bake_check",
                    reason="missing_uv_bake",
                )
            )
        else:
            actions.append(
                ShaderAction(
                    material_name=desc.name,
                    action_type="skip",
                    reason="no_surgery_needed",
                )
            )

    return actions
