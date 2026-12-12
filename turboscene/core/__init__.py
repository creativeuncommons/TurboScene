"""Pure-Python core algorithms for TurboScene (no bpy dependency)."""

from .audit_scoring import SceneMetrics, compute_bottleneck_score
from .camera_lod import CameraSample, LodDecision, ObjectBounds, plan_camera_spline_lod, project_aabb_screen_px
from .mesh_signature import (
    DeduplicationAction,
    DeduplicationPlan,
    MeshRecord,
    compute_canonical_mesh_hash,
    compute_topology_bucket,
    plan_deduplication,
)
from .shader_graph import (
    MaterialDescriptor,
    ShaderAction,
    classify_foliage,
    classify_glass,
    classify_volume,
    classify_volume_detail,
    classify_water,
    plan_shader_surgery,
)

__all__ = [
    "CameraSample",
    "DeduplicationAction",
    "DeduplicationPlan",
    "LodDecision",
    "MaterialDescriptor",
    "MeshRecord",
    "ObjectBounds",
    "SceneMetrics",
    "ShaderAction",
    "classify_foliage",
    "classify_glass",
    "classify_volume",
    "classify_volume_detail",
    "classify_water",
    "compute_bottleneck_score",
    "compute_canonical_mesh_hash",
    "compute_topology_bucket",
    "plan_camera_spline_lod",
    "plan_deduplication",
    "plan_shader_surgery",
    "project_aabb_screen_px",
]
