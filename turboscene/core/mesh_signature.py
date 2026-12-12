"""Canonical mesh hashing and safe instancing plan (zero bpy dependency)."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
import hashlib
import struct
from typing import Any, Dict, List, Optional, Sequence, Tuple


Vec3 = Tuple[float, float, float]
Mat4 = Tuple[
    Tuple[float, float, float, float],
    Tuple[float, float, float, float],
    Tuple[float, float, float, float],
    Tuple[float, float, float, float],
]

IDENTITY_MAT4: Mat4 = (
    (1.0, 0.0, 0.0, 0.0),
    (0.0, 1.0, 0.0, 0.0),
    (0.0, 0.0, 1.0, 0.0),
    (0.0, 0.0, 0.0, 1.0),
)


@dataclass(frozen=True)
class MeshRecord:
    """Normalized mesh snapshot extracted from a scene object."""

    object_name: str
    mesh_name: str
    verts: Tuple[Vec3, ...]
    faces: Tuple[Tuple[int, ...], ...]
    edge_count: int
    material_slots: Tuple[str, ...] = ()
    face_material_indices: Tuple[int, ...] = ()
    uv_layer_count: int = 0
    sharp_edge_count: int = 0
    protected_reason: Optional[str] = None
    world_matrix_4x4: Mat4 = IDENTITY_MAT4


@dataclass(frozen=True)
class DeduplicationAction:
    """Instruction to replace an object's mesh datablock with a canonical mesh."""

    object_name: str
    old_mesh_name: str
    canonical_mesh_name: str
    canonical_object_name: str
    local_centroid_delta: Vec3


@dataclass
class DeduplicationPlan:
    """Full deduplication and optional Geometry Nodes instancing plan."""

    actions: List[DeduplicationAction] = field(default_factory=list)
    skipped_protected: Dict[str, str] = field(default_factory=dict)
    gn_collapse_clusters: Dict[str, List[str]] = field(default_factory=dict)
    unique_before: int = 0
    unique_after: int = 0
    duplicate_objects_collapsed: int = 0


def compute_topology_bucket(
    vert_count: int,
    edge_count: int,
    poly_count: int,
    face_arity_hist: Sequence[Tuple[int, int]],
    material_slot_count: int,
    uv_layer_count: int,
) -> Tuple[int, int, int, Tuple[Tuple[int, int], ...], int, int]:
    """Fast O(N) topology bucket key filtering mismatched meshes before hashing."""
    sorted_hist = tuple(sorted((int(arity), int(cnt)) for arity, cnt in face_arity_hist))
    return (
        int(vert_count),
        int(edge_count),
        int(poly_count),
        sorted_hist,
        int(material_slot_count),
        int(uv_layer_count),
    )


def _face_arity_histogram(faces: Sequence[Sequence[int]]) -> Tuple[Tuple[int, int], ...]:
    counts: Dict[int, int] = defaultdict(int)
    for face in faces:
        counts[len(face)] += 1
    return tuple(sorted(counts.items()))


def compute_canonical_mesh_hash(
    verts: Sequence[Sequence[float]],
    faces: Sequence[Sequence[int]],
    material_indices: Optional[Sequence[int]] = None,
    sharp_edge_count: int = 0,
    uv_digest: str = "",
    quantize_m: float = 1e-4,
) -> Tuple[str, Vec3]:
    """Computes centroid-normalized quantized SHA-256 digest and local bbox centroid."""
    if quantize_m <= 0.0:
        raise ValueError("quantize_m must be positive")
    if not verts:
        empty_hash = hashlib.sha256(b"EMPTY_MESH").hexdigest()
        return empty_hash, (0.0, 0.0, 0.0)

    xs = [float(v[0]) for v in verts]
    ys = [float(v[1]) for v in verts]
    zs = [float(v[2]) for v in verts]

    cx = 0.5 * (min(xs) + max(xs))
    cy = 0.5 * (min(ys) + max(ys))
    cz = 0.5 * (min(zs) + max(zs))
    centroid: Vec3 = (cx, cy, cz)

    inv_q = 1.0 / quantize_m
    h = hashlib.sha256()
    h.update(struct.pack("<II", len(verts), len(faces)))

    for v in verts:
        qx = int(round((float(v[0]) - cx) * inv_q))
        qy = int(round((float(v[1]) - cy) * inv_q))
        qz = int(round((float(v[2]) - cz) * inv_q))
        h.update(struct.pack("<qqq", qx, qy, qz))

    for face in faces:
        h.update(struct.pack("<I", len(face)))
        for idx in face:
            h.update(struct.pack("<I", int(idx)))

    if material_indices:
        h.update(struct.pack("<I", len(material_indices)))
        for mat_idx in material_indices:
            h.update(struct.pack("<i", int(mat_idx)))

    h.update(struct.pack("<I", int(sharp_edge_count)))
    if uv_digest:
        h.update(uv_digest.encode("utf-8"))

    return h.hexdigest(), centroid


def apply_local_translation_to_mat4(mat: Mat4, delta: Vec3) -> Mat4:
    """Computes M_new = M_old @ Translation(delta) for world-space invariance."""
    dx, dy, dz = delta
    rows: List[Tuple[float, float, float, float]] = []
    for r in range(4):
        m0, m1, m2, m3 = mat[r]
        new_t = m0 * dx + m1 * dy + m2 * dz + m3
        rows.append((m0, m1, m2, new_t))
    return (rows[0], rows[1], rows[2], rows[3])


def transform_point(mat: Mat4, pt: Sequence[float]) -> Vec3:
    """Applies a 4x4 row-major transform to a 3D point."""
    x, y, z = float(pt[0]), float(pt[1]), float(pt[2])
    return (
        mat[0][0] * x + mat[0][1] * y + mat[0][2] * z + mat[0][3],
        mat[1][0] * x + mat[1][1] * y + mat[1][2] * z + mat[1][3],
        mat[2][0] * x + mat[2][1] * y + mat[2][2] * z + mat[2][3],
    )


def plan_deduplication(
    records: Sequence[MeshRecord],
    quantize_m: float = 1e-4,
    gn_collapse_min_cluster: int = 32,
) -> DeduplicationPlan:
    """Plans safe datablock deduplication and optional GN instancing clusters."""
    plan = DeduplicationPlan()
    unique_mesh_names_before = {r.mesh_name for r in records}
    plan.unique_before = len(unique_mesh_names_before)

    groups: Dict[Tuple[Any, ...], List[Tuple[MeshRecord, Vec3]]] = defaultdict(list)
    surviving_mesh_names = set()

    for rec in records:
        if rec.protected_reason:
            plan.skipped_protected[rec.object_name] = rec.protected_reason
            surviving_mesh_names.add(rec.mesh_name)
            continue

        arity_hist = _face_arity_histogram(rec.faces)
        bucket = compute_topology_bucket(
            vert_count=len(rec.verts),
            edge_count=rec.edge_count,
            poly_count=len(rec.faces),
            face_arity_hist=arity_hist,
            material_slot_count=len(rec.material_slots),
            uv_layer_count=rec.uv_layer_count,
        )
        mesh_hash, centroid = compute_canonical_mesh_hash(
            verts=rec.verts,
            faces=rec.faces,
            material_indices=rec.face_material_indices,
            sharp_edge_count=rec.sharp_edge_count,
            quantize_m=quantize_m,
        )
        key = (bucket, mesh_hash, rec.material_slots)
        groups[key].append((rec, centroid))

    for _key, members in groups.items():
        # Deterministic canonical selection: first sorted by mesh_name then object_name
        members_sorted = sorted(members, key=lambda item: (item[0].mesh_name, item[0].object_name))
        canon_rec, canon_centroid = members_sorted[0]
        surviving_mesh_names.add(canon_rec.mesh_name)

        cluster_objects = [canon_rec.object_name]
        for dup_rec, dup_centroid in members_sorted[1:]:
            cluster_objects.append(dup_rec.object_name)
            if dup_rec.mesh_name == canon_rec.mesh_name:
                # Already sharing the exact same mesh datablock
                continue
            delta: Vec3 = (
                dup_centroid[0] - canon_centroid[0],
                dup_centroid[1] - canon_centroid[1],
                dup_centroid[2] - canon_centroid[2],
            )
            plan.actions.append(
                DeduplicationAction(
                    object_name=dup_rec.object_name,
                    old_mesh_name=dup_rec.mesh_name,
                    canonical_mesh_name=canon_rec.mesh_name,
                    canonical_object_name=canon_rec.object_name,
                    local_centroid_delta=delta,
                )
            )
            plan.duplicate_objects_collapsed += 1

        if (
            len(cluster_objects) >= gn_collapse_min_cluster
            and len(canon_rec.material_slots) <= 1
        ):
            plan.gn_collapse_clusters[canon_rec.mesh_name] = cluster_objects

    plan.unique_after = len(surviving_mesh_names)
    return plan
