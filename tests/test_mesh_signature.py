"""Unit tests for canonical mesh hashing, origin compensation, and deduplication."""

import math
import unittest

from turboscene.core.mesh_signature import (
    IDENTITY_MAT4,
    MeshRecord,
    apply_local_translation_to_mat4,
    compute_canonical_mesh_hash,
    compute_topology_bucket,
    plan_deduplication,
    transform_point,
)


def _make_cube_verts(offset=(0.0, 0.0, 0.0), scale=(1.0, 1.0, 1.0)):
    ox, oy, oz = offset
    sx, sy, sz = scale
    base = [
        (-0.5, -0.5, -0.5),
        (0.5, -0.5, -0.5),
        (0.5, 0.5, -0.5),
        (-0.5, 0.5, -0.5),
        (-0.5, -0.5, 0.5),
        (0.5, -0.5, 0.5),
        (0.5, 0.5, 0.5),
        (-0.5, 0.5, 0.5),
    ]
    return tuple((x * sx + ox, y * sy + oy, z * sz + oz) for x, y, z in base)


CUBE_FACES = (
    (0, 1, 2, 3),
    (4, 5, 6, 7),
    (0, 1, 5, 4),
    (1, 2, 6, 5),
    (2, 3, 7, 6),
    (3, 0, 4, 7),
)


class TestMeshSignature(unittest.TestCase):
    def test_shifted_origin_hashes_identically_and_preserves_world_positions(self):
        verts_canon = _make_cube_verts(offset=(0.0, 0.0, 0.0))
        verts_shifted = _make_cube_verts(offset=(2.5, -1.25, 4.0))

        h1, c1 = compute_canonical_mesh_hash(verts_canon, CUBE_FACES)
        h2, c2 = compute_canonical_mesh_hash(verts_shifted, CUBE_FACES)
        self.assertEqual(h1, h2)
        self.assertEqual(c1, (0.0, 0.0, 0.0))
        self.assertEqual(c2, (2.5, -1.25, 4.0))

        # Arbitrary rotated & non-uniformly scaled world matrix for dup object
        ang = math.radians(37.0)
        ca, sa = math.cos(ang), math.sin(ang)
        m_dup = (
            (2.0 * ca, -0.5 * sa, 0.0, 10.0),
            (2.0 * sa, 0.5 * ca, 0.0, -3.0),
            (0.0, 0.0, 3.0, 1.5),
            (0.0, 0.0, 0.0, 1.0),
        )

        recs = [
            MeshRecord("Col_A", "Mesh_A", verts_canon, CUBE_FACES, 12, ("Iron",), world_matrix_4x4=IDENTITY_MAT4),
            MeshRecord("Col_B", "Mesh_B", verts_shifted, CUBE_FACES, 12, ("Iron",), world_matrix_4x4=m_dup),
        ]
        plan = plan_deduplication(recs)
        self.assertEqual(plan.unique_before, 2)
        self.assertEqual(plan.unique_after, 1)
        self.assertEqual(plan.duplicate_objects_collapsed, 1)
        self.assertEqual(len(plan.actions), 1)

        act = plan.actions[0]
        self.assertEqual(act.canonical_mesh_name, "Mesh_A")
        m_new = apply_local_translation_to_mat4(m_dup, act.local_centroid_delta)

        for vc, vs in zip(verts_canon, verts_shifted):
            w_orig = transform_point(m_dup, vs)
            w_comp = transform_point(m_new, vc)
            dist = math.dist(w_orig, w_comp)
            self.assertLess(dist, 1e-4)

    def test_distinct_meshes_and_materials_do_not_collide(self):
        v1 = _make_cube_verts(scale=(1.0, 1.0, 1.0))
        v2 = _make_cube_verts(scale=(1.0, 2.0, 1.0))
        recs = [
            MeshRecord("Obj1", "M1", v1, CUBE_FACES, 12, ("Iron",)),
            MeshRecord("Obj2", "M2", v2, CUBE_FACES, 12, ("Iron",)),
            MeshRecord("Obj3", "M3", v1, CUBE_FACES, 12, ("Glass",)),
        ]
        plan = plan_deduplication(recs)
        self.assertEqual(plan.duplicate_objects_collapsed, 0)
        self.assertEqual(plan.unique_after, 3)

    def test_protected_objects_are_skipped(self):
        v = _make_cube_verts()
        recs = [
            MeshRecord("Hero", "M_Hero", v, CUBE_FACES, 12, ("Iron",), protected_reason="modifier:ARMATURE"),
            MeshRecord("Clone", "M_Clone", v, CUBE_FACES, 12, ("Iron",), protected_reason="shape_keys"),
            MeshRecord("Pinned", "M_Pin", v, CUBE_FACES, 12, ("Iron",), protected_reason="bt_preserve"),
        ]
        plan = plan_deduplication(recs)
        self.assertEqual(plan.duplicate_objects_collapsed, 0)
        self.assertEqual(len(plan.skipped_protected), 3)

    def test_gn_collapse_cluster_threshold(self):
        v = _make_cube_verts()
        recs = [
            MeshRecord(f"Pane_{i}", f"PaneMesh_{i}", v, CUBE_FACES, 12, ("Glass",))
            for i in range(35)
        ]
        plan = plan_deduplication(recs, gn_collapse_min_cluster=32)
        self.assertEqual(plan.duplicate_objects_collapsed, 34)
        self.assertEqual(len(plan.gn_collapse_clusters), 1)
        cluster = next(iter(plan.gn_collapse_clusters.values()))
        self.assertEqual(len(cluster), 35)

    def test_topology_bucket_sorts_face_arity(self):
        b1 = compute_topology_bucket(8, 12, 6, ((4, 4), (3, 2)), 1, 1)
        b2 = compute_topology_bucket(8, 12, 6, ((3, 2), (4, 4)), 1, 1)
        self.assertEqual(b1, b2)


if __name__ == "__main__":
    unittest.main()
