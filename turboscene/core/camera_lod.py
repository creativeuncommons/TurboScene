"""Camera-spline angular-size LOD and shadow/reflection-safe culling planner."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple

from ..config import LodConfig
from .mesh_signature import Mat4, Vec3


@dataclass(frozen=True)
class CameraSample:
    """Single camera frame view/projection snapshot."""

    frame: int
    view_matrix_4x4: Mat4
    proj_matrix_4x4: Mat4
    res_x: int
    res_y: int


@dataclass(frozen=True)
class ObjectBounds:
    """World-space bounding box and modifier summary for LOD planning."""

    name: str
    aabb_min: Vec3
    aabb_max: Vec3
    poly_count: int
    subsurf_levels: int = 0
    protected: bool = False


@dataclass(frozen=True)
class LodDecision:
    """Planned non-destructive LOD and visibility decision for one object."""

    object_name: str
    in_frustum_ever: bool
    max_screen_px: float
    visible_camera: bool
    decimate_ratio: float
    subsurf_cap: int
    reason: str


def _mul_mat4(a: Mat4, b: Mat4) -> Mat4:
    out: List[Tuple[float, float, float, float]] = []
    for r in range(4):
        row = []
        for c in range(4):
            row.append(
                a[r][0] * b[0][c]
                + a[r][1] * b[1][c]
                + a[r][2] * b[2][c]
                + a[r][3] * b[3][c]
            )
        out.append((row[0], row[1], row[2], row[3]))
    return (out[0], out[1], out[2], out[3])


def _aabb_corners(aabb_min: Vec3, aabb_max: Vec3) -> List[Vec3]:
    x0, y0, z0 = aabb_min
    x1, y1, z1 = aabb_max
    return [
        (x0, y0, z0),
        (x0, y0, z1),
        (x0, y1, z0),
        (x0, y1, z1),
        (x1, y0, z0),
        (x1, y0, z1),
        (x1, y1, z0),
        (x1, y1, z1),
    ]


def project_aabb_screen_px(
    aabb_min: Vec3,
    aabb_max: Vec3,
    camera: CameraSample,
) -> Tuple[bool, float]:
    """Projects 8 world AABB corners via P @ V and returns (in_frustum, max_span_px)."""
    vp = _mul_mat4(camera.proj_matrix_4x4, camera.view_matrix_4x4)
    corners = _aabb_corners(aabb_min, aabb_max)

    ndc_xs: List[float] = []
    ndc_ys: List[float] = []
    front_count = 0
    behind_count = 0

    for x, y, z in corners:
        cx = vp[0][0] * x + vp[0][1] * y + vp[0][2] * z + vp[0][3]
        cy = vp[1][0] * x + vp[1][1] * y + vp[1][2] * z + vp[1][3]
        cw = vp[3][0] * x + vp[3][1] * y + vp[3][2] * z + vp[3][3]
        if cw > 1e-6:
            front_count += 1
            ndc_xs.append(cx / cw)
            ndc_ys.append(cy / cw)
        else:
            behind_count += 1

    if front_count == 0 or not ndc_xs:
        return False, 0.0

    # Conservatively keep AABBs that straddle the camera near-plane in frustum
    if behind_count > 0:
        return True, float(max(camera.res_x, camera.res_y))

    min_x, max_x = min(ndc_xs), max(ndc_xs)
    min_y, max_y = min(ndc_ys), max(ndc_ys)

    in_frustum = not (max_x < -1.0 or min_x > 1.0 or max_y < -1.0 or min_y > 1.0)
    if not in_frustum:
        return False, 0.0

    # Clamp NDC box to screen bounds when computing visible pixel span
    vis_w_ndc = max(0.0, min(max_x, 1.0) - max(min_x, -1.0))
    vis_h_ndc = max(0.0, min(max_y, 1.0) - max(min_y, -1.0))
    px_w = vis_w_ndc * 0.5 * float(camera.res_x)
    px_h = vis_h_ndc * 0.5 * float(camera.res_y)
    return True, max(px_w, px_h)


def plan_camera_spline_lod(
    bounds_list: Sequence[ObjectBounds],
    camera_samples: Sequence[CameraSample],
    cfg: LodConfig,
) -> List[LodDecision]:
    """Plans shadow/reflection-safe visibility and decimation across camera frames."""
    decisions: List[LodDecision] = []
    if not camera_samples:
        for obj in bounds_list:
            decisions.append(
                LodDecision(
                    object_name=obj.name,
                    in_frustum_ever=True,
                    max_screen_px=float("inf"),
                    visible_camera=True,
                    decimate_ratio=1.0,
                    subsurf_cap=obj.subsurf_levels,
                    reason="no_camera_samples",
                )
            )
        return decisions

    for obj in bounds_list:
        if obj.protected:
            decisions.append(
                LodDecision(
                    object_name=obj.name,
                    in_frustum_ever=True,
                    max_screen_px=float("inf"),
                    visible_camera=True,
                    decimate_ratio=1.0,
                    subsurf_cap=obj.subsurf_levels,
                    reason="protected",
                )
            )
            continue

        in_frustum_ever = False
        max_px = 0.0
        for cam in camera_samples:
            in_frustum, span_px = project_aabb_screen_px(obj.aabb_min, obj.aabb_max, cam)
            if in_frustum:
                in_frustum_ever = True
                if span_px > max_px:
                    max_px = span_px

        if not in_frustum_ever:
            decisions.append(
                LodDecision(
                    object_name=obj.name,
                    in_frustum_ever=False,
                    max_screen_px=0.0,
                    visible_camera=False,
                    decimate_ratio=float(cfg.off_frustum_decimate_ratio),
                    subsurf_cap=0,
                    reason="off_frustum_shadow_proxy",
                )
            )
        elif max_px < cfg.distant_px_threshold:
            ratio = max(0.15, min(0.75, max_px / 32.0))
            decisions.append(
                LodDecision(
                    object_name=obj.name,
                    in_frustum_ever=True,
                    max_screen_px=max_px,
                    visible_camera=True,
                    decimate_ratio=ratio,
                    subsurf_cap=0,
                    reason="distant_lod_decimate",
                )
            )
        else:
            decisions.append(
                LodDecision(
                    object_name=obj.name,
                    in_frustum_ever=True,
                    max_screen_px=max_px,
                    visible_camera=True,
                    decimate_ratio=1.0,
                    subsurf_cap=obj.subsurf_levels,
                    reason="hero_in_frustum",
                )
            )

    return decisions
