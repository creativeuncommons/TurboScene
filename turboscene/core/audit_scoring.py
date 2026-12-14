"""Deterministic bottleneck scoring from scene audit metrics."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Tuple


@dataclass
class SceneMetrics:
    """Read-only scene complexity and Cycles configuration telemetry."""

    mesh_objects: int = 0
    unique_meshes: int = 0
    estimated_duplicate_objects: int = 0
    evaluated_polygons: int = 0
    subsurf_render_modifiers: int = 0
    unapplied_boolean_modifiers: int = 0
    unoptimized_glass_materials: int = 0
    unoptimized_water_materials: int = 0
    unoptimized_foliage_materials: int = 0
    heavy_ao_materials: int = 0
    volume_materials: int = 0
    homogeneous_volume_materials: int = 0
    use_persistent_data: bool = False
    use_adaptive_sampling: bool = False
    use_light_tree: bool = False
    max_bounces: int = 12
    transmission_bounces: int = 12
    volume_bounces: int = 0
    samples: int = 4096
    cycles_device: str = "CPU"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def compute_bottleneck_score(metrics: SceneMetrics) -> Tuple[int, List[str]]:
    """Returns a 0-100 severity score (higher = worse) and diagnostic findings."""
    score = 0
    findings: List[str] = []

    if metrics.mesh_objects > 0:
        dup_ratio = metrics.estimated_duplicate_objects / float(metrics.mesh_objects)
        if dup_ratio > 0.05:
            pts = min(30, int(round(dup_ratio * 35.0)))
            score += pts
            findings.append(
                f"Uninstanced geometry: {metrics.estimated_duplicate_objects}/{metrics.mesh_objects} duplicate mesh objects (+{pts})"
            )

    if metrics.unoptimized_glass_materials > 0:
        pts = min(25, 10 + metrics.unoptimized_glass_materials * 5)
        score += pts
        findings.append(
            f"Refractive glass caustic bottleneck: {metrics.unoptimized_glass_materials} material(s) lack Light Path bypass (+{pts})"
        )

    if metrics.unoptimized_water_materials > 0:
        pts = min(10, metrics.unoptimized_water_materials * 5)
        score += pts
        findings.append(
            f"Unoptimized water shader(s): {metrics.unoptimized_water_materials} (+{pts})"
        )

    if metrics.unoptimized_foliage_materials > 0:
        pts = min(10, metrics.unoptimized_foliage_materials * 5)
        score += pts
        findings.append(
            f"Unoptimized foliage SSS/translucency shader(s): {metrics.unoptimized_foliage_materials} (+{pts})"
        )

    if metrics.heavy_ao_materials > 0:
        pts = min(15, metrics.heavy_ao_materials * 5)
        score += pts
        findings.append(
            f"Shader Ambient Occlusion ray-multiplier: {metrics.heavy_ao_materials} material(s) fire multi-sample AO on indirect bounces (+{pts})"
        )

    if not metrics.use_persistent_data:
        score += 10
        findings.append("Persistent BVH disabled (use_persistent_data=False) (+10)")

    if not metrics.use_adaptive_sampling:
        score += 10
        findings.append("Adaptive sampling disabled (+10)")

    if not metrics.use_light_tree:
        score += 5
        findings.append("Light Tree disabled (+5)")

    if metrics.volume_bounces > 0 and metrics.volume_materials > 0:
        score += 5
        findings.append(f"Multi-bounce volumetrics enabled (volume_bounces={metrics.volume_bounces}) (+5)")

    if metrics.subsurf_render_modifiers > 0 or metrics.evaluated_polygons > 1_000_000:
        pts = 5 if metrics.subsurf_render_modifiers <= 5 else 10
        score += pts
        findings.append(
            f"High tessellation load ({metrics.subsurf_render_modifiers} subsurf mods, {metrics.evaluated_polygons:,} polys) (+{pts})"
        )

    return min(100, score), findings
