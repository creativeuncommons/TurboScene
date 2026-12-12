"""Structured JSON and terminal reporting for TurboScene."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from typing import Any, Dict, List, Optional

from .core.audit_scoring import SceneMetrics, compute_bottleneck_score


@dataclass
class CompileReport:
    """Before/after telemetry report emitted by audit and compile runs."""

    profile: str
    input_path: str
    output_path: Optional[str] = None
    export_glb_path: Optional[str] = None
    before: SceneMetrics = field(default_factory=SceneMetrics)
    before_score: int = 0
    before_findings: List[str] = field(default_factory=list)
    after: Optional[SceneMetrics] = None
    after_score: Optional[int] = None
    after_findings: List[str] = field(default_factory=list)
    actions_taken: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    duration_sec: float = 0.0

    def finalize_scores(self) -> None:
        self.before_score, self.before_findings = compute_bottleneck_score(self.before)
        if self.after is not None:
            self.after_score, self.after_findings = compute_bottleneck_score(self.after)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    def format_terminal_summary(self) -> str:
        lines = [
            f"TurboScene Report (profile={self.profile}, duration={self.duration_sec:.2f}s)",
            f"  Input:  {self.input_path}",
        ]
        if self.output_path:
            lines.append(f"  Output: {self.output_path}")
        if self.export_glb_path:
            lines.append(f"  GLB:    {self.export_glb_path}")
        lines.append(
            f"  Before: score={self.before_score}/100 | meshes={self.before.unique_meshes}/{self.before.mesh_objects} unique | glass={self.before.unoptimized_glass_materials}"
        )
        if self.after is not None and self.after_score is not None:
            lines.append(
                f"  After:  score={self.after_score}/100 | meshes={self.after.unique_meshes}/{self.after.mesh_objects} unique | glass={self.after.unoptimized_glass_materials}"
            )
        if self.actions_taken:
            lines.append(f"  Actions ({len(self.actions_taken)}):")
            for act in self.actions_taken[:10]:
                lines.append(f"    - {act}")
            if len(self.actions_taken) > 10:
                lines.append(f"    - ... ({len(self.actions_taken) - 10} more)")
        if self.warnings:
            lines.append("  Warnings:")
            for warn in self.warnings:
                lines.append(f"    ! {warn}")
        return "\n".join(lines)
