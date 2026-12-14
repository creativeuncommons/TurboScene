"""In-Blender headless runner executed via `blender -b <file> -P runner.py -- <args>`."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time
from typing import List, Optional

# Ensure TurboScene package root is importable when invoked by Blender's embedded Python
_PKG_ROOT = str(Path(__file__).resolve().parent.parent)
if _PKG_ROOT not in sys.path:
    sys.path.insert(0, _PKG_ROOT)

from turboscene.config import CompileConfig, get_profile_config  # noqa: E402
from turboscene.report import CompileReport  # noqa: E402


def compile_active_scene(
    cfg: CompileConfig,
    input_path: str,
    output_path: Optional[str] = None,
) -> CompileReport:
    """Runs stages 1-5 on the currently open Blender scene and saves outputs."""
    import bpy
    from turboscene.passes.audit import audit_scene
    from turboscene.passes.cycles_tuner import apply_cycles_tuning
    from turboscene.passes.deduplicate import apply_deduplication
    from turboscene.passes.geometry_lod import apply_geometry_lod
    from turboscene.passes.shader_surgery import apply_shader_surgery

    t0 = time.perf_counter()
    before_metrics, _, _ = audit_scene()
    actions_taken: List[str] = []

    # Run shader surgery BEFORE deduplication/GN-collapse so thin-glass & water bounds are intact
    shader_logs = apply_shader_surgery(cfg.profile, cfg.shader)
    actions_taken.extend(shader_logs)

    _, dedup_logs = apply_deduplication(cfg.deduplicate)
    actions_taken.extend(dedup_logs)

    lod_logs = apply_geometry_lod(cfg.lod)
    actions_taken.extend(lod_logs)

    cycles_logs = apply_cycles_tuning(cfg.bounces)
    actions_taken.extend(cycles_logs)

    if output_path:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        bpy.ops.wm.save_as_mainfile(filepath=str(out_p))
        actions_taken.append(f"Saved compiled .blend -> {out_p}")

    if cfg.export_glb:
        glb_p = Path(cfg.export_glb)
        glb_p.parent.mkdir(parents=True, exist_ok=True)
        bpy.ops.export_scene.gltf(
            filepath=str(glb_p),
            export_format="GLB",
            export_apply=False,
        )
        actions_taken.append(f"Exported glTF/GLB (instancing preserved) -> {glb_p}")

    after_metrics, _, _ = audit_scene()
    report = CompileReport(
        profile=cfg.profile,
        input_path=input_path,
        output_path=output_path,
        export_glb_path=cfg.export_glb or None,
        before=before_metrics,
        after=after_metrics,
        actions_taken=actions_taken,
        duration_sec=time.perf_counter() - t0,
    )
    report.finalize_scores()
    return report


def _parse_blender_tail_args(argv: List[str]) -> argparse.Namespace:
    if "--" in argv:
        tail = argv[argv.index("--") + 1 :]
    else:
        tail = []

    parser = argparse.ArgumentParser(description="TurboScene In-Blender Runner")
    parser.add_argument("--mode", choices=["audit", "compile"], required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", default="")
    parser.add_argument("--profile", default="film", choices=["film", "preview", "gamedev", "eevee-rt"])
    parser.add_argument("--geo-nodes-collapse", action="store_true")
    parser.add_argument("--clean-mesh", action="store_true")
    parser.add_argument("--force-glass", action="store_true")
    parser.add_argument("--export-glb", default="")
    parser.add_argument("--in-place", action="store_true")
    parser.add_argument("--report", default="")
    return parser.parse_args(tail)


def main() -> int:
    import bpy
    from turboscene.passes.audit import audit_scene

    args = _parse_blender_tail_args(sys.argv)
    if args.mode == "audit":
        t0 = time.perf_counter()
        before, _, _ = audit_scene()
        report = CompileReport(
            profile="audit",
            input_path=args.input,
            before=before,
            duration_sec=time.perf_counter() - t0,
        )
        report.finalize_scores()
    else:
        cfg = get_profile_config(args.profile)
        cfg.deduplicate.geo_nodes_collapse = bool(args.geo_nodes_collapse)
        cfg.lod.clean_mesh = bool(args.clean_mesh)
        cfg.shader.force_glass = bool(args.force_glass)
        cfg.export_glb = args.export_glb
        cfg.in_place = bool(args.in_place)

        out_path = args.output
        if not out_path:
            in_p = Path(args.input)
            out_path = str(in_p) if args.in_place else str(in_p.with_name(f"{in_p.stem}_turbo.blend"))
        if Path(out_path).resolve() == Path(args.input).resolve() and not args.in_place:
            raise ValueError("Refusing to overwrite input .blend without --in-place")

        report = compile_active_scene(cfg, input_path=args.input, output_path=out_path)

    if args.report:
        rep_p = Path(args.report)
        rep_p.parent.mkdir(parents=True, exist_ok=True)
        rep_p.write_text(report.to_json() + "\n", encoding="utf-8")

    print(report.format_terminal_summary())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
