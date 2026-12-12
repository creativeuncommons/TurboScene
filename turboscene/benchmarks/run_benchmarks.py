"""Orchestrates baseline vs. compiled headless Blender render benchmarks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
import re
import statistics
import subprocess
import sys
import time
from typing import Any, Dict, List

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from turboscene.benchmarks.verify_ssim import compare_images  # noqa: E402
from turboscene.cli import build_blender_subprocess_cmd, find_blender_binary  # noqa: E402


_TIME_RE = re.compile(r"Time:\s*(\d+):(\d+\.\d+)")


def parse_cycles_render_seconds(stdout: str) -> float:
    """Parses total render seconds reported in Blender Cycles stdout."""
    total = 0.0
    for mins_s, secs_s in _TIME_RE.findall(stdout):
        total += int(mins_s) * 60.0 + float(secs_s)
    return total


def build_benchmark_schedule(runs: int = 1, alternate: bool = False) -> List[List[str]]:
    """Builds per-iteration variant orderings (alternating order defeats thermal/cache bias)."""
    effective_runs = max(1, int(runs))
    if alternate and effective_runs == 1:
        effective_runs = 2

    schedule: List[List[str]] = []
    for idx in range(effective_runs):
        if alternate and (idx % 2 == 1):
            schedule.append(["preview", "film", "raw"])
        else:
            schedule.append(["raw", "film", "preview"])
    return schedule


def _render_frames(blender_bin: str, blend_path: Path, frames: List[int], out_pattern: Path) -> Dict[str, float]:
    out_pattern.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        blender_bin,
        "-b",
        str(blend_path),
        "-o",
        str(out_pattern),
        "-F",
        "PNG",
        "-f",
        ",".join(str(f) for f in frames),
    ]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    wall = time.perf_counter() - t0
    parsed = parse_cycles_render_seconds(proc.stdout)
    return {"wall_sec": round(wall, 3), "cycles_sec": round(parsed or wall, 3)}


def _aggregate_variant_runs(entries: List[Dict[str, float]]) -> Dict[str, float]:
    walls = [float(e["wall_sec"]) for e in entries]
    cycles = [float(e["cycles_sec"]) for e in entries]
    out = {
        "wall_sec": round(statistics.median(walls), 3),
        "cycles_sec": round(statistics.median(cycles), 3),
    }
    if len(entries) > 1:
        out["mean_wall_sec"] = round(statistics.mean(walls), 3)
        out["min_wall_sec"] = round(min(walls), 3)
        out["max_wall_sec"] = round(max(walls), 3)
    return out


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run TurboScene local benchmark suite")
    parser.add_argument("--blender", default=None)
    parser.add_argument("--scene", default="glass_palace")
    parser.add_argument("--frames", default="1,6,12")
    parser.add_argument("--verify-ssim", action="store_true")
    parser.add_argument("--alternate", action="store_true", help="Alternate A/B run order across runs")
    parser.add_argument("--runs", type=int, default=1, help="Number of benchmark iterations (min 2 when --alternate)")
    parser.add_argument("--json", action="store_true", help="Keep subprocess output off stdout; emit pure JSON")
    parser.add_argument("--out-dir", default="turboscene_bench")
    args = parser.parse_args(argv)

    blender_bin = find_blender_binary(args.blender)
    if blender_bin is None:
        print("Error: Blender binary required to run live benchmarks.", file=sys.stderr)
        return 2

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    frames = [int(f.strip()) for f in args.frames.split(",") if f.strip()]
    sub_kwargs: Dict[str, Any] = {"check": True}
    if args.json:
        sub_kwargs.update({"capture_output": True, "text": True})

    if args.scene == "glass_palace":
        raw_blend = out_dir / "glass_palace_raw.blend"
        gen_script = Path(__file__).resolve().parent / "gen_glass_palace.py"
        subprocess.run(
            [
                blender_bin,
                "-b",
                "--factory-startup",
                "--python-exit-code",
                "1",
                "-P",
                str(gen_script),
                "--",
                "--output",
                str(raw_blend),
            ],
            **sub_kwargs,
        )
    else:
        raw_blend = Path(args.scene)

    film_blend = out_dir / f"{raw_blend.stem}_film.blend"
    film_report = out_dir / "compile_film_report.json"
    subprocess.run(
        build_blender_subprocess_cmd(
            blender_bin,
            str(raw_blend),
            [
                "--mode",
                "compile",
                "--input",
                str(raw_blend),
                "--output",
                str(film_blend),
                "--profile",
                "film",
                "--report",
                str(film_report),
            ],
        ),
        **sub_kwargs,
    )

    preview_blend = out_dir / f"{raw_blend.stem}_preview.blend"
    preview_report = out_dir / "compile_preview_report.json"
    subprocess.run(
        build_blender_subprocess_cmd(
            blender_bin,
            str(raw_blend),
            [
                "--mode",
                "compile",
                "--input",
                str(raw_blend),
                "--output",
                str(preview_blend),
                "--profile",
                "preview",
                "--report",
                str(preview_report),
            ],
        ),
        **sub_kwargs,
    )

    blends = {
        "raw": (raw_blend, out_dir / "raw_renders" / "frame_####.png"),
        "film": (film_blend, out_dir / "film_renders" / "frame_####.png"),
        "preview": (preview_blend, out_dir / "preview_renders" / "frame_####.png"),
    }

    schedule = build_benchmark_schedule(runs=args.runs, alternate=bool(args.alternate))
    by_variant: Dict[str, List[Dict[str, float]]] = {"raw": [], "film": [], "preview": []}
    per_run: List[Dict[str, Any]] = []

    for run_idx, order in enumerate(schedule, start=1):
        run_rec: Dict[str, Any] = {"run": run_idx, "order": order}
        for variant in order:
            blend_p, out_pat = blends[variant]
            stats = _render_frames(blender_bin, blend_p, frames, out_pat)
            by_variant[variant].append(stats)
            run_rec[variant] = stats
        per_run.append(run_rec)

    raw_stats = _aggregate_variant_runs(by_variant["raw"])
    film_stats = _aggregate_variant_runs(by_variant["film"])
    preview_stats = _aggregate_variant_runs(by_variant["preview"])

    speedup_film = raw_stats["wall_sec"] / max(film_stats["wall_sec"], 1e-3)
    speedup_preview = raw_stats["wall_sec"] / max(preview_stats["wall_sec"], 1e-3)
    ssim_results = []
    if args.verify_ssim:
        for f in frames:
            ref_png = out_dir / "raw_renders" / f"frame_{f:04d}.png"
            test_png = out_dir / "film_renders" / f"frame_{f:04d}.png"
            if ref_png.is_file() and test_png.is_file():
                qm = compare_images(
                    ref_png,
                    test_png,
                    heatmap_path=out_dir / "heatmaps" / f"diff_{f:04d}.png",
                )
                ssim_results.append({"frame": f, **qm.to_dict()})

    summary = {
        "scene": str(raw_blend),
        "frames": frames,
        "methodology": {
            "alternated": bool(args.alternate),
            "runs": len(schedule),
            "schedule": schedule,
            "platform": platform.platform(),
            "python": platform.python_version(),
        },
        "raw": raw_stats,
        "compiled_film": film_stats,
        "compiled_preview": preview_stats,
        "speedup_film_x": round(speedup_film, 2),
        "speedup_preview_x": round(speedup_preview, 2),
        "per_run": per_run,
        "ssim": ssim_results,
    }
    (out_dir / "benchmark_report.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
