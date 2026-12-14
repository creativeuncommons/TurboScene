"""Host Python CLI for TurboScene (zero bpy import at CLI level)."""

from __future__ import annotations

import argparse
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Dict, List, Optional, Sequence


_RUNNER_PATH = Path(__file__).resolve().parent / "runner.py"


def find_blender_binary(explicit_path: Optional[str] = None) -> Optional[str]:
    """Resolves Blender executable across CLI flag, env var, PATH, and standard OS paths."""
    if explicit_path:
        expanded = os.path.abspath(os.path.expanduser(explicit_path))
        if os.path.isfile(expanded) and os.access(expanded, os.X_OK):
            return expanded
        raise FileNotFoundError(f"Explicit --blender path is not executable: {explicit_path}")

    env_bin = os.environ.get("TURBOSCENE_BLENDER", "").strip()
    if env_bin:
        expanded = os.path.abspath(os.path.expanduser(env_bin))
        if os.path.isfile(expanded) and os.access(expanded, os.X_OK):
            return expanded
        raise FileNotFoundError(f"$TURBOSCENE_BLENDER is not executable: {env_bin}")

    candidates: List[str] = []
    which_bin = shutil.which("blender")
    if which_bin:
        candidates.append(which_bin)
    candidates.extend(
        [
            "/Applications/Blender.app/Contents/MacOS/Blender",
            "/opt/homebrew/bin/blender",
            "/usr/local/bin/blender",
            "/snap/bin/blender",
            "/usr/bin/blender",
            "C:/Program Files/Blender Foundation/Blender 5.3/blender.exe",
            "C:/Program Files/Blender Foundation/Blender 4.4/blender.exe",
            "C:/Program Files/Blender Foundation/Blender 4.2/blender.exe",
        ]
    )

    for cand in candidates:
        expanded = os.path.abspath(os.path.expanduser(cand))
        if os.path.isfile(expanded) and os.access(expanded, os.X_OK):
            return expanded
    return None


def build_blender_subprocess_cmd(
    blender_bin: str,
    input_blend: str,
    runner_args: Sequence[str],
    runner_path: Path = _RUNNER_PATH,
) -> List[str]:
    """Constructs deterministic headless Blender invocation command."""
    return [
        blender_bin,
        "-b",
        str(input_blend),
        "--python-exit-code",
        "1",
        "-P",
        str(runner_path),
        "--",
        *runner_args,
    ]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="turboscene",
        description="TurboScene: Universal scene compiler and render accelerator for Blender",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_doc = sub.add_parser("doctor", help="Inspect local Blender, GPU upscalers, and Track B readiness")
    p_doc.add_argument("--blender", default=None, help="Path to Blender executable")
    p_doc.add_argument("--json", action="store_true", help="Emit machine-readable JSON only on stdout")

    p_audit = sub.add_parser("audit", help="Read-only scene bottleneck audit")
    p_audit.add_argument("input", help="Input .blend file")
    p_audit.add_argument("--blender", default=None, help="Path to Blender executable")
    p_audit.add_argument("--report", default="", help="Write JSON report path")
    p_audit.add_argument("--json", action="store_true", help="Emit machine-readable JSON only on stdout")

    p_comp = sub.add_parser("compile", help="Compile .blend into optimized scene")
    p_comp.add_argument("input", help="Input .blend file")
    p_comp.add_argument("-o", "--output", default="", help="Output .blend path")
    p_comp.add_argument("--profile", choices=["film", "preview", "gamedev", "eevee-rt"], default="film")
    p_comp.add_argument("--geo-nodes-collapse", action="store_true")
    p_comp.add_argument("--clean-mesh", action="store_true")
    p_comp.add_argument("--force-glass", action="store_true")
    p_comp.add_argument("--export-glb", default="", help="Optional .glb export path")
    p_comp.add_argument("--in-place", action="store_true", help="Allow overwriting input .blend")
    p_comp.add_argument("--blender", default=None, help="Path to Blender executable")
    p_comp.add_argument("--report", default="", help="Write JSON report path")
    p_comp.add_argument("--json", action="store_true", help="Emit machine-readable JSON only on stdout")

    p_bench = sub.add_parser("bench", help="Run reproducible Glass Palace benchmark suite")
    p_bench.add_argument("--scene", default="glass_palace", help="'glass_palace' or path to .blend")
    p_bench.add_argument("--frames", default="1,6,12", help="Comma-separated frame indices")
    p_bench.add_argument("--verify-ssim", action="store_true", help="Compute SSIM & diff heatmap")
    p_bench.add_argument("--alternate", action="store_true", help="Alternate A/B run order across iterations")
    p_bench.add_argument("--runs", type=int, default=1, help="Number of benchmark iterations (min 2 with --alternate)")
    p_bench.add_argument("--out-dir", default="turboscene_bench", help="Benchmark output directory")
    p_bench.add_argument("--blender", default=None, help="Path to Blender executable")
    p_bench.add_argument("--json", action="store_true", help="Emit machine-readable JSON only on stdout")

    p_render = sub.add_parser("render", help="Render animation with Track A + Track B temporal pipeline")
    p_render.add_argument("input", help="Input .blend file")
    p_render.add_argument("--frames", default="1..12", help="Frame range e.g. 1..12 or 1,3,5")
    p_render.add_argument("--profile", choices=["film", "preview", "gamedev"], default="film")
    p_render.add_argument("--scale", type=float, default=0.67, help="Render resolution scale (0.25-1.0)")
    p_render.add_argument("--upscaler", choices=["auto", "metalfx", "fsr3", "dlss", "taau"], default="auto")
    p_render.add_argument("--frame-stride", type=int, choices=[1, 2], default=1)
    p_render.add_argument("--quarter-res-volumes", action="store_true")
    p_render.add_argument("--samples", type=int, default=0, help="Override Cycles samples per Track B keyframe (0=auto)")
    p_render.add_argument("--geo-nodes-collapse", action="store_true", help="Enable GN point-cloud collapse during Track A compile")
    p_render.add_argument("--out-dir", default="turboscene_render", help="Output folder")
    p_render.add_argument("--out-video", default="", help="Optional MP4 output path")
    p_render.add_argument("--fps", type=int, default=24)
    p_render.add_argument("--skip-compile", action="store_true")
    p_render.add_argument("--blender", default=None, help="Path to Blender executable")
    p_render.add_argument("--json", action="store_true", help="Emit machine-readable JSON only on stdout")

    return parser


def _require_blender(explicit_path: Optional[str]) -> Optional[str]:
    try:
        blender_bin = find_blender_binary(explicit_path)
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return None
    if blender_bin is None:
        print(
            "Error: Blender executable not found.\n"
            "Install Blender LTS (e.g. `brew install --cask blender` on macOS) "
            "or pass `--blender /path/to/blender` / set $TURBOSCENE_BLENDER.",
            file=sys.stderr,
        )
    return blender_bin


def _probe_pkg(import_name: str, dist_name: str | None = None) -> Dict[str, Any]:
    spec = importlib.util.find_spec(import_name)
    if spec is None:
        return {"installed": False, "version": None}
    version = None
    try:
        version = importlib.metadata.version(dist_name or import_name)
    except Exception:
        pass
    return {"installed": True, "version": version}


def run_doctor(explicit_blender: Optional[str] = None) -> Dict[str, Any]:
    """Collects non-mutating environment readiness diagnostics for Track A and Track B."""
    from .temporal.upscaler_base import _create_backend, select_upscaler_backend

    blender_error: Optional[str] = None
    blender_bin: Optional[str] = None
    try:
        blender_bin = find_blender_binary(explicit_blender)
    except FileNotFoundError as exc:
        blender_error = str(exc)

    blender_version: Optional[str] = None
    if blender_bin:
        try:
            proc = subprocess.run([blender_bin, "--version"], capture_output=True, text=True, timeout=10, check=False)
            if proc.returncode == 0 and proc.stdout.strip():
                blender_version = proc.stdout.strip().splitlines()[0].strip()
        except Exception:
            pass

    deps = {
        "numpy": _probe_pkg("numpy"),
        "scipy": _probe_pkg("scipy"),
        "pillow": _probe_pkg("PIL", "pillow"),
        "torch": _probe_pkg("torch"),
    }

    ffmpeg_path = shutil.which("ffmpeg")
    swiftc_path = shutil.which("swiftc")
    dlss_path = shutil.which("turboscene-upscaler-dlss")
    fsr3_path = shutil.which("turboscene-upscaler-fsr3")

    available_backends: Dict[str, bool] = {}
    for name in ("metalfx", "dlss", "fsr3", "taau"):
        try:
            available_backends[name] = bool(_create_backend(name).is_available())
        except Exception:
            available_backends[name] = False

    selected_backend = select_upscaler_backend("auto").name

    ready_a = bool(blender_bin)
    ready_b = bool(
        blender_bin
        and deps["numpy"]["installed"]
        and deps["scipy"]["installed"]
        and deps["pillow"]["installed"]
    )

    return {
        "blender": {
            "found": bool(blender_bin),
            "path": blender_bin,
            "version": blender_version,
            "error": blender_error,
        },
        "python": {
            "version": platform.python_version(),
            "executable": sys.executable,
        },
        "platform": {
            "system": platform.system(),
            "machine": platform.machine(),
            "release": platform.release(),
        },
        "dependencies": deps,
        "ffmpeg": {"found": bool(ffmpeg_path), "path": ffmpeg_path},
        "tools": {
            "swiftc": swiftc_path,
            "turboscene-upscaler-dlss": dlss_path,
            "turboscene-upscaler-fsr3": fsr3_path,
        },
        "upscaler": {
            "selected": selected_backend,
            "available": available_backends,
        },
        "ready_for_track_a": ready_a,
        "ready_for_track_b": ready_b,
    }


def _run_blender_json_mode(cmd: List[str], report_path: Optional[Path], command_name: str) -> int:
    """Runs Blender headless while keeping stdout reserved for clean JSON."""
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode == 0 and report_path is not None and report_path.is_file():
        print(report_path.read_text(encoding="utf-8").strip())
        return 0
    err_tail = (proc.stderr or proc.stdout or "").strip()[-1500:]
    if proc.stderr:
        sys.stderr.write(proc.stderr)
    print(
        json.dumps(
            {
                "ok": False,
                "command": command_name,
                "returncode": proc.returncode,
                "error": err_tail or "Blender exited without writing report",
            },
            indent=2,
        )
    )
    return proc.returncode or 1


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "doctor":
        info = run_doctor(args.blender)
        if args.json:
            print(json.dumps(info, indent=2))
        else:
            b = info["blender"]
            print("TurboScene Environment Doctor")
            print(f"  Blender:   {'OK' if b['found'] else 'MISSING'} ({b['version'] or b['error'] or 'not found'})")
            print(f"  Python:    {info['python']['version']} ({info['platform']['system']}/{info['platform']['machine']})")
            dep_str = ", ".join(
                f"{k}={'ok' if v['installed'] else 'missing'}" for k, v in info["dependencies"].items()
            )
            print(f"  Packages:  {dep_str}")
            print(f"  ffmpeg:    {'OK (' + info['ffmpeg']['path'] + ')' if info['ffmpeg']['found'] else 'missing (needed for --out-video)'}")
            print(f"  Upscaler:  {info['upscaler']['selected']} (available: {info['upscaler']['available']})")
            print(f"  Readiness: Track A={'YES' if info['ready_for_track_a'] else 'NO'} | Track B={'YES' if info['ready_for_track_b'] else 'NO'}")
        return 2 if info["blender"]["error"] else 0

    if args.command == "audit":
        blender_bin = _require_blender(args.blender)
        if blender_bin is None:
            if args.json:
                print(json.dumps({"ok": False, "command": "audit", "returncode": 2, "error": "Blender executable not found"}, indent=2))
            return 2
        if args.json:
            with tempfile.TemporaryDirectory() as tmpdir:
                rep_p = Path(args.report) if args.report else (Path(tmpdir) / "audit_report.json")
                tail = ["--mode", "audit", "--input", args.input, "--report", str(rep_p)]
                cmd = build_blender_subprocess_cmd(blender_bin, args.input, tail)
                return _run_blender_json_mode(cmd, rep_p, "audit")
        tail = ["--mode", "audit", "--input", args.input]
        if args.report:
            tail.extend(["--report", args.report])
        cmd = build_blender_subprocess_cmd(blender_bin, args.input, tail)
        return subprocess.run(cmd, check=False).returncode

    if args.command == "compile":
        in_p = Path(args.input).resolve()
        if args.output and Path(args.output).resolve() == in_p and not args.in_place:
            msg = "Output path matches input .blend. Pass --in-place to allow overwriting."
            print(f"Error: {msg}", file=sys.stderr)
            if args.json:
                print(json.dumps({"ok": False, "command": "compile", "returncode": 2, "error": msg}, indent=2))
            return 2
        blender_bin = _require_blender(args.blender)
        if blender_bin is None:
            if args.json:
                print(json.dumps({"ok": False, "command": "compile", "returncode": 2, "error": "Blender executable not found"}, indent=2))
            return 2
        tail = ["--mode", "compile", "--input", args.input, "--profile", args.profile]
        if args.output:
            tail.extend(["--output", args.output])
        if args.geo_nodes_collapse:
            tail.append("--geo-nodes-collapse")
        if args.clean_mesh:
            tail.append("--clean-mesh")
        if args.force_glass:
            tail.append("--force-glass")
        if args.export_glb:
            tail.extend(["--export-glb", args.export_glb])
        if args.in_place:
            tail.append("--in-place")
        if args.json:
            with tempfile.TemporaryDirectory() as tmpdir:
                rep_p = Path(args.report) if args.report else (Path(tmpdir) / "compile_report.json")
                tail.extend(["--report", str(rep_p)])
                cmd = build_blender_subprocess_cmd(blender_bin, args.input, tail)
                return _run_blender_json_mode(cmd, rep_p, "compile")
        if args.report:
            tail.extend(["--report", args.report])
        cmd = build_blender_subprocess_cmd(blender_bin, args.input, tail)
        return subprocess.run(cmd, check=False).returncode

    if args.command == "bench":
        blender_bin = _require_blender(args.blender)
        if blender_bin is None:
            if args.json:
                print(json.dumps({"ok": False, "command": "bench", "returncode": 2, "error": "Blender executable not found"}, indent=2))
            return 2
        cmd = [
            sys.executable,
            "-m",
            "turboscene.benchmarks.run_benchmarks",
            "--blender",
            blender_bin,
            "--scene",
            args.scene,
            "--frames",
            args.frames,
            "--runs",
            str(max(1, int(args.runs))),
            "--out-dir",
            args.out_dir,
        ]
        if args.verify_ssim:
            cmd.append("--verify-ssim")
        if args.alternate:
            cmd.append("--alternate")
        if args.json:
            cmd.append("--json")
        return subprocess.run(cmd, check=False).returncode

    if args.command == "render":
        import math
        from .temporal.pipeline import parse_frame_range, run_temporal_pipeline

        if not math.isfinite(args.scale) or not (0.25 <= args.scale <= 1.0):
            print(f"Error: --scale must be within [0.25, 1.0], got {args.scale}", file=sys.stderr)
            return 2
        if args.fps <= 0:
            print(f"Error: --fps must be positive, got {args.fps}", file=sys.stderr)
            return 2

        blender_bin = _require_blender(args.blender)
        if blender_bin is None:
            if args.json:
                print(json.dumps({"ok": False, "command": "render", "returncode": 2, "error": "Blender executable not found"}, indent=2))
            return 2
        rep = run_temporal_pipeline(
            input_blend=Path(args.input),
            out_dir=Path(args.out_dir),
            frames=parse_frame_range(args.frames),
            profile=args.profile,
            scale=args.scale,
            upscaler=args.upscaler,
            frame_stride=args.frame_stride,
            quarter_res_volumes=bool(args.quarter_res_volumes),
            out_video=args.out_video,
            fps=args.fps,
            blender_bin=blender_bin,
            skip_compile=bool(args.skip_compile),
            quiet=bool(args.json),
            samples=(int(args.samples) if args.samples > 0 else None),
            geo_nodes_collapse=bool(args.geo_nodes_collapse),
        )
        print(json.dumps(rep, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
