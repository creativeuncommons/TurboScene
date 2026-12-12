"""Lazy Swift compiler and runner bridge for native Apple MetalFX upscaling."""

from __future__ import annotations

import json
from pathlib import Path
import platform
import shutil
import subprocess
import time

from .upscaler_base import UpscalerBackend, UpscalerResult


_NATIVE_DIR = Path(__file__).resolve().parents[1] / "native" / "metalfx_upscaler"
_SWIFT_SRC = _NATIVE_DIR / "main.swift"
_BUILD_BIN = _NATIVE_DIR / "build" / "metalfx_upscaler"
_PROBE_CACHE: dict[tuple[str, float], bool] = {}


def ensure_metalfx_binary(force_rebuild: bool = False) -> Path:
    """Compiles native MetalFX CLI via `swiftc -O` when missing or stale."""
    if platform.system() != "Darwin":
        raise RuntimeError("MetalFX upscaler is only supported on macOS Apple Silicon")
    swiftc = shutil.which("swiftc")
    if not swiftc:
        raise RuntimeError("swiftc compiler not found on PATH")
    if not _SWIFT_SRC.is_file():
        raise FileNotFoundError(f"Missing Swift source: {_SWIFT_SRC}")

    needs_build = (
        force_rebuild
        or not _BUILD_BIN.is_file()
        or _SWIFT_SRC.stat().st_mtime > _BUILD_BIN.stat().st_mtime
    )
    if needs_build:
        _BUILD_BIN.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                swiftc,
                "-O",
                "-framework",
                "Metal",
                "-framework",
                "MetalFX",
                "-framework",
                "Foundation",
                str(_SWIFT_SRC),
                "-o",
                str(_BUILD_BIN),
            ],
            check=True,
        )
    return _BUILD_BIN


class MetalFXUpscaler(UpscalerBackend):
    """Apple Silicon MetalFX Temporal/Spatial hardware upscaler."""

    name = "metalfx"

    def __init__(self, mode: str = "temporal") -> None:
        self.mode = mode

    def is_available(self) -> bool:
        if (
            platform.system() != "Darwin"
            or shutil.which("swiftc") is None
            or not _SWIFT_SRC.is_file()
        ):
            return False
        try:
            exe = ensure_metalfx_binary()
            cache_key = (str(exe), exe.stat().st_mtime)
            if cache_key in _PROBE_CACHE:
                return _PROBE_CACHE[cache_key]
            proc = subprocess.run(
                [str(exe), "--probe"],
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
            ok = proc.returncode == 0
            _PROBE_CACHE[cache_key] = ok
            return ok
        except Exception:
            return False

    def upscale(self, manifest_path: Path, out_dir: Path) -> UpscalerResult:
        exe = ensure_metalfx_binary()
        out_dir.mkdir(parents=True, exist_ok=True)
        out_manifest = out_dir / "upscaled_manifest.json"
        if out_manifest.exists():
            out_manifest.unlink()
        t0 = time.perf_counter()
        proc = subprocess.run(
            [
                str(exe),
                "--manifest",
                str(manifest_path),
                "--out-dir",
                str(out_dir),
                "--mode",
                self.mode,
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        if proc.stdout:
            import sys
            sys.stderr.write(proc.stdout)
        data = json.loads(out_manifest.read_text(encoding="utf-8"))
        return UpscalerResult(
            backend="metalfx",
            output_manifest=out_manifest,
            frames_processed=len(data.get("frames", [])),
            duration_sec=round(time.perf_counter() - t0, 4),
            device="Apple Silicon MetalFX",
        )
