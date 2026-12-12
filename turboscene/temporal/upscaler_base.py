# SPDX-License-Identifier: GPL-3.0-or-later
"""Cross-platform upscaler backend contract, selection, and runtime fallback."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import json
import logging
from pathlib import Path
import platform
import shutil
import subprocess
import time
from typing import Iterator


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class UpscalerResult:
    """Structured result emitted by any TurboScene temporal upscaler backend."""

    backend: str
    output_manifest: Path
    frames_processed: int
    duration_sec: float
    device: str


class UpscalerBackend(ABC):
    """Abstract contract for macOS MetalFX, PyTorch/NumPy TAAU, FSR 3.1, and DLSS."""

    name: str = "base"

    @abstractmethod
    def is_available(self) -> bool:
        """Return True if this backend can execute on the current machine."""

    @abstractmethod
    def upscale(self, manifest_path: Path, out_dir: Path) -> UpscalerResult:
        """Upscale an AOV manifest bundle and return an UpscalerResult."""


class ExternalPluginUpscaler(UpscalerBackend):
    """Adapter for external GPU upscalers supporting the TurboScene plugin CLI."""

    def __init__(self, backend_name: str, executable_name: str) -> None:
        self.name = backend_name
        self.executable_name = executable_name

    def is_available(self) -> bool:
        """Check whether the plugin exists and passes its runtime capability probe."""
        exe = shutil.which(self.executable_name)
        if not exe:
            return False

        try:
            proc = subprocess.run(
                [exe, "--probe"],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
        except Exception:
            return False

        return proc.returncode == 0

    def upscale(self, manifest_path: Path, out_dir: Path) -> UpscalerResult:
        """Execute the external plugin and validate its output manifest."""
        exe = shutil.which(self.executable_name)
        if not exe:
            raise RuntimeError(
                f"External upscaler binary {self.executable_name!r} not found on PATH"
            )

        out_dir.mkdir(parents=True, exist_ok=True)
        out_manifest = out_dir / "upscaled_manifest.json"
        out_manifest.unlink(missing_ok=True)

        t0 = time.perf_counter()
        subprocess.run(
            [exe, "--manifest", str(manifest_path), "--out-dir", str(out_dir)],
            check=True,
        )

        if not out_manifest.is_file():
            raise RuntimeError(
                f"External upscaler {self.executable_name!r} did not write "
                f"{out_manifest}"
            )

        data = json.loads(out_manifest.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise RuntimeError(
                f"External upscaler {self.executable_name!r} returned an invalid "
                "manifest. Expected a JSON object."
            )

        if data.get("origin") != "top_left":
            raise RuntimeError(
                "External upscaler output must declare origin='top_left', "
                f"got {data.get('origin')!r}"
            )

        frames = data.get("frames", [])
        if not isinstance(frames, list):
            raise RuntimeError(
                f"External upscaler {self.executable_name!r} returned an invalid "
                "'frames' field. Expected a JSON array."
            )

        return UpscalerResult(
            backend=self.name,
            output_manifest=out_manifest,
            frames_processed=len(frames),
            duration_sec=round(time.perf_counter() - t0, 4),
            device=str(data.get("device", self.name)),
        )


def _create_backend(name: str) -> UpscalerBackend:
    """Construct a backend without importing unrelated optional dependencies."""
    if name == "metalfx":
        from .metalfx_bridge import MetalFXUpscaler

        return MetalFXUpscaler()

    if name in ("dlss", "fsr3"):
        return ExternalPluginUpscaler(name, f"turboscene-upscaler-{name}")

    if name == "taau":
        from .taau_fallback import TAAUFallbackUpscaler

        return TAAUFallbackUpscaler()

    raise ValueError(
        f"Unknown upscaler {name!r}; expected auto, metalfx, fsr3, dlss, or taau"
    )


def _available_accelerators() -> Iterator[UpscalerBackend]:
    """Yield available GPU backends in platform-specific priority order."""
    names = ("dlss", "fsr3")
    if platform.system() == "Darwin":
        names = ("metalfx", *names)

    for name in names:
        try:
            backend = _create_backend(name)
            available = backend.is_available()
        except Exception:
            logger.warning(
                "Failed to initialize or probe upscaler %r. Trying the next backend.",
                name,
                exc_info=True,
            )
            continue

        if available:
            yield backend


def select_upscaler_backend(requested: str = "auto") -> UpscalerBackend:
    """Select MetalFX on macOS, then DLSS, FSR 3.1, or TAAU in automatic mode."""
    req = requested.strip().lower()

    if req == "auto":
        for backend in _available_accelerators():
            return backend

        # Preserve TAAU as the default last-resort backend.
        return _create_backend("taau")

    backend = _create_backend(req)
    if not backend.is_available():
        raise RuntimeError(f"Requested upscaler {req!r} is not available on this host")

    return backend


def upscale_with_fallback(
    requested: str,
    manifest_path: Path,
    out_dir: Path,
) -> UpscalerResult:
    """Run the requested upscaler with automatic runtime fallback when enabled.

    Explicit backend requests propagate selection and execution failures.
    Automatic selection tries each available accelerator in priority order
    before attempting TAAU. TAAU failures propagate to the caller.
    """
    req = requested.strip().lower()

    if req != "auto":
        return select_upscaler_backend(req).upscale(manifest_path, out_dir)

    for backend in _available_accelerators():
        try:
            return backend.upscale(manifest_path, out_dir)
        except Exception:
            logger.warning(
                "Upscaler %r failed during execution. Trying the next backend.",
                backend.name,
                exc_info=True,
            )

    return select_upscaler_backend("taau").upscale(manifest_path, out_dir)
