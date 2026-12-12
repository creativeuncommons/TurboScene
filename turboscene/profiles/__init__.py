"""Profile presets for TurboScene."""

from __future__ import annotations

from typing import Callable, Dict

from ..config import CompileConfig
from .film import build_film_config
from .gamedev import build_gamedev_config
from .preview import build_preview_config

PROFILE_BUILDERS: Dict[str, Callable[[], CompileConfig]] = {
    "film": build_film_config,
    "preview": build_preview_config,
    "gamedev": build_gamedev_config,
}

__all__ = [
    "PROFILE_BUILDERS",
    "build_film_config",
    "build_gamedev_config",
    "build_preview_config",
]
