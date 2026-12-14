"""Profile presets for TurboScene."""

from __future__ import annotations

from typing import Callable, Dict

from ..config import CompileConfig
from .eevee_rt import build_eevee_rt_config
from .film import build_film_config
from .gamedev import build_gamedev_config
from .preview import build_preview_config

PROFILE_BUILDERS: Dict[str, Callable[[], CompileConfig]] = {
    "eevee-rt": build_eevee_rt_config,
    "film": build_film_config,
    "preview": build_preview_config,
    "gamedev": build_gamedev_config,
}

__all__ = [
    "PROFILE_BUILDERS",
    "build_eevee_rt_config",
    "build_film_config",
    "build_gamedev_config",
    "build_preview_config",
]
