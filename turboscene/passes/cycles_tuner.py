"""Stage 5: Cycles hardware backend detection and profile bounce tuning."""

from __future__ import annotations

from typing import List

from ..config import BounceConfig


def _configure_best_cycles_device(scene) -> str:
    """Selects OPTIX -> METAL -> HIP -> CUDA -> CPU gracefully."""
    import bpy

    chosen = "CPU"
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        for candidate in ("OPTIX", "METAL", "HIP", "CUDA"):
            try:
                prefs.compute_device_type = candidate
                prefs.get_devices()
                usable = [d for d in prefs.devices if d.type == candidate]
                if usable:
                    for dev in prefs.devices:
                        dev.use = dev.type == candidate
                    chosen = candidate
                    break
            except Exception:
                continue
    except Exception:
        chosen = "CPU"

    scene.render.engine = "CYCLES"
    if hasattr(scene, "cycles"):
        scene.cycles.device = "CPU" if chosen == "CPU" else "GPU"
    return chosen


def apply_cycles_tuning(cfg: BounceConfig) -> List[str]:
    """Applies Cycles hardware selection, bounce caps, persistent data, and OIDN."""
    import bpy

    scene = bpy.context.scene
    device_type = _configure_best_cycles_device(scene)

    render = scene.render
    if hasattr(render, "use_persistent_data"):
        render.use_persistent_data = bool(cfg.use_persistent_data)
    if hasattr(render, "resolution_percentage"):
        render.resolution_percentage = int(cfg.resolution_percentage)

    cycles = getattr(scene, "cycles", None)
    if cycles is None:
        return [f"Cycles tuning skipped (no scene.cycles); device={device_type}"]

    has_foliage = any(
        m.use_nodes
        and m.node_tree is not None
        and any(
            n.type == "GROUP" and n.node_tree is not None and n.node_tree.name == "BT_Foliage_Opt"
            for n in m.node_tree.nodes
        )
        for m in bpy.data.materials
    )
    transp_bounces = max(int(cfg.transparent_max_bounces), 24) if has_foliage else int(cfg.transparent_max_bounces)

    attr_map = {
        "samples": int(cfg.samples),
        "use_adaptive_sampling": bool(cfg.use_adaptive_sampling),
        "adaptive_threshold": float(cfg.adaptive_threshold),
        "use_light_tree": bool(cfg.use_light_tree),
        "max_bounces": int(cfg.max_bounces),
        "diffuse_bounces": int(cfg.diffuse_bounces),
        "glossy_bounces": int(cfg.glossy_bounces),
        "transmission_bounces": int(cfg.transmission_bounces),
        "transparent_max_bounces": transp_bounces,
        "volume_bounces": int(cfg.volume_bounces),
        "volume_step_rate": float(cfg.volume_step_rate),
        "volume_max_steps": int(cfg.volume_max_steps),
        "volume_biased": bool(cfg.volume_biased),
        "caustics_reflective": bool(cfg.caustics_reflective),
        "caustics_refractive": bool(cfg.caustics_refractive),
        "sample_clamp_indirect": float(cfg.sample_clamp_indirect),
        "use_denoising": True,
        "denoiser": str(cfg.denoiser),
        "denoising_input_passes": str(cfg.denoising_input_passes),
    }

    for attr, val in attr_map.items():
        if hasattr(cycles, attr):
            try:
                setattr(cycles, attr, val)
            except Exception:
                pass

    return [
        f"Configured Cycles device={device_type}, samples={cfg.samples}, "
        f"persistent_data={cfg.use_persistent_data}, light_tree={cfg.use_light_tree}, "
        f"bounces={cfg.max_bounces}/{cfg.diffuse_bounces}/{cfg.glossy_bounces}/{cfg.transmission_bounces}"
    ]
