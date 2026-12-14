---
name: turboscene
description: Inspect, compile, benchmark, and temporally render Blender (.blend) scenes cleanly using the turboscene CLI with zero MCP daemon overhead and deterministic JSON outputs.
---

# TurboScene Agent Skill

Use this skill whenever asked to optimize a `.blend` file, diagnose slow Cycles renders, export instanced `.glb` game assets, or render animations cleanly with TurboScene.

## Contract Rules

1. **Always check readiness first** when starting on a new host:
   ```bash
   turboscene doctor --json
   ```
   Verify `ready_for_track_a` (and `ready_for_track_b` before calling `render`).
2. **Use `--json` on every invocation** so Blender startup banners never pollute parsed output, and always verify exit code `0`.
3. **Audit before mutating** and preserve source `.blend` files (`compile` writes `*_turbo.blend` unless `-o` specifies another target; never pass `--in-place` unless explicitly requested).
4. **Respect hero object locks:** Never delete or strip `bt_preserve` custom properties on user assets.

## Standard Workflows

### 1. Bottleneck Inspection
```bash
turboscene audit path/to/scene.blend --json
```
Check `before_score` (`0–100`), `before.unique_meshes` vs. `before.mesh_objects`, `before.unoptimized_glass_materials`, `before.unoptimized_water_materials`, and `before.unoptimized_volume_materials`.

### 2. Compile for Cycles Flythrough (`film`, `preview`) or Fast RT (`eevee-rt`)
```bash
turboscene compile path/to/scene.blend \
  -o path/to/scene_film.blend \
  --profile film \
  --geo-nodes-collapse \
  --json
```
Use `--profile preview` for rapid 32-sample / 50%-scale Cycles look-dev or `--profile eevee-rt` for near-instant EEVEE Next ray-traced GI environments.

### 3. GameDev / Godot `.glb` Export
```bash
turboscene compile path/to/asset.blend \
  -o path/to/asset_gamedev.blend \
  --profile gamedev \
  --export-glb path/to/asset.glb \
  --json
```

### 4. Accelerated Track A + Track B Render
```bash
turboscene render path/to/scene.blend \
  --frames 1..24 \
  --profile film \
  --geo-nodes-collapse \
  --scale 0.67 \
  --upscaler auto \
  --frame-stride 2 \
  --quarter-res-volumes \
  --out-dir path/to/render_out \
  --out-video path/to/output.mp4 \
  --json
```
- Sub-res `--profile film` automatically uses `40` Cycles samples per keyframe (override via `--samples N`).
- Omit `--out-video` if `doctor --json` reports `ffmpeg.found == false`.
- Use `--frame-stride 1` for rapid cuts, flickering lights, or chaotic smoke/particles.

### 5. Reproducible A/B Benchmarking
```bash
turboscene bench \
  --scene path/to/scene.blend \
  --frames 1,6,12 \
  --verify-ssim \
  --alternate \
  --runs 2 \
  --json
```
