# TurboScene How-To Handbook

This guide walks you from zero to fast, verified Blender renders across **macOS (Apple Silicon MetalFX)**, **Windows/Linux (NVIDIA/AMD/CPU)**, **Blender GUI artists**, **Godot/glTF game pipelines**, and **AI coding agents**.

---

## 1. Installation & Environment Check

### Install the CLI & Optional Temporal Render Stack

TurboScene's Track A compiler has **zero external Python dependencies** beyond Blender itself. Track B temporal upscaling, 1/4-res volumetric splitting, and SSIM verification use standard scientific Python (`numpy`, `scipy`, `pillow`) plus `ffmpeg` for MP4 muxing.

```bash
# Clone & install CLI + Track B render dependencies
git clone https://github.com/CreativeUncommons/turboscene.git
cd turboscene
pip install -e ".[render]"
```

On Windows/Linux with an NVIDIA or AMD GPU, optionally install PyTorch (with CUDA/ROCm) to accelerate the built-in `taau` upscaler:

```bash
pip install torch
```

### Run `turboscene doctor`

Before touching any scene, verify that TurboScene sees Blender, Python packages, `ffmpeg`, and your GPU upscaler:

```bash
turboscene doctor
# Or for machine-readable output:
turboscene doctor --json
```

If Blender lives in a custom location, specify `--blender /path/to/blender` or set `TURBOSCENE_BLENDER`:

```bash
export TURBOSCENE_BLENDER="/Applications/Blender.app/Contents/MacOS/Blender"
```

---

## 2. Cookbook: Photoreal Architectural & AI-Generated `.blend` Flythroughs

AI scene generators and architectural kitbashes often ship with 500–50,000 duplicate un-instanced meshes, double-sided thick refractive glass walls (causing dark fireflies), brute-force world/fog volumes, and excessive diffuse/glossy bounce depths.

### Step 1: Audit First (Read-Only)

```bash
turboscene audit conservatory.blend --report audit.json
```

This never modifies `conservatory.blend`. Check the `0–100` bottleneck score, unique-to-total mesh ratio, and unoptimized glass/water/foliage/volume counts.

### Step 2: Compile a Non-Destructive Copy (Track A)

```bash
turboscene compile conservatory.blend \
  -o conservatory_film.blend \
  --profile film \
  --geo-nodes-collapse \
  --clean-mesh \
  --report compile_report.json
```

What each flag does:
- `--profile film`: Configures `96` Cycles samples, adaptive threshold `0.03`, Light Tree, persistent BVH (`use_persistent_data = True`), OIDN denoising, Light-Path glass/water/foliage surgery, and camera-ray-gated `Ambient Occlusion` culling (`samples <= 2`, preventing secondary bounce ray multiplication).
- `--profile eevee-rt` *(v0.2.0)*: Compiles the scene for Blender 4.2+/5.x EEVEE Next ray-traced GI (`taa_render_samples=32`, raytracing enabled) for near-instant environment renders without path-tracing cost.
- `--geo-nodes-collapse`: Collapses large clusters (`>=32` identical static, un-parented, un-animated, shear-free objects) into Geometry Nodes `Instance on Points` point clouds and removes old object clutter via `bpy.data.batch_remove()`.
- `--clean-mesh`: Runs `bmesh` merge-by-distance and strips loose/degenerate geometry on static meshes.
- **Safety:** Refuses to overwrite your source `.blend` unless you explicitly pass `--in-place`.

### Step 3: Render with Temporal Super-Resolution + 1/4 Volumes + 2× Stride (Track B)

```bash
turboscene render conservatory.blend \
  --frames 1..120 \
  --profile film \
  --scale 0.67 \
  --upscaler auto \
  --frame-stride 2 \
  --quarter-res-volumes \
  --fps 24 \
  --out-dir out_conservatory/ \
  --out-video out_conservatory/flythrough.mp4
```

How this achieves **10×–15×+** speedups without sacrificing look:
1. Compiles the scene once with Track A (pass `--geo-nodes-collapse` directly on `render` as well).
2. Renders Cycles **only on odd keyframes** (`1, 3, 5, ..., 119`) at `0.67×` resolution (`45%` pixel count) with Halton `(2, 3)` sub-pixel jitter, auto-scaled to **`40` samples** for temporal accumulation (or override with `--samples N`), and muted volumes.
3. Upscales odd frames cleanly using `metalfx` (macOS), external `dlss`/`fsr3`, or `taau`.
4. Renders volumetric haze at **`0.25×` resolution** (`6.25%` ray budget) and composites via GPU-accelerated (`MPS`/`CUDA` PyTorch when available) Depth-Guided Joint Bilateral Upsampling.
5. Synthesizes even frames (`2, 4, ...`) via Z-buffered bidirectional Cycles `Vector` optical flow warping and muxes everything into an H.264 `.mp4`.

> **Tip:** Already compiled a `.blend` or edited it manually? Pass `--skip-compile` to `turboscene render` so it runs Track B directly on your exact `.blend`.

---

## 3. Cookbook: Blender GUI Artist Workflow (Extension N-Panel)

Prefer working inside Blender's viewport? Build and install the Blender 4.2+ Extension:

```bash
python3 scripts/build_extension_zip.py --out dist/turboscene-extension.zip
```

1. Open Blender → **Edit → Preferences → Get Extensions → Install from Disk** → pick `dist/turboscene-extension.zip`.
2. In the **3D Viewport**, press `N` and open the **TurboScene** tab.
3. Choose a preset (`Film`, `Preview`, or `GameDev`), toggle `Geometry Nodes Collapse`, `Clean Static Meshes`, or `Force Thin Glass`.
4. Click **Audit Scene** for an instant bottleneck readout, or **Compile & Save Copy** to optimize and save `<name>_turbo.blend` non-destructively.

### Protecting Hero Objects from Deduplication / Collapse

TurboScene automatically skips objects with `ARMATURE`, `CLOTH`, `FLUID`, or `SOFT_BODY` modifiers, shape keys, or mesh animation data. To manually lock any object so TurboScene never deduplicates or collapses it:

1. Select the object in Blender → **Object Properties → Custom Properties**.
2. Click **New**, rename the property to `bt_preserve`, and set its value to `1` (or `True`).

---

## 4. Cookbook: GameDev / Godot / glTF Pipeline

Use the `gamedev` profile when compiling environment/prop kits for real-time engines:

```bash
turboscene compile modular_castle.blend \
  -o modular_castle_gamedev.blend \
  --profile gamedev \
  --export-glb build/modular_castle.glb \
  --report build/gamedev_report.json
```

Why `gamedev` behaves differently from `film`:
- **Skips Cycles-only Light-Path overrides** on clean glTF PBR materials so Principled BSDF graphs export intact to Godot/Unreal/Unity.
- **Deduplicates identical props** cleanly with `export_apply=False` during `.glb` export so instanced meshes stay instanced in Godot.
- **Generates camera-distance LOD tiers** (`LOD0–LOD2`) and prepares `UV_Bake` slots where configured.

---

## 5. Windows & Linux Dedicated GPUs (`taau`, `dlss`, `fsr3`)

On Apple Silicon (`macOS 14+`), `turboscene render --upscaler auto` selects the native Swift **`MTLFXTemporalScaler`** (`metalfx`), compiled automatically via `swiftc -O`.

On **Windows and Linux**, `--upscaler auto` checks in order:
1. `turboscene-upscaler-dlss` on `PATH` (if `--probe` exits `0`)
2. `turboscene-upscaler-fsr3` on `PATH` (if `--probe` exits `0`)
3. Built-in cross-platform **`taau`** (PyTorch GPU / NumPy + SciPy fallback)

### Integrating an External DLSS or FSR 3 Sidecar Binary

TurboScene is `GPL-3.0-or-later` and never bundles proprietary NVIDIA DLSS binaries. Any external upscaler placed on `PATH` (`turboscene-upscaler-dlss` or `turboscene-upscaler-fsr3`) is supported if it implements two CLI invocations:

1. **Capability probe:** `turboscene-upscaler-<name> --probe` → exit `0` when hardware/drivers are ready (non-zero triggers clean fallback to the next backend).
2. **Upscale pass:** `turboscene-upscaler-<name> --manifest <path/to/aov_manifest.json> --out-dir <out_dir>`:
   - Reads `aov_manifest.json` containing `render_w`, `render_h`, `target_w`, `target_h`, `clip_start`, and per-frame bottom-left float16 `.f16` RGBA color, float16 motion (`Vector` RG where top-left `curr→prev = (R, -G)`), and float32 depth `.f32`.
   - Writes `<out_dir>/upscaled_manifest.json` with `"origin": "top_left"`, `"target_w"`, `"target_h"`, and `"frames": [{"frame": N, "color": "..._up.f16"}, ...]` (RGBA float16 top-left).

---

## 6. Driving TurboScene from AI Coding Agents (`--json`)

Coding agents (`Codex`, `Claude Code`, `Astra`) can invoke `turboscene` directly without an MCP daemon using `--json` on any subcommand:

```bash
turboscene doctor --json
turboscene audit scene.blend --json
turboscene compile scene.blend -o scene_turbo.blend --profile film --json
turboscene bench --verify-ssim --alternate --runs 2 --json
turboscene render scene.blend --frames 1..24 --scale 0.67 --frame-stride 2 --out-video out.mp4 --json
```

When `--json` is passed:
- Blender splash banners and progress output are captured away from `stdout` (or written to `stderr`).
- `stdout` emits **valid JSON only**.
- Failures exit non-zero and emit `{"ok": false, "command": "...", "returncode": N, "error": "..."}` cleanly.

See **[`skills/turboscene/SKILL.md`](../skills/turboscene/SKILL.md)** for a ready-to-drop Agent Skill definition.

---

## 7. Complete CLI Reference

| Command | Purpose | Key Flags |
| :--- | :--- | :--- |
| `turboscene doctor` | Verify Blender, deps, `ffmpeg`, upscalers | `--blender PATH`, `--json` |
| `turboscene audit <blend>` | Read-only 0–100 bottleneck inspection | `--report JSON`, `--blender PATH`, `--json` |
| `turboscene compile <blend>` | Run Track A scene optimization | `-o OUT`, `--profile {film,preview,gamedev,eevee-rt}`, `--geo-nodes-collapse`, `--clean-mesh`, `--force-glass`, `--export-glb PATH`, `--in-place`, `--report JSON`, `--json` |
| `turboscene bench` | Run Glass Palace / custom scene A/B bench | `--scene {glass_palace\|PATH}`, `--frames 1,6,12`, `--verify-ssim`, `--alternate`, `--runs N`, `--out-dir DIR`, `--json` |
| `turboscene render <blend>` | Full Track A + Track B render pipeline | `--frames 1..12`, `--profile`, `--scale 0.67`, `--upscaler {auto,metalfx,fsr3,dlss,taau}`, `--frame-stride {1,2}`, `--quarter-res-volumes`, `--samples N`, `--geo-nodes-collapse`, `--fps 24`, `--skip-compile`, `--out-dir DIR`, `--out-video MP4`, `--json` |

---

## 8. Troubleshooting

- **`Blender executable not found`**: Pass `--blender /path/to/blender` or export `TURBOSCENE_BLENDER`. Run `turboscene doctor` to confirm detection.
- **Refractive thick glass turned into thin glass unexpectedly**: Don't pass `--force-glass`; tag critical refractive lens/liquid objects with `bt_preserve = 1`.
- **Ghosting on even frames (`stride=2`)**: Fast camera cuts, moving textures, or chaotic smoke lack valid optical flow across 2 frames. Render that shot with `--frame-stride 1` while keeping `--scale 0.67` + `--quarter-res-volumes`.
- **`ffmpeg` missing when passing `--out-video`**: Omit `--out-video` to still emit sequential PNGs in `out_dir/frames/`, or install `ffmpeg` (`brew install ffmpeg` / `apt install ffmpeg`).
