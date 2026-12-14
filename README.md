# TurboScene

**Universal deterministic scene compiler and temporal render accelerator for Blender** (`GPL-3.0-or-later`).

TurboScene speeds up bloated architectural, procedural, AI-generated, and game-ready `.blend` scenes by **10×–20× on commodity hardware** — without forking Blender, without generative frame hallucinations, and without altering your artistic workflow.

- **None of the optimization is AI.** Everything runs deterministically in Blender's own Python/Cycles/Geometry-Nodes engine plus graphics-native temporal reconstruction (`MetalFX`, `DLSS`, `FSR 3`, or `TAAU`).
- **Works on stock Blender 4.2+ (tested on Blender 5.3.0)** and stacks cleanly on top of C++ Blender forks such as **Angelo** (`.blend` in, compiled `.blend` / `.glb` / `.mp4` out).
- **Zero-daemon CLI + Blender Extension UI:** Use it directly from Blender's N-Panel (`View3D → Sidebar → TurboScene`), from your terminal, or from coding agents (`Codex`, `Claude Code`, `Astra`) via strict `--json` output and a drop-in [`SKILL.md`](skills/turboscene/SKILL.md).

---

## Architecture

```mermaid
flowchart LR
    A[Input .blend] --> B1[1. Audit: 0-100 Score]
    subgraph Track A: Deterministic Scene Compiler
        B1 --> B2[2. Shader Surgery: Glass / Water / Foliage / Volumes]
        B2 --> B3[3. Canonical Deduplicator + C batch_remove + GN Collapse]
        B3 --> B4[4. Geometry Clean & Camera-Spline LOD]
        B4 --> B5[5. Cycles Tuner: Metal / OptiX / HIP / CUDA]
    end
    B5 --> C1[B1. Halton Jitter + 0.5x-0.67x AOVs -> MetalFX / TAAU]
    subgraph Track B: Temporal + Volumetric Pipeline
        C1 --> C2[B3. 1/4-Res Holdout Volumes + Joint Bilateral Upsample]
        C2 --> C3[B2. 2x Bidirectional Z-Buffered Frame Synthesis]
    end
    C3 --> D[ACES Tone-Map -> PNG Sequence / H.264 MP4]
```

### Track A — Universal Scene Compiler
1. **Read-Only Audit (`audit`):** Scores scene bottlenecks (`0–100`), duplicate geometry, unoptimized refractive glass/water/foliage shaders, and dense volume settings.
2. **Physics-Safe Shader & AO Surgery:** Runs before deduplication so bounding thicknesses remain intact; installs Light-Path thin-glass (`BT_ArchGlass_Opt`), water (`BT_Water_Opt`), stochastic foliage (`BT_Foliage_Opt`), equiangular volumes, and **gates `ShaderNodeAmbientOcclusion` nodes to camera rays only (`samples <= 2`)** so secondary bounces never multiply Cycles ray budgets.
3. **50k-Ready Canonical Deduplication:** Centroid-normalized SHA-256 mesh hashing collapses identical objects (even with shifted local origins or transforms) into shared datablocks or Geometry Nodes `Instance on Points` clouds (`--geo-nodes-collapse`), using dictionary caches, `foreach_set` point attributes, and C-level `bpy.data.batch_remove()` to avoid $O(N^2)$ depsgraph churn.
4. **Camera-Spline LOD & GameDev Export:** Conservatively culls/decimates off-frustum or distant meshes while protecting custom-tagged hero assets (`bt_preserve`), or builds clean LOD0–LOD2 + instanced `.glb` exports for Godot/glTF (`--profile gamedev`).
5. **Cycles Hardware Tuner:** Automatically configures `OPTIX → METAL → HIP → CUDA → CPU`, persistent BVH (`use_persistent_data`), adaptive sampling, Light Tree, bounce caps, and OIDN denoising.

### Track B — Temporal Super-Resolution, 1/4-Res Volumes & 2× Frame Synthesis
- **B1 — Sub-Resolution Jitter + GPU Upscaling:** Renders Cycles at `0.50×–0.67×` with 16-phase Halton `(2, 3)` sub-pixel jitter (automatically budgeting `40` Cycles samples per keyframe on sub-res `film` runs, overridable via `--samples`) and exports AOVs for `MTLFXTemporalScaler` (macOS), external `DLSS`/`FSR 3` sidecars, or PyTorch/SciPy `TAAU`.
- **B2 — 2× Bidirectional Frame Synthesis:** Renders odd keyframes (`1, 3, 5, ...`) and synthesizes even midpoints via vectorized Z-buffered forward/backward optical-flow warping with occlusion detection (`turboscene render --frame-stride 2`).
- **B3 — 1/4-Resolution Volumetric Splitting:** Renders volumetric haze/god-rays at `0.25×` resolution and composites back at full resolution using Depth-Guided Joint Bilateral Upsampling (PyTorch `MPS`/`CUDA` GPU-accelerated when available, with NumPy fallback).

### Profiles
- **`film`** — Photoreal Cycles flythrough (`96` samples standalone, auto `40` samples under sub-res Track B), adaptive threshold `0.03`, AO bounce culling, Light Tree, persistent BVH.
- **`preview`** — Rapid look-dev pass (`32` samples, `50%` scale).
- **`gamedev`** — Godot/glTF instancing (`export_apply=False`), LOD0–LOD2, `UV_Bake` preservation.
- **`eevee-rt`** *(v0.2.0)* — Configures Blender 4.2+/5.x EEVEE Next ray-traced GI (`BLENDER_EEVEE_NEXT`/`BLENDER_EEVEE`, `32` TAA samples, RT GI + volumetric shadows) for near-instant environment previews.

---

## 30-Second Quickstart

```bash
# Install TurboScene + optional Track B render stack (numpy, scipy, pillow)
pip install -e ".[render]"

# 1. Verify Blender, upscaler backend, and ffmpeg in one command
turboscene doctor

# 2. Inspect bottlenecks without modifying your file
turboscene audit scene.blend

# 3. Compile non-destructively for photoreal Cycles flythroughs
turboscene compile scene.blend -o scene_turbo.blend --profile film --geo-nodes-collapse

# 4. Full Track A + B render to MP4 (0.67x upscaling + 1/4 volumes + 2x stride)
turboscene render scene.blend \
  --frames 1..24 \
  --profile film \
  --scale 0.67 \
  --upscaler auto \
  --frame-stride 2 \
  --quarter-res-volumes \
  --out-dir out/ \
  --out-video out/flythrough.mp4
```

Need step-by-step walkthroughs for macOS, Windows/Linux NVIDIA/AMD GPUs, Godot exports, or Blender GUI artists? Read the full **[How-To Handbook](docs/HOW_TO.md)**.

---

## Verified Benchmarks (Apple M2 Pro, Metal GPU, Blender 5.3.0)

Reproduced using TurboScene's built-in Glass Palace & Conservatory stress scenes (`960×540`, `207` objects including architectural glass, rippled reflecting pool, translucent foliage, and volumetric haze, on Apple M2 Pro 19-core GPU / 32 GB RAM):

| Pipeline Mode | Wall-Clock (5 Frames) | Speedup | Measured Fidelity vs. Full-Res Track A |
| :--- | :---: | :---: | :--- |
| Raw Unoptimized Baseline | `207.04s` (`41.41s/frame`) | `1.00×` | Reference scene (`film` baseline without passes) |
| **Track A + B (`film`, `0.67×` MetalFX, `1/4` Vol, `stride=2`)** | **`14.24s` (`2.85s/frame`)** | **`14.54×`** | **Synthesized frame 2: `SSIM 0.9828`, `PSNR 43.12 dB`, `0.22%` luma drift** (`0.937+` across frames) |

Reproduce Track A benchmarks on your own hardware (with thermal-bias protection via `--alternate`):

```bash
turboscene bench --verify-ssim --alternate --runs 2
```

Full measurement protocol, scene generators, and SSIM/heatmaps are documented in **[Benchmarking & Methods](docs/BENCHMARKING.md)**.

---

## Known Trade-Offs & Limitations

TurboScene chooses predictable real-world speedups over brute-force light transport. Be aware of these boundaries:

| Optimization | Visual / Physical Trade-Off | Mitigation / When to Opt Out |
| :--- | :--- | :--- |
| Thin Glass (`BT_ArchGlass_Opt`) | Replaces physically thick Snell refraction with Light-Path architectural transmission. Drops true refractive caustics and thick-lens distortion. | Leave `--force-glass` off; thick curved objects (`>0.15 m`) stay untouched automatically, or set custom property `bt_preserve = 1`. |
| 2× Frame Synthesis (`--frame-stride 2`) | Assumes smooth camera/object motion derivable from Cycles `Vector` passes. Fast disoccluding smoke, particle explosions, or strobing lights can ghost. | Use `--frame-stride 1` for chaotic VFX shots; keep `stride=2` for architectural/environment flythroughs. |
| 1/4-Res Volumes (`--quarter-res-volumes`) | Softens micro-detail at sharp silhouettes intersecting dense fog. | Disable for close-up macro shots inside thick heterogeneous smoke. |
| Track B Compile Overhead | Export + Swift MetalFX / Python overhead (`~1–2s`) is only amortized on heavy scenes or multi-frame animations. | On trivial 1-object scenes under `2s/frame`, use Track A `compile` alone (`--skip-compile` or direct Cycles). |

---

## Cross-Platform Upscalers (macOS, Windows, Linux)

| Backend | Hardware / OS | Distribution |
| :--- | :--- | :--- |
| `metalfx` | Apple Silicon (macOS 14+) | Built-in Swift CLI (`swiftc -O`, auto-compiled on first use) |
| `taau` | NVIDIA / AMD / Intel / CPU (Win, Linux, macOS) | Built-in Python/PyTorch/NumPy/SciPy temporal upscaler |
| `dlss` | NVIDIA RTX Tensor Cores (Win, Linux) | Optional user-installed `turboscene-upscaler-dlss` binary |
| `fsr3` | Vulkan GPUs (AMD/NVIDIA/Intel, Win, Linux) | Optional user-installed `turboscene-upscaler-fsr3` binary |

See **[External Upscaler Plugin Contract](docs/HOW_TO.md#windows--linux-dedicated-gpus-taau-dlss-fsr3)** for `--probe` and manifest specs.

---

## Documentation & Agent Integration

- **[Self-Serve How-To Guide (`docs/HOW_TO.md`)](docs/HOW_TO.md)** — Installation, artist GUI extension workflow, architectural flythroughs, Godot `.glb` pipeline, `--json` agent usage, and troubleshooting.
- **[Benchmarking & Methods (`docs/BENCHMARKING.md`)](docs/BENCHMARKING.md)** — Reproducible benchmark commands, alternated A/B protocol, SSIM/PSNR metrics.
- **[Portable Agent Skill (`skills/turboscene/SKILL.md`)](skills/turboscene/SKILL.md)** — Drop-in skill file for Codex, Claude Code, and compatible coding agents driving `turboscene --json`.

## Blender Extension Installation (4.2+)

Build a clean Blender 4.2+ Extension `.zip` from the repository root:

```bash
python3 scripts/build_extension_zip.py --out dist/turboscene-extension.zip
```

Then install via **Edit → Preferences → Get Extensions → Install from Disk** and open **View3D → Sidebar (N-Panel) → TurboScene**.

---

## License & Trademarks

Licensed under **GNU GPL-3.0-or-later** ([`LICENSE`](LICENSE)).  
TurboScene is an independent open-source project and is **not** endorsed by, affiliated with, or sponsored by the Blender Foundation. "Blender" is a registered trademark of the Blender Foundation. Apple and MetalFX are trademarks of Apple Inc. AMD FidelityFX FSR is a trademark of Advanced Micro Devices, Inc. NVIDIA DLSS is a trademark of NVIDIA Corporation.
