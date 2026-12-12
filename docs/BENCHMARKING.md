# Benchmarking & Verification Methodology

TurboScene publishes reproducible benchmarks built straight into the package (`turboscene bench`), using strict alternated A/B ordering and objective pixel-fidelity verification (SSIM, PSNR, luminance drift, and false-color diff heatmaps).

---

## 1. Reproducible Reference Suite

Generate and benchmark the built-in Glass Palace architectural scene (`--verify-ssim` computes per-frame SSIM, PSNR, mean luminance drift, and diff heatmaps):

```bash
turboscene bench \
  --scene glass_palace \
  --frames 1,6,12 \
  --verify-ssim \
  --alternate \
  --runs 2 \
  --out-dir turboscene_bench/
```

You can also benchmark **any real `.blend` scene** of your own:

```bash
turboscene bench \
  --scene path/to/your_scene.blend \
  --frames 1,24,48 \
  --verify-ssim \
  --alternate \
  --runs 2 \
  --out-dir my_bench/
```

### Why `--alternate` Matters

On thermally constrained laptops and Apple Silicon SoCs, running Baseline 3 times in a row followed by Optimized 3 times in a row can artificially flatter whichever variant runs on a cooler chassis or warmer OS file cache.

Passing `--alternate` interleaves run ordering (`raw -> film -> preview` on odd iterations, `preview -> film -> raw` on even iterations, promoted to at least 2 runs automatically) and reports:
- **Median** and **mean/min/max** wall-clock and Cycles render times across iterations (`benchmark_report.json`)
- Full **`per_run`** timings + execution schedule
- Platform/Python provenance

---

## 2. Verified Reference Measurements (Apple M2 Pro, Blender 5.3.0)

**Hardware & Software Environment:**
- **Machine:** Apple M2 Pro (19-core GPU, 32 GB unified memory, Metal backend, no hardware RT cores)
- **Blender:** `5.3.0` (`Cycles` on `METAL` vs. uncompiled raw stock baseline)

### Track A Only (866-object Glass Palace, `1280×720`)

| Variant | Speedup | Measured SSIM vs. Raw Baseline | Notes |
| :--- | :---: | :---: | :--- |
| `film` profile | `3.29×` | `0.912–0.917` | Thin architectural glass + water Light-Path surgery, deduplication, adaptive sampling, light tree |
| `preview` profile | `22.06×` | Look-dev tier | `32` samples, `50%` resolution scale (`~2.5s/frame`) |

### Combined Track A + Track B (`960×540`, 5-frame Conservatory Flythrough)

Scene includes architectural skylight glass, rippled water pool, translucent botanical foliage, and volumetric haze (`207` objects):

| Mode | Wall-Clock (5 Frames) | End-to-End Speedup | Fidelity vs. Full-Res Track A |
| :--- | :---: | :---: | :--- |
| Raw Unoptimized Baseline | `207.04s` (`41.41s/frame`) | `1.00×` | — |
| **Track A (`film`) + Track B (`0.67×` MetalFX, `1/4` Vol, `stride=2`)** | **`14.24s` (`2.85s/frame`)** | **`14.54×`** | **Even-frame 2 synth vs. Track A ground truth: `SSIM = 0.9828`, `PSNR = 43.12 dB`, `0.22%` luma drift** (`0.937+` SSIM, `34.7+ dB` PSNR across tested sequences) |

---

## 3. Where TurboScene Does *Not* Help (or Trades Physical Accuracy)

To keep expectations honest:
1. **Tiny single-object / single-material scenes:** Track A scene compilation and Track B Swift/EXR AOV export add ~1–2 seconds of setup overhead. For scenes that already render in under 2 seconds per frame, raw Cycles can be faster end-to-end.
2. **True thick refractive caustics:** Architectural thin-glass optimization deliberately bypasses internal refractive bounces (`BT_ArchGlass_Opt`). Scenes centering on crystal decanters, prisms, or lenses should tag those hero objects with `bt_preserve = 1`.
3. **High-disocclusion explosions / flashing strobes:** `--frame-stride 2` interpolates midpoints from Cycles motion vectors (`R, -G` backward / `-B, +A` forward). Chaotic non-laminar smoke, particle bursts, or one-frame lighting flashes should use `--frame-stride 1`.
4. **C++ Depsgraph Speedups:** TurboScene optimizes Cycles shader evaluation, mesh instancing (including C-level `bpy.data.batch_remove()` and `foreach_set` GN attributes), and temporal resolution/frame budgets inside stock Blender. It does **not** patch Blender's internal C++ `ListBase` dependency graph; for 50,000-object interactive viewport editing, it complements C++ Blender forks seamlessly.
