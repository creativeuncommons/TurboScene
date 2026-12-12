"""Pure numpy + Pillow SSIM, PSNR, luminance drift, and diff-heatmap verifier."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class ImageQualityMetrics:
    """Perceptual comparison metrics between reference and compiled renders."""

    ssim: float
    psnr_db: float
    mean_luminance_drift_pct: float
    max_abs_diff: float
    width: int
    height: int

    def to_dict(self):
        return asdict(self)


def _gaussian_kernel_1d(size: int = 11, sigma: float = 1.5) -> np.ndarray:
    coords = np.arange(size, dtype=np.float64) - (size - 1) * 0.5
    g = np.exp(-(coords ** 2) / (2.0 * sigma ** 2))
    return g / np.sum(g)


def _convolve_separable(img: np.ndarray, kernel_1d: np.ndarray) -> np.ndarray:
    pad = len(kernel_1d) // 2
    padded = np.pad(img, ((pad, pad), (pad, pad)), mode="reflect")
    # Horizontal pass
    horiz = np.zeros((padded.shape[0], img.shape[1]), dtype=np.float64)
    for k, w in enumerate(kernel_1d):
        horiz += w * padded[:, k : k + img.shape[1]]
    # Vertical pass
    out = np.zeros_like(img, dtype=np.float64)
    for k, w in enumerate(kernel_1d):
        out += w * horiz[k : k + img.shape[0], :]
    return out


def compute_ssim_2d(ref: np.ndarray, test: np.ndarray) -> float:
    """Computes Wang et al. (2004) 11x11 Gaussian-window SSIM on [0, 255] arrays."""
    if ref.shape != test.shape:
        raise ValueError(f"Shape mismatch: {ref.shape} vs {test.shape}")
    kernel = _gaussian_kernel_1d(11, 1.5)
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2

    x = ref.astype(np.float64)
    y = test.astype(np.float64)

    mu_x = _convolve_separable(x, kernel)
    mu_y = _convolve_separable(y, kernel)

    mu_x2 = mu_x * mu_x
    mu_y2 = mu_y * mu_y
    mu_xy = mu_x * mu_y

    sigma_x2 = np.maximum(0.0, _convolve_separable(x * x, kernel) - mu_x2)
    sigma_y2 = np.maximum(0.0, _convolve_separable(y * y, kernel) - mu_y2)
    sigma_xy = _convolve_separable(x * y, kernel) - mu_xy

    num = (2.0 * mu_xy + c1) * (2.0 * sigma_xy + c2)
    den = (mu_x2 + mu_y2 + c1) * (sigma_x2 + sigma_y2 + c2)
    ssim_map = num / np.maximum(den, 1e-12)
    return float(np.mean(ssim_map))


def compare_arrays(
    ref_rgb: np.ndarray,
    test_rgb: np.ndarray,
    heatmap_path: Optional[Path] = None,
) -> ImageQualityMetrics:
    """Computes SSIM, PSNR, and luminance drift between two HxWx3 uint8 RGB arrays."""
    if ref_rgb.shape != test_rgb.shape:
        raise ValueError(f"Image dimension mismatch: {ref_rgb.shape} vs {test_rgb.shape}")

    ref_f = ref_rgb.astype(np.float64)
    test_f = test_rgb.astype(np.float64)

    # Rec.709 luminance
    ref_lum = 0.2126 * ref_f[..., 0] + 0.7152 * ref_f[..., 1] + 0.0722 * ref_f[..., 2]
    test_lum = 0.2126 * test_f[..., 0] + 0.7152 * test_f[..., 1] + 0.0722 * test_f[..., 2]

    ssim_channels = [compute_ssim_2d(ref_f[..., c], test_f[..., c]) for c in range(3)]
    ssim_val = float(sum(ssim_channels) / 3.0)

    mse = float(np.mean((ref_f - test_f) ** 2))
    psnr = 99.0 if mse <= 1e-12 else 10.0 * math.log10((255.0 ** 2) / mse)

    mean_ref_lum = float(np.mean(ref_lum))
    mean_test_lum = float(np.mean(test_lum))
    lum_drift_pct = (abs(mean_test_lum - mean_ref_lum) / max(mean_ref_lum, 1.0)) * 100.0
    max_abs_diff = float(np.max(np.abs(ref_f - test_f)))

    if heatmap_path is not None:
        diff_amp = np.clip(np.mean(np.abs(ref_f - test_f), axis=-1) * 4.0, 0.0, 255.0).astype(np.uint8)
        heat_rgb = np.stack(
            [
                diff_amp,
                np.clip(255 - diff_amp * 2, 0, 255).astype(np.uint8),
                np.zeros_like(diff_amp),
            ],
            axis=-1,
        )
        side_by_side = np.concatenate([ref_rgb, test_rgb, heat_rgb], axis=1)
        heatmap_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(side_by_side).save(heatmap_path)

    h, w, _ = ref_rgb.shape
    return ImageQualityMetrics(
        ssim=round(ssim_val, 6),
        psnr_db=round(psnr, 3),
        mean_luminance_drift_pct=round(lum_drift_pct, 3),
        max_abs_diff=round(max_abs_diff, 3),
        width=w,
        height=h,
    )


def compare_images(
    ref_path: Path,
    test_path: Path,
    heatmap_path: Optional[Path] = None,
) -> ImageQualityMetrics:
    """Loads two PNG/JPG files and compares them."""
    ref_arr = np.asarray(Image.open(ref_path).convert("RGB"), dtype=np.uint8)
    test_arr = np.asarray(Image.open(test_path).convert("RGB"), dtype=np.uint8)
    return compare_arrays(ref_arr, test_arr, heatmap_path=heatmap_path)


def main() -> int:
    parser = argparse.ArgumentParser(description="TurboScene SSIM / PSNR image verifier")
    parser.add_argument("ref", help="Reference PNG path")
    parser.add_argument("test", help="Compiled PNG path")
    parser.add_argument("--heatmap", default="", help="Optional side-by-side diff heatmap PNG")
    args = parser.parse_args()

    hm = Path(args.heatmap) if args.heatmap else None
    metrics = compare_images(Path(args.ref), Path(args.test), heatmap_path=hm)
    print(json.dumps(metrics.to_dict(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
