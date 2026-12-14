import argparse
import math
import numpy as np
import torch.nn.functional as F
from pathlib import Path
from astropy.io import fits

def _log_stretch(
    t, vmin, vmax, exponent = 1000.0
):
    """Log stretch: normalize to [0, 1] with (vmin, vmax) then map
    through ``y = log(exponent * x + 1) / log(exponent + 1)``."""
    denom = max(float(vmax) - float(vmin), 1e-12)
    normalized = np.clip(((t - vmin) / denom), 0.0, 1.0)
    return np.log1p(float(exponent) * normalized) / math.log1p(float(exponent))

def _signed_log_stretch(
    t, vmin, vmax, exponent: float = 1000.0
):
    """Log stretch for losses: identical to ``_log_stretch`` on
    ``[vmin, vmax]`` but odd-symmetric below ``vmin`` and unclamped, so
    negative predictions keep a non-zero gradient instead of being ignored."""
    denom = max(float(vmax) - float(vmin), 1e-12)
    normalized = (t - vmin) / denom
    return (
        np.sign(normalized)
        * np.log1p(float(exponent) * np.abs(normalized))
        / math.log1p(float(exponent))
    )

def compute_log_psnr(
    x_hat: np.ndarray,
    x: np.ndarray,
    max_pixel: float,
    min_pixel: float = 0.0,
    exponent: float = 1000.0,
) -> float:
    """PSNR computed in the same log-stretched domain used for display."""
    log_x = _log_stretch(x, min_pixel, max_pixel, exponent=exponent)
    log_hat = _log_stretch(x_hat, min_pixel, max_pixel, exponent=exponent)
    mse = np.clip(((log_hat - log_x) ** 2).mean(), a_min=1e-30, a_max=None).item()
    return 10.0 * math.log10(1.0 / mse)

def _downsample(image: np.ndarray, max_size: int) -> np.ndarray:
    """Block max-pooling over the last two axes (remainder rows/cols are dropped)."""
    height, width = image.shape[-2:]
    block_size = max(height, width) // max_size
    if block_size <= 1:
        return image
    out_h, out_w = height // block_size, width // block_size
    cropped = image[..., : out_h * block_size, : out_w * block_size]
    blocks = cropped.reshape(*image.shape[:-2], out_h, block_size, out_w, block_size)
    return blocks.max(axis=(-3, -1))


def _symmetric_limit(image: np.ndarray, percentile: float = 99.5) -> float:
    limit = float(np.percentile(np.abs(image), percentile))
    return max(limit, 1e-12)

def save_debug_image(
    out_path: str | Path,
    x: np.ndarray,
    x_init: np.ndarray,
    x_hat: np.ndarray,
    title: str,
    max_pixel: float = 1.0,
    min_pixel: float = 0.0,
    log_exponent: float = 1000.0,
    max_display_size: int = 1024,
) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return

    vmin = float(x.min())
    vmax = float(x.max())
    log_psnr_pred = compute_log_psnr(
        x_hat, x, max_pixel=max_pixel, min_pixel=min_pixel, exponent=log_exponent
    )
    log_psnr_init = compute_log_psnr(
        x_init, x, max_pixel=max_pixel, min_pixel=min_pixel, exponent=log_exponent
    )

    # Reduction
    x_small = _downsample(x, max_display_size)
    x_init_small = _downsample(x_init, max_display_size)
    x_hat_small = _downsample(x_hat, max_display_size)

    gt_log = _signed_log_stretch(x_small, vmin, vmax, exponent=log_exponent)
    init_log = _signed_log_stretch(x_init_small, vmin, vmax, exponent=log_exponent)
    pred_log = _signed_log_stretch(x_hat_small, vmin, vmax, exponent=log_exponent)
    residual = pred_log - gt_log

    image_panels = [
        ("GT (log)", gt_log),
        (f"Init {log_psnr_init:.2f}dB (log)", init_log),
        (f"Pred {log_psnr_pred:.2f}dB (log)", pred_log),
    ]

    image_min = min(float(np.nanmin(image)) for _, image in image_panels)
    image_max = max(float(np.nanmax(image)) for _, image in image_panels)
    residual_limit = _symmetric_limit(residual)

    fig, axes = plt.subplots(1, 4, figsize=(18, 5), constrained_layout=True)

    for ax, (name, image) in zip(axes[:3], image_panels):
        image_plot = ax.imshow(image, cmap="viridis", vmin=image_min, vmax=image_max)
        ax.set_title(name, fontsize=9)
        ax.axis("off")
    fig.colorbar(image_plot, ax=axes[:3], fraction=0.02, pad=0.02)

    residual_plot = axes[3].imshow(
        residual, cmap="RdBu_r", vmin=-residual_limit, vmax=residual_limit
    )
    axes[3].set_title("Residual (log): pred - GT", fontsize=9)
    axes[3].axis("off")
    fig.colorbar(residual_plot, ax=axes[3], fraction=0.046, pad=0.02)

    fig.suptitle(title)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120)
    plt.close(fig)

def main(data_dir, output_dir):
    data_dir = Path(data_dir)
    output_dir = Path(output_dir)

    for sample in data_dir.iterdir():
        if not sample.is_dir():
            continue
        sample_id = int(sample.name)
        sample_output_dir = output_dir / "wsclean" / str(sample_id)
        sample_output_dir.mkdir(parents=True, exist_ok=True)

        gt_path = sample / f"composite_{sample_id}.fits"
        dirty_path = sample / f"composite_{sample_id}_cleaned-dirty.fits"
        pred_path = sample / f"composite_{sample_id}_cleaned-image.fits"

        if not (gt_path.exists() and dirty_path.exists() and pred_path.exists()):
            print(f"Skipping sample {sample_id}: missing files")
            continue

        gt = fits.getdata(gt_path)
        max_pixel = float(gt.max())
        min_pixel = float(gt.min())
        dirty = fits.getdata(dirty_path)
        pred = fits.getdata(pred_path)

        print("Saving debug image for sample", sample_id)
        save_debug_image(
            out_path=sample_output_dir / f"{sample_id}_panels.png",
            x=gt,
            x_init=dirty,
            x_hat=pred,
            title=f"Sample {sample_id}",
            max_pixel=max_pixel,
            min_pixel=min_pixel,
            log_exponent=10000.0,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data_dir", type=str, default=None, help="Path to samples directory"
    )
    parser.add_argument(
        "--output_dir", type=str, default=None, help="output directory for saving images"
    )
    args = parser.parse_args()
    data_dir = args.data_dir
    output_dir = args.output_dir

    main(data_dir, output_dir)