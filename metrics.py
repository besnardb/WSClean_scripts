import numpy as np
import math
from pathlib import Path
from astropy.io import fits

def compute_psnr(x_hat: np.ndarray, x: np.ndarray) -> np.ndarray:
    data_range = (x.max() - x.min()).clip(min=1e-12)
    mse = np.mean((x_hat - x) ** 2).clip(min=1e-12)
    return 10.0 * np.log10((data_range**2) / mse)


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
    mse = ((log_hat - log_x) ** 2).mean().clip(min=1e-30).item()
    return 10.0 * math.log10(1.0 / mse)

def _log_stretch(image: np.ndarray, vmin: float, vmax: float, exponent: float = 1000.0) -> np.ndarray:
    """log stretch: normalize to [0, 1] with (vmin, vmax) then map
    through ``y = log(exponent * x + 1) / log(exponent + 1)``."""
    denom = max(vmax - vmin, 1e-12)
    normalized = np.clip((image - vmin) / denom, 0.0, 1.0)
    return np.log1p(float(exponent) * normalized) / math.log1p(float(exponent)) * denom

def fits_to_np(fits_path):
    with fits.open(fits_path, memmap=False) as hdul:
        img = np.array(hdul[0].data, dtype=np.float32, copy=True)
    img = np.ascontiguousarray(np.nan_to_num(np.squeeze(img)))
    return img

def save_image(
    out_path: str,
    x: np.ndarray,
    x_init: np.ndarray,
    x_hat: np.ndarray,
    title: str,
    max_pixel: float = 1.0,
    min_pixel: float = 0.0,
    log_exponent: float = 1000.0,
) -> None:

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return

    gt = x
    init = x_init
    pred = x_hat
    res = x_hat - x

    # Linear scale range
    vmin = float(gt.min())
    vmax = float(gt.max())

    # Log stretch, referenced against the GT's own dynamic range.
    gt_log = _log_stretch(gt, vmin, vmax, exponent=log_exponent)
    init_log = _log_stretch(init, vmin, vmax, exponent=log_exponent)
    pred_log = _log_stretch(pred, vmin, vmax, exponent=log_exponent)
    res_log = _log_stretch(res, vmin, vmax, exponent=log_exponent)
    amin = 0.0
    amax = 1.0

    psnr = float(compute_psnr(x_hat, x).item())
    psnr_init = float(compute_psnr(x_init, x).item())


    # Log-PSNR values
    log_psnr_pred = compute_log_psnr(
        x_hat, x, max_pixel=max_pixel, min_pixel=min_pixel, exponent=log_exponent
    )
    log_psnr_init = (
        compute_log_psnr(
            x_init, x, max_pixel=max_pixel, min_pixel=min_pixel, exponent=log_exponent
        )
        if x_init is not None
        else None
    )

    init_lin_label = (
        f"Init {psnr:.2f}dB" if psnr_init is not None else "Init"
    )
    init_log_label = (
        f"Init {log_psnr_init:.2f}dB (log)" if log_psnr_init is not None else "Init (log)"
    )
    panels_linear = [
        ("GT (linear)", gt),
        (f"{init_lin_label} (linear)", init),
        (f"Pred {psnr:.2f}dB (linear)", pred),
        ("Residual (linear)", res)
    ]
    panels_log = [
        ("GT (log)", gt_log),
        (init_log_label, init_log),
        (f"Pred {log_psnr_pred:.2f}dB (log)", pred_log),
        ("Residual (log)", res_log)
    ]

    ncols = len(panels_linear)
    fig, axes = plt.subplots(2, ncols, figsize=(4 * ncols, 8))
    for ax, (name, image) in zip(axes[0], panels_linear):
        im = ax.imshow(image, cmap="viridis", vmin=vmin, vmax=vmax)
        ax.set_title(name, fontsize=9)
        ax.axis("off")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    for ax, (name, image) in zip(axes[1], panels_log):
        im = ax.imshow(image, cmap="viridis", vmin=vmin, vmax=vmax)
        ax.set_title(name, fontsize=9)
        ax.axis("off")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle(title)
    fig.tight_layout()
    print(f"Saving image to {out_path}")
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120)
    plt.close(fig)