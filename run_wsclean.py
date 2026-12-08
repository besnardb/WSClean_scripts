import os
import argparse
from utils import load_config, read_json
from imager_wsclean import WscleanDirtyImager, WscleanImageCleaner
from metrics import save_image, fits_to_np


def main(cfg):
    if os.path.exists(cfg.samples_dir):
        val_samples = read_json(cfg.samples_dir)["val_samples"]
    for sample in os.listdir(cfg.data_dir):
        if int(sample) not in val_samples:
            continue
        sample_path = os.path.join(cfg.data_dir, sample)
        gt_path = os.path.join(sample_path, f"composite_{sample}.fits")
        ms_list = [f for f in os.listdir(sample_path) if f.endswith(".ms")]
        ms_paths = [os.path.join(sample_path, ms) for ms in ms_list]
        metadata_path = os.path.join(sample_path, f"composite_{sample}.meta.json")
        output_fits_path = os.path.join(cfg.output_dir, sample, "wsclean")
        os.makedirs(output_fits_path, exist_ok=True)

        metadata = read_json(metadata_path)

        if cfg.generate_dirty:
            # Imaging using WSClean
            dirty_imager = WscleanDirtyImager(
                imaging_npixel=metadata["imaging_npixel"],
                imaging_cellsize=metadata["imaging_cellsize"],
            )
            dirty_imager.create_dirty_image(ms_paths, output_fits_path=output_fits_path)

        if cfg.generate_clean:
            # Imaging using WSClean
            clean_imager = WscleanImageCleaner(
                imaging_npixel=metadata["imaging_npixel"],
                imaging_cellsize=metadata["imaging_cellsize"],
                niter=cfg.niter,
                mgain=cfg.mgain,
                auto_threshold=cfg.auto_threshold,
            )
            clean_imager.create_cleaned_image(ms_paths, output_fits_path=output_fits_path)

        if cfg.save_image:
            x = fits_to_np(gt_path)  if os.path.exists(gt_path) else None
            x_init = fits_to_np(os.path.join(output_fits_path, f"composite_{sample}_cleaned-dirty.fits"))
            x_hat = fits_to_np(os.path.join(output_fits_path, f"composite_{sample}_cleaned-image.fits"))
            save_image(out_path=os.path.join(output_fits_path, f"{sample}.png"), x=x, x_init=x_init, x_hat=x_hat, title=f"Sample {sample}", max_pixel=x.max(), min_pixel=x.min())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", type=str, default=None, help="Path to YAML config file"
    )
    args = parser.parse_args()
    cfg = load_config(args.config)

    main(cfg)