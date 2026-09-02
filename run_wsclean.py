import os
import argparse
from utils import load_config, read_json
from imager_wsclean import WscleanDirtyImager, WscleanImageCleaner


def main(cfg):
    for sample in os.listdir(cfg.data_dir):
        sample_path = os.path.join(cfg.data_dir, sample)
        ms_path = os.path.join(sample_path, f"composite_{sample}.ms")
        metadata_path = os.path.join(sample_path, f"composite_{sample}.meta.json")
        output_fits_path = os.path.join(cfg.output_dir, sample)
        os.makedirs(output_fits_path, exist_ok=True)

        metadata = read_json(metadata_path)

        if cfg.generate_dirty:
            # Imaging using WSClean
            dirty_imager = WscleanDirtyImager(
                imaging_npixel=metadata["imaging_npixel"],
                imaging_cellsize=metadata["imaging_cellsize"],
            )
            dirty_imager.create_dirty_image(ms_path, output_fits_path=output_fits_path)

        if cfg.generate_clean:
            # Imaging using WSClean
            clean_imager = WscleanImageCleaner(
                imaging_npixel=metadata["imaging_npixel"],
                imaging_cellsize=metadata["imaging_cellsize"],
                niter=cfg.niter,
                mgain=cfg.mgain,
                auto_threshold=cfg.auto_threshold,
            )
            clean_imager.create_cleaned_image(ms_path, output_fits_path=output_fits_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", type=str, default=None, help="Path to YAML config file"
    )
    args = parser.parse_args()
    cfg = load_config(args.config)

    main(cfg)