from __future__ import annotations

import math
import os
import shutil
import subprocess
from dataclasses import dataclass
from typing import List, Optional, Union

from typing_extensions import override

_WSCLEAN_BINARY = "wsclean"

def _get_command_prefix() -> str:
    return (
        "OPENBLAS_NUM_THREADS=1 "
    )

@dataclass
class WscleanImageCleanerConfig():
    """Config / parameters of a WscleanImageCleaner.

    Adds parameters specific to WscleanImageCleaner.

    Attributes:
        niter (Optional[int]): Maximum number of clean iterations to perform.
            Defaults to 50000.
        mgain (Optional[float]): Cleaning gain for major iterations: Ratio of peak that
            will be subtracted in each major iteration. To use major iterations, 0.85 is
            a good value. Defaults to 0.8.
        auto_threshold (Optional[int]): Relative clean threshold. Estimate noise level
            using a robust estimator and stop at sigma x stddev. Defaults to 3.

    """
    imaging_npixel: Optional[int] = 1024
    imaging_cellsize: Optional[float] = 0.0001  # radians
    niter: Optional[int] = 50000
    mgain: Optional[float] = 0.8
    auto_threshold: Optional[int] = 3


class WscleanDirtyImager():
    """Dirty imager based on the WSClean library.

    WSClean is integrated by calling the wsclean command line tool.
    The parameters in the config (DirtyImagerConfig) attribute are passed to wsclean.
    Use the create_image_custom_command function if you need to set params
    not available in DirtyImagerConfig.

    Attributes:
        config (DirtyImagerConfig): Config containing parameters for
            dirty imaging

    """

    TMP_PREFIX_DIRTY = "WSClean-dirty-"
    TMP_PURPOSE_DIRTY = "Disk cache for WSClean dirty images"

    OUTPUT_FITS_DIRTY = "wsclean-dirty.fits"

    def __init__(self, imaging_npixel: Optional[int] = 1024,
                imaging_cellsize: Optional[float] = 0.0001,
                niter: Optional[int] = 50000,
                mgain: Optional[float] = 0.8,
                auto_threshold: Optional[int] = 3
                ):
        self.imaging_npixel = imaging_npixel
        self.imaging_cellsize = imaging_cellsize
        self.niter = niter
        self.mgain = mgain
        self.auto_threshold = auto_threshold

    @override
    def create_dirty_image(
        self,
        ms_paths: list[str],
        /,
        *,
        output_fits_path: str = None,
    ):
        
        fits_name = os.path.join(output_fits_path, os.path.basename(ms_paths[0].split(".")[0] + "_dirty"))
        ms_paths_str = " ".join(str(ms_path) for ms_path in ms_paths)
        command = _get_command_prefix() + (
            f"{_WSCLEAN_BINARY} "
            f"-name {fits_name} "
            f"-size {self.imaging_npixel} {self.imaging_npixel} "
            #f"-scale {math.degrees(self.imaging_cellsize)}deg "
            f"-scale {self.imaging_cellsize}asec "
            +"-weight natural "
            +"-v "
            +"-pol I "
            #+"-gridder idg -grid-with-beam "
            + ms_paths_str
        )
        print(f"WSClean command: [{command}]")
        completed_process = subprocess.run(
            command,
            shell=True,
            capture_output=True,
            text=True,
        )
        if completed_process.returncode != 0:
            print("STDOUT:")
            print(completed_process.stdout)

            print("STDERR:")
            print(completed_process.stderr)

        completed_process.check_returncode()
        print(f"WSClean output:\n[{completed_process.stdout}]")


class WscleanImageCleaner():
    """Image cleaner based on the WSClean library.

    WSClean is integrated by calling the wsclean command line tool.
    The parameters in the config (WscleanImageCleanerConfig) attribute
    are passed to wsclean.
    Use the create_image_custom_command function if you need to set params
    not available in WscleanImageCleanerConfig.
    Parameters in the config that are explicitly set to None will not be passed to the
    command line tool, which will then resort to its own default values.

    Attributes:
        config (WscleanImageCleanerConfig): Config containing parameters for
            WSClean image cleaning.

    """

    TMP_PREFIX_CLEANED = "WSClean-cleaned-"
    TMP_PURPOSE_CLEANED = "Disk cache for WSClean cleaned images"

    OUTPUT_FITS_CLEANED = "wsclean-image.fits"

    def __init__(self, imaging_npixel: Optional[int] = 1024,
                    imaging_cellsize: Optional[float] = 0.0001,
                    niter: Optional[int] = 50000,
                    mgain: Optional[float] = 0.8,
                    auto_threshold: Optional[int] = 3
                    ):
            self.imaging_npixel = imaging_npixel
            self.imaging_cellsize = imaging_cellsize
            self.niter = niter
            self.mgain = mgain
            self.auto_threshold = auto_threshold
    @override
    def create_cleaned_image(
        self,
        ms_paths: list[str],
        /,
        *,
        output_fits_path: str = None,
    ):  

        fits_name = os.path.join(output_fits_path, os.path.basename(ms_paths[0].split(".")[0] + "_cleaned"))
        ms_paths_str = " ".join(str(ms_path) for ms_path in ms_paths)
        command = _get_command_prefix() + (
            f"{_WSCLEAN_BINARY} "
            + f"-name {fits_name} "
            + f"-size {self.imaging_npixel} {self.imaging_npixel} "
            + f"-scale {math.degrees(self.imaging_cellsize)}deg "
            + (f"-niter {self.niter} " if self.niter is not None else "")
            + (f"-mgain {self.mgain} " if self.mgain is not None else "")
            + "-multiscale "
            + "-pol I "
            + "-v "
            + (
                f"-auto-threshold {self.auto_threshold} "
                if self.auto_threshold is not None
                else ""
            )
            + ms_paths_str
        )
        print(f"WSClean command: [{command}]")
        completed_process = subprocess.run(
            command,
            shell=True,
            capture_output=True,
            text=True,
            # Raises exception on return code != 0
            check=True,
        )

        print("STDOUT:")
        print(completed_process.stdout)

        print("STDERR:")
        print(completed_process.stderr)

        completed_process.check_returncode()


        print(f"WSClean output:\n[{completed_process.stdout}]")
