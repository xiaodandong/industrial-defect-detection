from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .profile import CalibrationProfile


def _check_resolution(image: np.ndarray, profile: CalibrationProfile) -> None:
    image_size = (image.shape[1], image.shape[0])
    if image_size != profile.resolution:
        raise ValueError(
            f"Image resolution {image_size} != profile resolution "
            f"{profile.resolution}"
        )


def undistort_image(
    image: np.ndarray,
    profile: CalibrationProfile,
) -> np.ndarray:
    _check_resolution(image, profile)
    return cv2.undistort(
        image,
        profile.camera_matrix,
        profile.distortion_coefficients,
    )


def create_rectification_maps(
    profile: CalibrationProfile,
) -> tuple[np.ndarray, np.ndarray]:
    width, height = profile.resolution
    return cv2.initUndistortRectifyMap(
        profile.camera_matrix,
        profile.distortion_coefficients,
        None,
        profile.camera_matrix,
        (width, height),
        cv2.CV_32FC1,
    )


def undistort_file(
    input_path: str | Path,
    output_path: str | Path,
    profile: CalibrationProfile,
) -> None:
    image = cv2.imread(str(input_path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Unable to read image: {input_path}")
    rectified = undistort_image(image, profile)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output), rectified):
        raise OSError(f"Unable to write image: {output}")
