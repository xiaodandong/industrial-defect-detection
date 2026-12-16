from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .patterns.base import DetectionResult


def save_detection_preview(
    image: np.ndarray,
    result: DetectionResult,
    output_path: str | Path,
    charuco_corners: np.ndarray | None = None,
    charuco_ids: np.ndarray | None = None,
) -> None:
    preview = image.copy()
    if charuco_corners is not None and charuco_ids is not None:
        cv2.aruco.drawDetectedCornersCharuco(
            preview,
            charuco_corners,
            charuco_ids,
        )
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output), preview):
        raise OSError(f"Unable to write preview: {output}")
