from __future__ import annotations

import cv2
import numpy as np

from ..config import PatternConfig
from .base import DetectionError, DetectionResult, PatternAdapter


class CharucoAdapter(PatternAdapter):
    def __init__(self, config: PatternConfig) -> None:
        if config.kind != "charuco":
            raise ValueError("CharucoAdapter requires a charuco pattern")

        dictionary_id = getattr(cv2.aruco, config.dictionary, None)
        if dictionary_id is None:
            raise ValueError(f"Unknown ArUco dictionary: {config.dictionary}")

        dictionary = cv2.aruco.getPredefinedDictionary(dictionary_id)
        square_length = config.square_length_mm / 1000.0
        marker_length = config.marker_length_mm / 1000.0
        self.board = cv2.aruco.CharucoBoard(
            config.squares,
            square_length,
            marker_length,
            dictionary,
        )
        self.board.setLegacyPattern(config.legacy_pattern)
        self.detector = cv2.aruco.CharucoDetector(self.board)
        self.config = config

    @classmethod
    def from_config(cls, config: PatternConfig) -> "CharucoAdapter":
        return cls(config)

    def detect(self, image: np.ndarray) -> DetectionResult:
        if image is None or image.size == 0:
            raise DetectionError("Image is empty")

        if image.ndim == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        elif image.ndim == 2:
            gray = image
        else:
            raise DetectionError("Image must be a grayscale or BGR array")

        try:
            charuco_corners, charuco_ids, _, marker_ids = (
                self.detector.detectBoard(gray)
            )
        except cv2.error as exc:
            raise DetectionError(f"OpenCV ChArUco detection failed: {exc}") from exc

        if charuco_corners is None or charuco_ids is None:
            raise DetectionError("No ChArUco corners detected")

        corner_ids = np.asarray(charuco_ids, dtype=np.int32).reshape(-1)
        corners = np.asarray(charuco_corners, dtype=np.float32).reshape(-1, 2)
        if corners.shape[0] != corner_ids.shape[0]:
            raise DetectionError("Detected corner and ID counts do not match")
        if self.board.checkCharucoCornersCollinear(corner_ids):
            raise DetectionError("Detected ChArUco corners are collinear")

        try:
            object_points, image_points = self.board.matchImagePoints(
                corners,
                corner_ids,
            )
        except cv2.error as exc:
            raise DetectionError(f"Unable to match ChArUco points: {exc}") from exc

        object_points = np.asarray(object_points, dtype=np.float32).reshape(-1, 3)
        image_points = np.asarray(image_points, dtype=np.float32).reshape(-1, 2)
        if object_points.shape[0] != image_points.shape[0]:
            raise DetectionError("Matched object and image point counts do not match")

        marker_count = 0 if marker_ids is None else int(np.asarray(marker_ids).size)
        return DetectionResult(
            object_points=object_points,
            image_points=image_points,
            corner_ids=corner_ids,
            marker_count=marker_count,
        )

    def generate_board_image(self, output_size: tuple[int, int]) -> np.ndarray:
        width, height = output_size
        if width <= 0 or height <= 0:
            raise ValueError("Board output size must be positive")
        return self.board.generateImage((width, height))
