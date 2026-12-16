"""Single-view planar metrology calibration (homography based).

This module estimates the plane-to-image homography from a ChArUco target
viewed in one image. It is meant for fixed camera/plane 2-D measurements and
does NOT estimate camera intrinsics or lens distortion.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .config import PatternConfig

PLANAR_LIMITATIONS = (
    "Single-view planar calibration: valid only for points on the calibration board plane.",
    "Camera intrinsics and lens distortion are not calibrated.",
    "Camera pose, lens, focus, zoom and image resolution must remain unchanged.",
    "Height differences between the product surface and the board plane cause scale/parallax errors.",
)


class PlanarCalibrationError(RuntimeError):
    pass


@dataclass(frozen=True)
class PlanarDetection:
    corner_ids: np.ndarray
    object_points_mm: np.ndarray
    image_points: np.ndarray
    marker_count: int

    @property
    def corner_count(self) -> int:
        return int(self.image_points.shape[0])


@dataclass(frozen=True)
class PlanarCalibration:
    schema_version: str
    calibration_type: str
    camera_id: str | None
    source_image: str | None
    resolution: tuple[int, int]
    pattern: dict[str, Any]
    board_bounds_mm: tuple[float, float, float, float]
    board_to_image_matrix: np.ndarray
    image_to_board_matrix: np.ndarray
    px_per_mm_center: float
    mm_per_px_center: float
    px_per_mm_x: float
    px_per_mm_y: float
    corner_count: int
    marker_count: int
    quality: dict[str, Any]
    opencv_version: str
    created_at: str
    camera_intrinsics_calibrated: bool = False
    limitations: tuple[str, ...] = PLANAR_LIMITATIONS

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "calibration_type": self.calibration_type,
            "camera_id": self.camera_id,
            "source_image": self.source_image,
            "resolution": list(self.resolution),
            "pattern": self.pattern,
            "board_bounds_mm": list(self.board_bounds_mm),
            "board_to_image_matrix": self.board_to_image_matrix.tolist(),
            "image_to_board_matrix": self.image_to_board_matrix.tolist(),
            "px_per_mm_center": self.px_per_mm_center,
            "mm_per_px_center": self.mm_per_px_center,
            "px_per_mm_x": self.px_per_mm_x,
            "px_per_mm_y": self.px_per_mm_y,
            "corner_count": self.corner_count,
            "marker_count": self.marker_count,
            "quality": self.quality,
            "opencv_version": self.opencv_version,
            "created_at": self.created_at,
            "camera_intrinsics_calibrated": self.camera_intrinsics_calibrated,
            "limitations": list(self.limitations),
        }


@dataclass(frozen=True)
class RectificationTransform:
    matrix: np.ndarray
    output_size: tuple[int, int]
    bounds_mm: tuple[float, float, float, float]
    px_per_mm: float


def _build_charuco_board(pattern: PatternConfig) -> cv2.aruco.CharucoBoard:
    dictionary_id = getattr(cv2.aruco, pattern.dictionary, None)
    if dictionary_id is None:
        raise PlanarCalibrationError(f"Unknown ArUco dictionary: {pattern.dictionary}")
    dictionary = cv2.aruco.getPredefinedDictionary(dictionary_id)
    board = cv2.aruco.CharucoBoard(
        pattern.squares,
        pattern.square_length_mm / 1000.0,
        pattern.marker_length_mm / 1000.0,
        dictionary,
    )
    board.setLegacyPattern(pattern.legacy_pattern)
    return board


def detect_charuco_points(
    image: np.ndarray,
    pattern: PatternConfig,
    use_clahe: bool = True,
    clip_limit: float = 3.0,
    tile_grid_size: tuple[int, int] = (16, 16),
) -> PlanarDetection:
    if image is None or image.size == 0:
        raise PlanarCalibrationError("Image is empty")
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    elif image.ndim == 2:
        gray = image
    else:
        raise PlanarCalibrationError("Image must be grayscale or BGR")

    if use_clahe:
        clahe = cv2.createCLAHE(
            clipLimit=float(clip_limit),
            tileGridSize=tuple(int(v) for v in tile_grid_size),
        )
        gray = clahe.apply(gray)

    board = _build_charuco_board(pattern)
    detector = cv2.aruco.CharucoDetector(board)
    try:
        charuco_corners, charuco_ids, _, marker_ids = detector.detectBoard(gray)
    except cv2.error as exc:
        raise PlanarCalibrationError(f"ChArUco detection failed: {exc}") from exc

    if charuco_corners is None or charuco_ids is None:
        raise PlanarCalibrationError("No ChArUco corners detected")

    corner_ids = np.asarray(charuco_ids, dtype=np.int32).reshape(-1)
    corners = np.asarray(charuco_corners, dtype=np.float32).reshape(-1, 2)
    if corners.shape[0] < 4:
        raise PlanarCalibrationError(
            f"Too few ChArUco corners detected: {corners.shape[0]}"
        )
    if board.checkCharucoCornersCollinear(corner_ids):
        raise PlanarCalibrationError("Detected ChArUco corners are collinear")

    try:
        object_points, image_points = board.matchImagePoints(corners, corner_ids)
    except cv2.error as exc:
        raise PlanarCalibrationError(f"Unable to match ChArUco points: {exc}") from exc

    object_points = np.asarray(object_points, dtype=np.float64).reshape(-1, 3)
    image_points = np.asarray(image_points, dtype=np.float64).reshape(-1, 2)
    if object_points.shape[0] != image_points.shape[0]:
        raise PlanarCalibrationError(
            "Matched object and image point counts do not match"
        )
    if object_points.shape[0] != corner_ids.shape[0]:
        raise PlanarCalibrationError(
            "Matched point count does not match detected corner count"
        )

    # CharucoBoard object points are in metres; the calibration profile uses mm.
    object_points_mm = object_points[:, :2] * 1000.0
    marker_count = 0 if marker_ids is None else int(np.asarray(marker_ids).size)
    return PlanarDetection(
        corner_ids=corner_ids,
        object_points_mm=object_points_mm,
        image_points=image_points,
        marker_count=marker_count,
    )


def _transform_points(points_mm: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    pts = np.asarray(points_mm, dtype=np.float64).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, matrix).reshape(-1, 2)


def compute_planar_calibration(
    detection: PlanarDetection,
    pattern: PatternConfig,
    image_size: tuple[int, int],
    source_image: str | Path | None = None,
    camera_id: str | None = None,
    ransac_reproj_threshold_px: float = 3.0,
) -> PlanarCalibration:
    src = np.asarray(detection.object_points_mm, dtype=np.float64).reshape(-1, 2)
    dst = np.asarray(detection.image_points, dtype=np.float64).reshape(-1, 2)
    if src.shape[0] < 4:
        raise PlanarCalibrationError("At least 4 point correspondences are required")

    try:
        initial_h, mask = cv2.findHomography(
            src,
            dst,
            cv2.RANSAC,
            float(ransac_reproj_threshold_px),
        )
    except cv2.error as exc:
        raise PlanarCalibrationError(f"Homography estimation failed: {exc}") from exc
    if initial_h is None or mask is None:
        raise PlanarCalibrationError("Homography estimation returned no result")

    inliers = mask.ravel().astype(bool)
    if int(inliers.sum()) < 4:
        raise PlanarCalibrationError(
            f"Not enough homography inliers: {int(inliers.sum())}"
        )
    try:
        homography, _ = cv2.findHomography(src[inliers], dst[inliers], 0)
    except cv2.error as exc:
        raise PlanarCalibrationError(f"Homography refit failed: {exc}") from exc
    if homography is None or abs(float(homography[2, 2])) < 1e-12:
        raise PlanarCalibrationError("Homography refit returned an invalid matrix")

    homography = homography / homography[2, 2]
    try:
        inverse = np.linalg.inv(homography)
    except np.linalg.LinAlgError as exc:
        raise PlanarCalibrationError("Homography matrix is not invertible") from exc
    inverse = inverse / inverse[2, 2]

    projected = _transform_points(src, homography)
    errors = np.linalg.norm(projected - dst, axis=1)
    inlier_errors = errors[inliers]

    board_width_mm = float(pattern.squares[0] * pattern.square_length_mm)
    board_height_mm = float(pattern.squares[1] * pattern.square_length_mm)
    bounds = (0.0, 0.0, board_width_mm, board_height_mm)
    center = np.array(
        [[(bounds[0] + bounds[2]) / 2.0, (bounds[1] + bounds[3]) / 2.0]],
        dtype=np.float64,
    )
    center_px = _transform_points(center, homography)[0]
    step_x_px = _transform_points(center + np.array([[1.0, 0.0]]), homography)[0]
    step_y_px = _transform_points(center + np.array([[0.0, 1.0]]), homography)[0]
    px_per_mm_x = float(np.linalg.norm(step_x_px - center_px))
    px_per_mm_y = float(np.linalg.norm(step_y_px - center_px))
    px_per_mm_center = float(np.sqrt(px_per_mm_x * px_per_mm_y))
    if px_per_mm_center <= 0:
        raise PlanarCalibrationError("Invalid image scale from homography")
    mm_per_px_center = 1.0 / px_per_mm_center

    rms_px = float(np.sqrt(np.mean(errors**2)))
    mean_px = float(np.mean(errors))
    p99_px = float(np.percentile(errors, 99.0))
    max_px = float(errors.max())
    quality = {
        "ransac_threshold_px": float(ransac_reproj_threshold_px),
        "inlier_count": int(inliers.sum()),
        "inlier_ratio": float(inliers.mean()),
        "inlier_rms_error_px": float(np.sqrt(np.mean(inlier_errors**2))),
        "inlier_max_error_px": float(inlier_errors.max()),
        "rms_error_px": rms_px,
        "mean_error_px": mean_px,
        "p99_error_px": p99_px,
        "max_error_px": max_px,
        "rms_error_mm_at_center_scale": rms_px * mm_per_px_center,
        "mean_error_mm_at_center_scale": mean_px * mm_per_px_center,
        "p99_error_mm_at_center_scale": p99_px * mm_per_px_center,
        "max_error_mm_at_center_scale": max_px * mm_per_px_center,
    }

    return PlanarCalibration(
        schema_version="1.0",
        calibration_type="planar_homography",
        camera_id=camera_id,
        source_image=None if source_image is None else str(source_image),
        resolution=(int(image_size[0]), int(image_size[1])),
        pattern=pattern.to_dict(),
        board_bounds_mm=bounds,
        board_to_image_matrix=homography,
        image_to_board_matrix=inverse,
        px_per_mm_center=px_per_mm_center,
        mm_per_px_center=mm_per_px_center,
        px_per_mm_x=px_per_mm_x,
        px_per_mm_y=px_per_mm_y,
        corner_count=int(src.shape[0]),
        marker_count=int(detection.marker_count),
        quality=quality,
        opencv_version=cv2.__version__,
        created_at=datetime.now(timezone.utc).isoformat(),
        camera_intrinsics_calibrated=False,
    )


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(
        json.dumps(data, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    temp.replace(path)


def save_planar_calibration(path: str | Path, calibration: PlanarCalibration) -> Path:
    output = Path(path)
    _write_json(output, calibration.to_dict())
    return output


def load_planar_calibration(path: str | Path) -> PlanarCalibration:
    profile_path = Path(path)
    try:
        data = json.loads(profile_path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise PlanarCalibrationError(
            f"Unable to read planar calibration {profile_path}: {exc}"
        ) from exc
    except json.JSONDecodeError as exc:
        raise PlanarCalibrationError(
            f"Invalid JSON in planar calibration {profile_path}: {exc}"
        ) from exc
    if not isinstance(data, dict):
        raise PlanarCalibrationError("Planar calibration root must be an object")

    try:
        if data.get("calibration_type") != "planar_homography":
            raise PlanarCalibrationError(
                "Only planar_homography calibration_type is supported"
            )
        board_to_image = np.asarray(
            data["board_to_image_matrix"], dtype=np.float64
        )
        image_to_board = np.asarray(
            data["image_to_board_matrix"], dtype=np.float64
        )
        resolution = tuple(int(v) for v in data["resolution"])
        bounds = tuple(float(v) for v in data["board_bounds_mm"])
        limitations = tuple(str(v) for v in data.get("limitations", []))
        calibration = PlanarCalibration(
            schema_version=str(data["schema_version"]),
            calibration_type=str(data["calibration_type"]),
            camera_id=data.get("camera_id"),
            source_image=data.get("source_image"),
            resolution=resolution,
            pattern=data["pattern"],
            board_bounds_mm=bounds,
            board_to_image_matrix=board_to_image,
            image_to_board_matrix=image_to_board,
            px_per_mm_center=float(data["px_per_mm_center"]),
            mm_per_px_center=float(data["mm_per_px_center"]),
            px_per_mm_x=float(data["px_per_mm_x"]),
            px_per_mm_y=float(data["px_per_mm_y"]),
            corner_count=int(data["corner_count"]),
            marker_count=int(data["marker_count"]),
            quality=data["quality"],
            opencv_version=str(data["opencv_version"]),
            created_at=str(data["created_at"]),
            camera_intrinsics_calibrated=bool(
                data.get("camera_intrinsics_calibrated", False)
            ),
            limitations=limitations,
        )
    except PlanarCalibrationError:
        raise
    except (KeyError, TypeError, ValueError) as exc:
        raise PlanarCalibrationError(f"Invalid planar calibration: {exc}") from exc

    if board_to_image.shape != (3, 3) or image_to_board.shape != (3, 3):
        raise PlanarCalibrationError("Homography matrices must have shape (3, 3)")
    if not np.all(np.isfinite(board_to_image)) or not np.all(
        np.isfinite(image_to_board)
    ):
        raise PlanarCalibrationError("Homography matrices must contain finite values")
    if len(resolution) != 2 or resolution[0] <= 0 or resolution[1] <= 0:
        raise PlanarCalibrationError("Planar calibration resolution is invalid")
    if len(bounds) != 4 or bounds[2] <= bounds[0] or bounds[3] <= bounds[1]:
        raise PlanarCalibrationError("Planar calibration board bounds are invalid")
    if not isinstance(calibration.pattern, dict) or not isinstance(
        calibration.quality, dict
    ):
        raise PlanarCalibrationError("Planar calibration pattern/quality must be objects")
    return calibration


def compute_rectification_matrix(
    calibration: PlanarCalibration,
    px_per_mm: float = 10.0,
    margin_mm: float = 0.0,
    output_bounds_mm: tuple[float, float, float, float] | None = None,
    output_size: tuple[int, int] | None = None,
) -> RectificationTransform:
    if px_per_mm <= 0:
        raise PlanarCalibrationError("px_per_mm must be positive")
    if margin_mm < 0:
        raise PlanarCalibrationError("margin_mm must be non-negative")

    if output_size is not None:
        if output_bounds_mm is not None:
            raise PlanarCalibrationError(
                "Specify either output_size or output_bounds_mm, not both"
            )
        width, height = int(output_size[0]), int(output_size[1])
        if width <= 0 or height <= 0:
            raise PlanarCalibrationError("output_size must be positive")
        bx0, by0, bx1, by1 = calibration.board_bounds_mm
        center_x = (bx0 + bx1) / 2.0
        center_y = (by0 + by1) / 2.0
        extent_x = width / px_per_mm
        extent_y = height / px_per_mm
        bounds = (
            float(center_x - extent_x / 2.0),
            float(center_y - extent_y / 2.0),
            float(center_x + extent_x / 2.0),
            float(center_y + extent_y / 2.0),
        )
    elif output_bounds_mm is None:
        xmin, ymin, xmax, ymax = calibration.board_bounds_mm
        bounds = (
            float(xmin - margin_mm),
            float(ymin - margin_mm),
            float(xmax + margin_mm),
            float(ymax + margin_mm),
        )
        width = int(round((bounds[2] - bounds[0]) * px_per_mm))
        height = int(round((bounds[3] - bounds[1]) * px_per_mm))
    else:
        if len(output_bounds_mm) != 4:
            raise PlanarCalibrationError(
                "output_bounds_mm must be (xmin, ymin, xmax, ymax)"
            )
        bounds = tuple(float(v) for v in output_bounds_mm)
        if bounds[2] <= bounds[0] or bounds[3] <= bounds[1]:
            raise PlanarCalibrationError("output_bounds_mm has an invalid extent")
        width = int(round((bounds[2] - bounds[0]) * px_per_mm))
        height = int(round((bounds[3] - bounds[1]) * px_per_mm))

    if width <= 0 or height <= 0:
        raise PlanarCalibrationError("Rectified output size is invalid")

    scale = np.array(
        [
            [px_per_mm, 0.0, -bounds[0] * px_per_mm],
            [0.0, px_per_mm, -bounds[1] * px_per_mm],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    matrix = scale @ calibration.image_to_board_matrix
    matrix = matrix / matrix[2, 2]
    return RectificationTransform(
        matrix=matrix,
        output_size=(width, height),
        bounds_mm=bounds,
        px_per_mm=float(px_per_mm),
    )


def rectify_image(
    image: np.ndarray,
    calibration: PlanarCalibration,
    px_per_mm: float = 10.0,
    margin_mm: float = 0.0,
    output_bounds_mm: tuple[float, float, float, float] | None = None,
    output_size: tuple[int, int] | None = None,
    border_value: tuple[int, int, int] = (255, 255, 255),
) -> tuple[np.ndarray, RectificationTransform]:
    if image is None or image.size == 0:
        raise PlanarCalibrationError("Image is empty")
    image_size = (int(image.shape[1]), int(image.shape[0]))
    if image_size != calibration.resolution:
        raise PlanarCalibrationError(
            f"Image resolution {image_size} != calibration resolution "
            f"{calibration.resolution}"
        )
    transform = compute_rectification_matrix(
        calibration,
        px_per_mm=px_per_mm,
        margin_mm=margin_mm,
        output_bounds_mm=output_bounds_mm,
        output_size=output_size,
    )
    rectified = cv2.warpPerspective(
        image,
        transform.matrix,
        transform.output_size,
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border_value,
    )
    return rectified, transform


def image_pixels_to_board_mm(
    calibration: PlanarCalibration,
    points_px: np.ndarray,
) -> np.ndarray:
    return _transform_points(points_px, calibration.image_to_board_matrix)


def board_mm_to_image_pixels(
    calibration: PlanarCalibration,
    points_mm: np.ndarray,
) -> np.ndarray:
    return _transform_points(points_mm, calibration.board_to_image_matrix)


def rectified_pixels_to_board_mm(
    transform: RectificationTransform,
    points_uv: np.ndarray,
) -> np.ndarray:
    pts = np.asarray(points_uv, dtype=np.float64).reshape(-1, 2)
    result = np.empty_like(pts)
    result[:, 0] = pts[:, 0] / transform.px_per_mm + transform.bounds_mm[0]
    result[:, 1] = pts[:, 1] / transform.px_per_mm + transform.bounds_mm[1]
    return result
