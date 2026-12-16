from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from ..config import CameraCalibrationConfig
from ..patterns.base import DetectionError, DetectionResult, PatternAdapter


class CalibrationError(RuntimeError):
    pass


@dataclass(frozen=True)
class CalibrationFrameError:
    image_path: str
    corner_count: int
    rms_error_px: float
    mean_error_px: float
    max_error_px: float


@dataclass(frozen=True)
class RejectedFrame:
    image_path: str
    reason: str


@dataclass(frozen=True)
class CalibrationResult:
    camera_matrix: np.ndarray
    distortion_coefficients: np.ndarray
    rms_error_px: float
    frame_errors: tuple[CalibrationFrameError, ...]


@dataclass(frozen=True)
class CalibrationRun:
    config: CameraCalibrationConfig
    image_size: tuple[int, int]
    result: CalibrationResult | None
    quality: "QualityResult"
    rejected_frames: tuple[RejectedFrame, ...]
    input_count: int


@dataclass(frozen=True)
class _Frame:
    image_path: str
    detection: DetectionResult


def _point_errors(
    projected: np.ndarray,
    observed: np.ndarray,
) -> tuple[float, float, float]:
    projected = np.asarray(projected, dtype=np.float32).reshape(-1, 2)
    observed = np.asarray(observed, dtype=np.float32).reshape(-1, 2)
    distances = np.linalg.norm(projected - observed, axis=1)
    return (
        float(np.sqrt(np.mean(distances**2))),
        float(np.mean(distances)),
        float(np.max(distances)),
    )


def _calibrate_frames(
    frames: list[_Frame],
    image_size: tuple[int, int],
) -> CalibrationResult:
    object_points = [frame.detection.object_points for frame in frames]
    image_points = [frame.detection.image_points for frame in frames]

    try:
        retval, camera_matrix, distortion, rvecs, tvecs = cv2.calibrateCamera(
            object_points,
            image_points,
            image_size,
            None,
            None,
            criteria=(
                cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
                30,
                1e-7,
            ),
        )
    except cv2.error as exc:
        raise CalibrationError(f"OpenCV camera calibration failed: {exc}") from exc

    frame_errors: list[CalibrationFrameError] = []
    for frame, rvec, tvec in zip(frames, rvecs, tvecs):
        try:
            projected, _ = cv2.projectPoints(
                frame.detection.object_points,
                rvec,
                tvec,
                camera_matrix,
                distortion,
            )
        except cv2.error as exc:
            raise CalibrationError(
                f"Unable to project points for {frame.image_path}: {exc}"
            ) from exc

        rms, mean, max_error = _point_errors(
            projected,
            frame.detection.image_points,
        )
        frame_errors.append(
            CalibrationFrameError(
                image_path=frame.image_path,
                corner_count=frame.detection.corner_count,
                rms_error_px=rms,
                mean_error_px=mean,
                max_error_px=max_error,
            )
        )

    return CalibrationResult(
        camera_matrix=np.asarray(camera_matrix, dtype=np.float64),
        distortion_coefficients=np.asarray(distortion, dtype=np.float64).reshape(-1),
        rms_error_px=float(retval),
        frame_errors=tuple(frame_errors),
    )


def run_calibration(
    config: CameraCalibrationConfig,
    adapter: PatternAdapter,
    image_paths: list[str | Path],
) -> CalibrationRun:
    from .quality import evaluate_quality

    frames: list[_Frame] = []
    rejected: list[RejectedFrame] = []
    image_size = config.resolution

    for path in image_paths:
        image_path = str(path)
        image = cv2.imread(image_path, cv2.IMREAD_COLOR)
        if image is None:
            rejected.append(RejectedFrame(image_path, "Unable to read image"))
            continue

        actual_size = (image.shape[1], image.shape[0])
        if actual_size != image_size:
            rejected.append(
                RejectedFrame(
                    image_path,
                    f"Resolution {actual_size} != configured {image_size}",
                )
            )
            continue

        try:
            detection = adapter.detect(image)
        except DetectionError as exc:
            rejected.append(RejectedFrame(image_path, str(exc)))
            continue

        if detection.corner_count < config.detection.min_charuco_corners:
            rejected.append(
                RejectedFrame(
                    image_path,
                    f"Corner count {detection.corner_count} < "
                    f"{config.detection.min_charuco_corners}",
                )
            )
            continue

        frames.append(_Frame(image_path, detection))

    if len(frames) < 3:
        quality = evaluate_quality(
            config,
            len(image_paths),
            len(frames),
            float("inf"),
            [],
        )
        return CalibrationRun(
            config=config,
            image_size=image_size,
            result=None,
            quality=quality,
            rejected_frames=tuple(rejected),
            input_count=len(image_paths),
        )

    result = _calibrate_frames(frames, image_size)
    quality = evaluate_quality(
        config,
        len(image_paths),
        len(frames),
        result.rms_error_px,
        list(result.frame_errors),
    )
    return CalibrationRun(
        config=config,
        image_size=image_size,
        result=result,
        quality=quality,
        rejected_frames=tuple(rejected),
        input_count=len(image_paths),
    )
