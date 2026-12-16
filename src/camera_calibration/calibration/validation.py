from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from ..config import PatternConfig
from ..patterns.charuco import CharucoAdapter
from ..profile import load_profile


@dataclass(frozen=True)
class ValidationFrame:
    image_path: str
    corner_count: int
    rms_error_px: float
    max_error_px: float


@dataclass(frozen=True)
class ValidationReport:
    profile_path: str
    valid_count: int
    rejected_count: int
    rms_error_px: float
    max_error_px: float
    passed: bool
    reasons: tuple[str, ...]
    frames: tuple[ValidationFrame, ...]


def _point_error(
    object_points: np.ndarray,
    image_points: np.ndarray,
    camera_matrix: np.ndarray,
    distortion: np.ndarray,
) -> tuple[float, float]:
    success, rvec, tvec = cv2.solvePnP(
        object_points,
        image_points,
        camera_matrix,
        distortion,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not success:
        raise RuntimeError("solvePnP failed")
    projected, _ = cv2.projectPoints(
        object_points,
        rvec,
        tvec,
        camera_matrix,
        distortion,
    )
    distances = np.linalg.norm(
        projected.reshape(-1, 2) - image_points.reshape(-1, 2),
        axis=1,
    )
    return (
        float(np.sqrt(np.mean(distances**2))),
        float(np.max(distances)),
    )


def validate_profile(
    profile_path: str | Path,
    validation_dir: str | Path,
) -> ValidationReport:
    profile = load_profile(profile_path)
    pattern = PatternConfig.from_dict(profile.pattern)
    adapter = CharucoAdapter(pattern)
    image_paths = sorted(
        path
        for path in Path(validation_dir).iterdir()
        if path.is_file() and path.suffix.lower() in {
            ".jpg",
            ".jpeg",
            ".png",
            ".bmp",
            ".tif",
            ".tiff",
        }
    )

    frames: list[ValidationFrame] = []
    rejected_count = 0
    for path in image_paths:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            rejected_count += 1
            continue
        if (image.shape[1], image.shape[0]) != profile.resolution:
            rejected_count += 1
            continue
        try:
            detection = adapter.detect(image)
            rms, max_error = _point_error(
                detection.object_points,
                detection.image_points,
                profile.camera_matrix,
                profile.distortion_coefficients,
            )
        except (RuntimeError, cv2.error):
            rejected_count += 1
            continue
        frames.append(
            ValidationFrame(
                image_path=str(path),
                corner_count=detection.corner_count,
                rms_error_px=rms,
                max_error_px=max_error,
            )
        )

    if frames:
        rms_error = float(np.sqrt(np.mean([
            frame.rms_error_px**2 for frame in frames
        ])))
        max_error = max(frame.max_error_px for frame in frames)
    else:
        rms_error = float("inf")
        max_error = float("inf")

    reasons: list[str] = []
    min_valid = int(profile.quality.get("min_valid_images", 0))
    max_rms = float(profile.quality.get("max_rms_error_px", float("inf")))
    max_frame = float(profile.quality.get("max_frame_error_px", float("inf")))
    if len(frames) < min_valid:
        reasons.append(f"valid images {len(frames)} < {min_valid}")
    if rms_error > max_rms:
        reasons.append(f"RMS error {rms_error:.3f}px > {max_rms:.3f}px")
    if max_error > max_frame:
        reasons.append(f"max error {max_error:.3f}px > {max_frame:.3f}px")

    return ValidationReport(
        profile_path=str(profile_path),
        valid_count=len(frames),
        rejected_count=rejected_count,
        rms_error_px=rms_error,
        max_error_px=max_error,
        passed=not reasons,
        reasons=tuple(reasons),
        frames=tuple(frames),
    )
