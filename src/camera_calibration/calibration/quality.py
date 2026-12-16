from __future__ import annotations

from dataclasses import dataclass

from ..config import CameraCalibrationConfig
from .calibrator import CalibrationFrameError


@dataclass(frozen=True)
class QualityResult:
    passed: bool
    reasons: tuple[str, ...]


def evaluate_quality(
    config: CameraCalibrationConfig,
    input_count: int,
    valid_count: int,
    rms_error_px: float,
    frame_errors: list[CalibrationFrameError],
) -> QualityResult:
    reasons: list[str] = []
    valid_ratio = valid_count / input_count if input_count else 0.0

    if valid_count < config.detection.min_valid_images:
        reasons.append(
            f"valid images {valid_count} < "
            f"{config.detection.min_valid_images}"
        )
    if valid_ratio < config.detection.min_valid_ratio:
        reasons.append(
            f"valid ratio {valid_ratio:.3f} < "
            f"{config.detection.min_valid_ratio:.3f}"
        )
    if rms_error_px > config.quality.max_rms_error_px:
        reasons.append(
            f"RMS error {rms_error_px:.3f}px > "
            f"{config.quality.max_rms_error_px:.3f}px"
        )

    if frame_errors:
        max_frame_error = max(frame.max_error_px for frame in frame_errors)
        if max_frame_error > config.quality.max_frame_error_px:
            reasons.append(
                f"max frame error {max_frame_error:.3f}px > "
                f"{config.quality.max_frame_error_px:.3f}px"
            )

    return QualityResult(passed=not reasons, reasons=tuple(reasons))
