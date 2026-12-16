from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .calibration.calibrator import CalibrationRun
from .config import CameraCalibrationConfig


class ProfileError(RuntimeError):
    pass


@dataclass(frozen=True)
class CalibrationProfile:
    schema_version: str
    camera_id: str
    resolution: tuple[int, int]
    camera_model: str
    distortion_model: str
    camera_matrix: np.ndarray
    distortion_coefficients: np.ndarray
    rms_error_px: float
    valid_image_count: int
    pattern: dict[str, Any]
    quality: dict[str, Any]
    opencv_version: str
    created_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "camera_id": self.camera_id,
            "resolution": list(self.resolution),
            "camera_model": self.camera_model,
            "distortion_model": self.distortion_model,
            "camera_matrix": self.camera_matrix.tolist(),
            "distortion_coefficients": self.distortion_coefficients.tolist(),
            "reprojection_error": {
                "rms_px": self.rms_error_px,
            },
            "valid_image_count": self.valid_image_count,
            "pattern": self.pattern,
            "quality": self.quality,
            "opencv_version": self.opencv_version,
            "created_at": self.created_at,
        }


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(path.suffix + ".tmp")
    temp_path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    temp_path.replace(path)


def _run_report(run: CalibrationRun) -> dict[str, Any]:
    result = run.result
    frame_errors = [] if result is None else [
        {
            "image_path": frame.image_path,
            "corner_count": frame.corner_count,
            "rms_error_px": frame.rms_error_px,
            "mean_error_px": frame.mean_error_px,
            "max_error_px": frame.max_error_px,
        }
        for frame in result.frame_errors
    ]
    return {
        "camera_id": run.config.camera_id,
        "input_count": run.input_count,
        "valid_image_count": (
            0 if result is None else len(result.frame_errors)
        ),
        "quality_passed": run.quality.passed,
        "quality_reasons": list(run.quality.reasons),
        "frame_errors": frame_errors,
        "rejected_frames": [
            {"image_path": frame.image_path, "reason": frame.reason}
            for frame in run.rejected_frames
        ],
    }


def save_calibration_report(output_dir: str | Path, run: CalibrationRun) -> Path:
    report_path = Path(output_dir) / "report.json"
    _write_json(report_path, _run_report(run))
    return report_path


def save_profile(
    output_dir: str | Path,
    config: CameraCalibrationConfig,
    run: CalibrationRun,
) -> tuple[Path, Path]:
    if run.result is None:
        raise ProfileError("Cannot save a profile without a calibration result")
    if not run.quality.passed:
        raise ProfileError(
            "Cannot save a profile that failed quality checks: "
            + "; ".join(run.quality.reasons)
        )

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    existing_versions = [
        int(path.stem[1:])
        for path in output_path.glob("v*.json")
        if path.stem[1:].isdigit()
    ]
    version = max(existing_versions, default=0) + 1

    profile = CalibrationProfile(
        schema_version="1.0",
        camera_id=config.camera_id,
        resolution=config.resolution,
        camera_model=config.calibration.camera_model,
        distortion_model=config.calibration.distortion_model,
        camera_matrix=run.result.camera_matrix,
        distortion_coefficients=run.result.distortion_coefficients,
        rms_error_px=run.result.rms_error_px,
        valid_image_count=len(run.result.frame_errors),
        pattern=config.pattern.to_dict(),
        quality={
            "min_valid_images": config.detection.min_valid_images,
            "min_valid_ratio": config.detection.min_valid_ratio,
            "max_rms_error_px": config.quality.max_rms_error_px,
            "max_frame_error_px": config.quality.max_frame_error_px,
        },
        opencv_version=cv2.__version__,
        created_at=datetime.now(timezone.utc).isoformat(),
    )

    profile_data = profile.to_dict()
    version_path = output_path / f"v{version:03d}.json"
    active_path = output_path / "active.json"
    _write_json(version_path, profile_data)
    _write_json(active_path, profile_data)
    save_calibration_report(output_path, run)
    return version_path, active_path


def load_profile(path: str | Path) -> CalibrationProfile:
    profile_path = Path(path)
    try:
        data = json.loads(profile_path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ProfileError(f"Unable to read profile {profile_path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise ProfileError(f"Invalid JSON in profile {profile_path}: {exc}") from exc

    try:
        camera_matrix = np.asarray(data["camera_matrix"], dtype=np.float64)
        distortion = np.asarray(
            data["distortion_coefficients"],
            dtype=np.float64,
        ).reshape(-1)
        resolution = tuple(int(v) for v in data["resolution"])
        rms_error = float(data["reprojection_error"]["rms_px"])
        valid_count = int(data["valid_image_count"])
        pattern = data["pattern"]
        quality = data["quality"]
        profile = CalibrationProfile(
            schema_version=str(data["schema_version"]),
            camera_id=str(data["camera_id"]),
            resolution=resolution,
            camera_model=str(data["camera_model"]),
            distortion_model=str(data["distortion_model"]),
            camera_matrix=camera_matrix,
            distortion_coefficients=distortion,
            rms_error_px=rms_error,
            valid_image_count=valid_count,
            pattern=pattern,
            quality=quality,
            opencv_version=str(data["opencv_version"]),
            created_at=str(data["created_at"]),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ProfileError(f"Invalid calibration profile: {exc}") from exc

    if camera_matrix.shape != (3, 3):
        raise ProfileError("Camera matrix must have shape (3, 3)")
    if len(resolution) != 2 or resolution[0] <= 0 or resolution[1] <= 0:
        raise ProfileError("Profile resolution is invalid")
    if distortion.size == 0:
        raise ProfileError("Distortion coefficients are empty")
    if not isinstance(pattern, dict) or not isinstance(quality, dict):
        raise ProfileError("Profile pattern and quality must be objects")
    return profile
