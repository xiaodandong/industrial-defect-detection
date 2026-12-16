from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


class ConfigError(ValueError):
    pass


@dataclass(frozen=True)
class PatternConfig:
    kind: str
    dictionary: str
    squares: tuple[int, int]
    square_length_mm: float
    marker_length_mm: float
    legacy_pattern: bool = False

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PatternConfig":
        try:
            kind = str(data["kind"]).lower()
            dictionary = str(data["dictionary"])
            squares = tuple(int(v) for v in data["squares"])
            square_length_mm = float(data["square_length_mm"])
            marker_length_mm = float(data["marker_length_mm"])
            legacy_pattern = bool(data.get("legacy_pattern", False))
        except (KeyError, TypeError, ValueError) as exc:
            raise ConfigError(f"Invalid pattern configuration: {exc}") from exc

        if kind != "charuco":
            raise ConfigError(f"Unsupported pattern kind: {kind}")
        if len(squares) != 2 or squares[0] < 2 or squares[1] < 2:
            raise ConfigError("Pattern squares must contain two values >= 2")
        if square_length_mm <= 0 or marker_length_mm <= 0:
            raise ConfigError("Pattern lengths must be positive")
        if marker_length_mm >= square_length_mm:
            raise ConfigError("Marker length must be smaller than square length")

        return cls(
            kind=kind,
            dictionary=dictionary,
            squares=squares,
            square_length_mm=square_length_mm,
            marker_length_mm=marker_length_mm,
            legacy_pattern=legacy_pattern,
        )

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["squares"] = list(data["squares"])
        return data


@dataclass(frozen=True)
class DetectionConfig:
    min_charuco_corners: int
    min_valid_images: int
    min_valid_ratio: float


@dataclass(frozen=True)
class QualityConfig:
    max_rms_error_px: float
    max_frame_error_px: float


@dataclass(frozen=True)
class CalibrationConfig:
    camera_model: str
    distortion_model: str


@dataclass(frozen=True)
class CameraCalibrationConfig:
    camera_id: str
    resolution: tuple[int, int]
    pattern: PatternConfig
    detection: DetectionConfig
    quality: QualityConfig
    calibration: CalibrationConfig
    input_dir: str | None = None
    validation_dir: str | None = None
    output_dir: str | None = None
    board_output: str | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CameraCalibrationConfig":
        try:
            camera_id = str(data["camera_id"])
            resolution = tuple(int(v) for v in data["resolution"])
            pattern = PatternConfig.from_dict(data["pattern"])
            detection_data = data["detection"]
            quality_data = data["quality"]
            calibration_data = data["calibration"]

            detection = DetectionConfig(
                min_charuco_corners=int(detection_data["min_charuco_corners"]),
                min_valid_images=int(detection_data["min_valid_images"]),
                min_valid_ratio=float(detection_data["min_valid_ratio"]),
            )
            quality = QualityConfig(
                max_rms_error_px=float(quality_data["max_rms_error_px"]),
                max_frame_error_px=float(quality_data["max_frame_error_px"]),
            )
            calibration = CalibrationConfig(
                camera_model=str(calibration_data["camera_model"]).lower(),
                distortion_model=str(calibration_data["distortion_model"]).lower(),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ConfigError(f"Invalid calibration configuration: {exc}") from exc

        if len(resolution) != 2 or resolution[0] <= 0 or resolution[1] <= 0:
            raise ConfigError("Resolution must contain positive width and height")
        if detection.min_charuco_corners < 4:
            raise ConfigError("min_charuco_corners must be >= 4")
        if detection.min_valid_images < 3:
            raise ConfigError("min_valid_images must be >= 3")
        if not 0 < detection.min_valid_ratio <= 1:
            raise ConfigError("min_valid_ratio must be in (0, 1]")
        if quality.max_rms_error_px <= 0 or quality.max_frame_error_px <= 0:
            raise ConfigError("Quality thresholds must be positive")
        if calibration.camera_model != "pinhole":
            raise ConfigError("First version supports only the pinhole camera model")
        if calibration.distortion_model != "radial_tangential":
            raise ConfigError(
                "First version supports only radial_tangential distortion"
            )

        return cls(
            camera_id=camera_id,
            resolution=resolution,
            pattern=pattern,
            detection=detection,
            quality=quality,
            calibration=calibration,
            input_dir=data.get("input_dir"),
            validation_dir=data.get("validation_dir"),
            output_dir=data.get("output_dir"),
            board_output=data.get("board_output"),
        )

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["pattern"]["squares"] = list(data["pattern"]["squares"])
        data["resolution"] = list(data["resolution"])
        return data


def load_config(path: str | Path) -> CameraCalibrationConfig:
    config_path = Path(path)
    try:
        data = json.loads(config_path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ConfigError(f"Unable to read configuration {config_path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise ConfigError(f"Invalid JSON in {config_path}: {exc}") from exc

    if not isinstance(data, dict):
        raise ConfigError("Configuration root must be a JSON object")
    return CameraCalibrationConfig.from_dict(data)
