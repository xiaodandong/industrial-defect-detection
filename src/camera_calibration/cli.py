from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2

from .capture import capture_camera
from .config import ConfigError, load_config
from .calibration.calibrator import CalibrationError, run_calibration
from .calibration.validation import validate_profile
from .patterns.charuco import CharucoAdapter
from .profile import (
    ProfileError,
    load_profile,
    save_calibration_report,
    save_profile,
)
from .undistort import undistort_file


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def _image_paths(directory: str | Path) -> list[Path]:
    path = Path(directory)
    if not path.is_dir():
        raise FileNotFoundError(f"Image directory does not exist: {path}")
    return sorted(
        item
        for item in path.iterdir()
        if item.is_file() and item.suffix.lower() in IMAGE_EXTENSIONS
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Single-camera ChArUco calibration"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    generate = subparsers.add_parser("generate-board")
    generate.add_argument("--config", required=True)
    generate.add_argument("--output")

    calibrate = subparsers.add_parser("calibrate")
    calibrate.add_argument("--config", required=True)
    calibrate.add_argument("--input")
    calibrate.add_argument("--output")

    validate = subparsers.add_parser("validate")
    validate.add_argument("--profile", required=True)
    validate.add_argument("--input", required=True)
    validate.add_argument("--output")

    undistort = subparsers.add_parser("undistort")
    undistort.add_argument("--input", required=True)
    undistort.add_argument("--profile", required=True)
    undistort.add_argument("--output", required=True)

    capture = subparsers.add_parser("capture")
    capture.add_argument("--config", required=True)
    capture.add_argument("--output")
    capture.add_argument("--camera", type=int, default=0)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        if args.command == "generate-board":
            config = load_config(args.config)
            adapter = CharucoAdapter(config.pattern)
            output = Path(args.output or config.board_output or "charuco_board.png")
            output.parent.mkdir(parents=True, exist_ok=True)
            board = adapter.generate_board_image(
                (config.resolution[0], config.resolution[1])
            )
            if not cv2.imwrite(str(output), board):
                raise OSError(f"Unable to write board image: {output}")
            print(f"Board saved to {output}")
            return 0

        if args.command == "calibrate":
            config = load_config(args.config)
            input_dir = args.input or config.input_dir
            output_dir = args.output or config.output_dir
            if input_dir is None or output_dir is None:
                raise ConfigError("Calibration input and output directories are required")
            paths = _image_paths(input_dir)
            adapter = CharucoAdapter(config.pattern)
            run = run_calibration(config, adapter, paths)
            save_calibration_report(output_dir, run)
            if not run.quality.passed:
                print("Calibration quality gate failed:")
                for reason in run.quality.reasons:
                    print(f"  - {reason}")
                return 1
            version_path, active_path = save_profile(output_dir, config, run)
            print(f"Profile saved to {version_path}")
            print(f"Active profile updated at {active_path}")
            return 0

        if args.command == "validate":
            report = validate_profile(args.profile, args.input)
            report_data = {
                "profile_path": report.profile_path,
                "valid_count": report.valid_count,
                "rejected_count": report.rejected_count,
                "rms_error_px": report.rms_error_px,
                "max_error_px": report.max_error_px,
                "passed": report.passed,
                "reasons": list(report.reasons),
                "frames": [
                    {
                        "image_path": frame.image_path,
                        "corner_count": frame.corner_count,
                        "rms_error_px": frame.rms_error_px,
                        "max_error_px": frame.max_error_px,
                    }
                    for frame in report.frames
                ],
            }
            if args.output:
                output = Path(args.output)
                output.parent.mkdir(parents=True, exist_ok=True)
                output.write_text(
                    json.dumps(report_data, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8",
                )
            print(json.dumps(report_data, indent=2, ensure_ascii=False))
            return 0 if report.passed else 1

        if args.command == "undistort":
            profile = load_profile(args.profile)
            undistort_file(args.input, args.output, profile)
            print(f"Undistorted image saved to {args.output}")
            return 0

        if args.command == "capture":
            config = load_config(args.config)
            output = args.output or config.input_dir
            if output is None:
                raise ConfigError("Capture output directory is required")
            saved = capture_camera(config, output, args.camera)
            print(f"Captured {len(saved)} frame(s)")
            return 0

        raise ValueError(f"Unknown command: {args.command}")
    except (
        ConfigError,
        CalibrationError,
        ProfileError,
        OSError,
        ValueError,
        cv2.error,
    ) as exc:
        print(f"error: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
