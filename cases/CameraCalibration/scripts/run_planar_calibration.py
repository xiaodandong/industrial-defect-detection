r"""Single-view planar calibration for the CameraCalibration case.

Run from project root:
    .\.venv\Scripts\python.exe cases\CameraCalibration\scripts\run_planar_calibration.py
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    load_case_config,
    relative_to_project,
    resolve,
)

from src.camera_calibration.config import PatternConfig  # noqa: E402
from src.camera_calibration.planar import (  # noqa: E402
    PlanarCalibrationError,
    compute_planar_calibration,
    detect_charuco_points,
    rectify_image,
    save_planar_calibration,
)


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _preview(image: np.ndarray, max_width: int = 1600) -> tuple[np.ndarray, float]:
    height, width = image.shape[:2]
    scale = min(1.0, max_width / float(width))
    if scale < 1.0:
        preview = cv2.resize(
            image,
            (int(round(width * scale)), int(round(height * scale))),
            interpolation=cv2.INTER_AREA,
        )
        return preview, scale
    return image.copy(), 1.0


def _save_detected_preview(
    image: np.ndarray,
    image_points: np.ndarray,
    output_path: Path,
) -> Path:
    preview, scale = _preview(image, max_width=1600)
    for x, y in np.asarray(image_points, dtype=np.float64):
        cv2.circle(
            preview,
            (int(round(x * scale)), int(round(y * scale))),
            2,
            (0, 0, 255),
            -1,
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), preview, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return output_path


def _verify_rectified(
    rectified: np.ndarray,
    pattern: PatternConfig,
    transform,
    preprocess: dict,
) -> dict:
    try:
        detection = detect_charuco_points(
            rectified,
            pattern,
            use_clahe=bool(preprocess.get("clahe", True)),
            clip_limit=float(preprocess.get("clip_limit", 3.0)),
            tile_grid_size=tuple(preprocess.get("tile_grid_size", [16, 16])),
        )
    except PlanarCalibrationError as exc:
        return {"attempted": True, "passed": False, "error": str(exc)}

    origin = np.array(
        [[transform.bounds_mm[0], transform.bounds_mm[1]]], dtype=np.float64
    )
    expected_uv = (
        detection.object_points_mm - origin
    ) * float(transform.px_per_mm)
    errors_px = np.linalg.norm(detection.image_points - expected_uv, axis=1)
    rms_px = float(np.sqrt(np.mean(errors_px**2)))
    mean_px = float(np.mean(errors_px))
    max_px = float(errors_px.max())
    return {
        "attempted": True,
        "passed": bool(rms_px <= 1.0),
        "detected_corner_count": int(detection.corner_count),
        "detected_marker_count": int(detection.marker_count),
        "corner_grid_rms_px": rms_px,
        "corner_grid_mean_px": mean_px,
        "corner_grid_max_px": max_px,
        "corner_grid_rms_mm": rms_px / float(transform.px_per_mm),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Single-view planar metrology calibration (ChArUco homography)"
    )
    parser.add_argument("--config", default=None)
    parser.add_argument("--output-dir", default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    started = time.time()
    config = load_case_config(args.config)
    image_path = resolve(config["image_path"])
    output_dir = resolve(args.output_dir or config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"Unable to read image: {image_path}")
    height, width = image.shape[:2]
    expected_resolution = tuple(int(v) for v in config["resolution"])
    if (width, height) != expected_resolution:
        raise RuntimeError(
            f"Image resolution {(width, height)} != configured {expected_resolution}"
        )

    pattern = PatternConfig.from_dict(config["pattern"])
    preprocess = config.get("preprocess", {})
    detection = detect_charuco_points(
        image,
        pattern,
        use_clahe=bool(preprocess.get("clahe", True)),
        clip_limit=float(preprocess.get("clip_limit", 3.0)),
        tile_grid_size=tuple(preprocess.get("tile_grid_size", [16, 16])),
    )

    homography_cfg = config.get("homography", {})
    calibration = compute_planar_calibration(
        detection,
        pattern,
        image_size=(width, height),
        source_image=relative_to_project(image_path),
        camera_id=config.get("camera_id"),
        ransac_reproj_threshold_px=float(
            homography_cfg.get("ransac_reproj_threshold_px", 3.0)
        ),
    )
    calibration_path = output_dir / "planar_calibration.json"
    save_planar_calibration(calibration_path, calibration)

    rect_cfg = config.get("rectification", {})
    preserve_resolution = bool(
        rect_cfg.get("preserve_original_resolution", False)
    )
    px_cfg = rect_cfg.get("px_per_mm")
    if px_cfg is None:
        px_per_mm = (
            calibration.px_per_mm_center if preserve_resolution else 20.0
        )
    else:
        px_per_mm = float(px_cfg)
    if preserve_resolution:
        rectified, transform = rectify_image(
            image,
            calibration,
            px_per_mm=px_per_mm,
            output_size=(width, height),
        )
    else:
        margin_mm = float(rect_cfg.get("margin_mm", 7.0))
        bounds_cfg = rect_cfg.get("output_bounds_mm")
        rectified, transform = rectify_image(
            image,
            calibration,
            px_per_mm=px_per_mm,
            margin_mm=margin_mm,
            output_bounds_mm=tuple(bounds_cfg) if bounds_cfg else None,
        )

    rectified_path = output_dir / "rectified_calibration_board.jpg"
    if not cv2.imwrite(
        str(rectified_path), rectified, [cv2.IMWRITE_JPEG_QUALITY, 95]
    ):
        raise OSError(f"Unable to write rectified image: {rectified_path}")
    rectified_preview, _ = _preview(rectified, max_width=1600)
    rectified_preview_path = output_dir / "rectified_preview.jpg"
    cv2.imwrite(
        str(rectified_preview_path),
        rectified_preview,
        [cv2.IMWRITE_JPEG_QUALITY, 92],
    )

    detected_preview_path = _save_detected_preview(
        image,
        detection.image_points,
        output_dir / "detected_corners_preview.jpg",
    )
    verification = _verify_rectified(rectified, pattern, transform, preprocess)

    report = {
        "case_id": config.get("case_id", "CameraCalibration"),
        "calibration_type": calibration.calibration_type,
        "image_path": relative_to_project(image_path),
        "image_size": [width, height],
        "pattern": pattern.to_dict(),
        "preprocess": {
            "clahe": bool(preprocess.get("clahe", True)),
            "clip_limit": float(preprocess.get("clip_limit", 3.0)),
            "tile_grid_size": list(preprocess.get("tile_grid_size", [16, 16])),
        },
        "detection": {
            "corner_count": detection.corner_count,
            "marker_count": detection.marker_count,
        },
        "planar_calibration": {
            "file": relative_to_project(calibration_path),
            "board_bounds_mm": list(calibration.board_bounds_mm),
            "px_per_mm_center": calibration.px_per_mm_center,
            "mm_per_px_center": calibration.mm_per_px_center,
            "px_per_mm_x": calibration.px_per_mm_x,
            "px_per_mm_y": calibration.px_per_mm_y,
            "board_to_image_matrix": calibration.board_to_image_matrix.tolist(),
            "image_to_board_matrix": calibration.image_to_board_matrix.tolist(),
            "quality": calibration.quality,
        },
        "rectification": {
            "preserve_original_resolution": preserve_resolution,
            "px_per_mm": transform.px_per_mm,
            "bounds_mm": list(transform.bounds_mm),
            "output_size": list(transform.output_size),
            "matrix": transform.matrix.tolist(),
            "output_image": relative_to_project(rectified_path),
            "preview_image": relative_to_project(rectified_preview_path),
            "detected_corners_preview": relative_to_project(detected_preview_path),
        },
        "verification": verification,
        "camera_intrinsics_calibrated": False,
        "limitations": list(calibration.limitations),
        "created_at": calibration.created_at,
        "elapsed_seconds": round(time.time() - started, 3),
    }
    _write_json(output_dir / "report.json", report)

    print("CameraCalibration planar calibration complete")
    print(f"  image            : {image_path} ({width}x{height})")
    print(
        f"  detected         : markers={detection.marker_count}, "
        f"corners={detection.corner_count}"
    )
    print(
        f"  homography RMS   : {calibration.quality['rms_error_px']:.4f} px "
        f"({calibration.quality['rms_error_mm_at_center_scale']:.4f} mm)"
    )
    print(
        f"  scale at center  : {calibration.px_per_mm_center:.3f} px/mm "
        f"({calibration.mm_per_px_center:.5f} mm/px)"
    )
    print(f"  calibration file : {calibration_path}")
    print(
        f"  rectified image  : {rectified_path} "
        f"({transform.output_size[0]}x{transform.output_size[1]})"
    )
    if verification.get("attempted"):
        print(
            f"  rectified verify : passed={verification.get('passed')}, "
            f"corners={verification.get('detected_corner_count', 0)}, "
            f"rms={verification.get('corner_grid_rms_px', float('nan')):.4f} px"
        )
    else:
        print("  rectified verify : not attempted")
    print(f"  report           : {output_dir / 'report.json'}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (RuntimeError, PlanarCalibrationError, OSError) as exc:
        print(f"error: {exc}")
        raise SystemExit(1)
