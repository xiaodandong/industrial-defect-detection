r"""Apply a saved planar calibration to a same-camera image.

Example:
    .\.venv\Scripts\python.exe cases\CameraCalibration\scripts\apply_rectification.py ^
      --image cases\CameraCalibration\image\11111.bmp ^
      --output cases\CameraCalibration\outputs\rectified_from_apply.jpg
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    CASE_ROOT,
    load_case_config,
    relative_to_project,
    resolve,
)

from src.camera_calibration.planar import (  # noqa: E402
    PlanarCalibrationError,
    load_planar_calibration,
    rectify_image,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Rectify an image using a planar calibration profile"
    )
    parser.add_argument(
        "--calibration",
        default=str(CASE_ROOT / "outputs" / "planar_calibration.json"),
    )
    parser.add_argument("--image", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--px-per-mm", type=float, default=None)
    parser.add_argument("--margin-mm", type=float, default=None)
    parser.add_argument("--config", default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    calibration = load_planar_calibration(resolve(args.calibration))
    config = load_case_config(args.config)
    rect_cfg = config.get("rectification", {})
    preserve_resolution = bool(
        rect_cfg.get("preserve_original_resolution", False)
    )
    if args.px_per_mm is not None:
        px_per_mm = float(args.px_per_mm)
    elif rect_cfg.get("px_per_mm") is not None:
        px_per_mm = float(rect_cfg["px_per_mm"])
    else:
        px_per_mm = (
            calibration.px_per_mm_center if preserve_resolution else 20.0
        )

    image_path = resolve(args.image)
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"Unable to read image: {image_path}")
    if preserve_resolution:
        height, width = image.shape[:2]
        rectified, transform = rectify_image(
            image,
            calibration,
            px_per_mm=px_per_mm,
            output_size=(width, height),
        )
    else:
        margin_mm = (
            float(args.margin_mm)
            if args.margin_mm is not None
            else float(rect_cfg.get("margin_mm", 7.0))
        )
        rectified, transform = rectify_image(
            image,
            calibration,
            px_per_mm=px_per_mm,
            margin_mm=margin_mm,
        )
    output_path = resolve(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    suffix = output_path.suffix.lower()
    params = [cv2.IMWRITE_JPEG_QUALITY, 95] if suffix in {".jpg", ".jpeg"} else []
    if not cv2.imwrite(str(output_path), rectified, params):
        raise OSError(f"Unable to write rectified image: {output_path}")
    print("Rectification applied")
    print(f"  input      : {relative_to_project(image_path)}")
    print(f"  output     : {relative_to_project(output_path)}")
    print(
        f"  output size: {transform.output_size[0]}x{transform.output_size[1]} "
        f"@ {transform.px_per_mm:.6f} px/mm"
    )
    print(f"  preserve   : {preserve_resolution}")
    print(f"  bounds_mm  : {list(transform.bounds_mm)}")
    print(f"  matrix     : {json.dumps(transform.matrix.tolist())}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (RuntimeError, PlanarCalibrationError, OSError) as exc:
        print(f"error: {exc}")
        raise SystemExit(1)
