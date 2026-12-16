from __future__ import annotations

from datetime import datetime
from pathlib import Path

import cv2

from .config import CameraCalibrationConfig


def capture_camera(
    config: CameraCalibrationConfig,
    output_dir: str | Path,
    camera_index: int = 0,
) -> list[Path]:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    capture = cv2.VideoCapture(camera_index)
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(f"Unable to open camera index {camera_index}")

    width, height = config.resolution
    capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    saved_paths: list[Path] = []

    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                raise RuntimeError("Unable to read a frame from the camera")
            cv2.imshow("ChArUco capture: S=save, Q=quit", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("s"):
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                path = output_path / f"charuco_{timestamp}.jpg"
                if not cv2.imwrite(str(path), frame):
                    raise OSError(f"Unable to write captured frame: {path}")
                saved_paths.append(path)
                print(f"Saved {path}")
            elif key == ord("q"):
                break
    finally:
        capture.release()
        cv2.destroyAllWindows()

    return saved_paths
