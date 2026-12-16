import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.camera_calibration.profile import load_profile


class ProfileTest(unittest.TestCase):
    def test_profile_json_round_trip(self) -> None:
        data = {
            "schema_version": "1.0",
            "camera_id": "camera01",
            "resolution": [640, 480],
            "camera_model": "pinhole",
            "distortion_model": "radial_tangential",
            "camera_matrix": [
                [600.0, 0.0, 320.0],
                [0.0, 600.0, 240.0],
                [0.0, 0.0, 1.0],
            ],
            "distortion_coefficients": [0.1, -0.2, 0.0, 0.0, 0.0],
            "reprojection_error": {"rms_px": 0.2},
            "valid_image_count": 15,
            "pattern": {
                "kind": "charuco",
                "dictionary": "DICT_4X4_50",
                "squares": [7, 5],
                "square_length_mm": 40.0,
                "marker_length_mm": 30.0,
                "legacy_pattern": False,
            },
            "quality": {
                "min_valid_images": 15,
                "min_valid_ratio": 0.8,
                "max_rms_error_px": 0.5,
                "max_frame_error_px": 1.0,
            },
            "opencv_version": "5.0.0",
            "created_at": "2026-12-14T10:59:12+08:00",
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "active.json"
            path.write_text(json.dumps(data), encoding="utf-8")
            profile = load_profile(path)
            np.testing.assert_allclose(profile.camera_matrix, data["camera_matrix"])
            self.assertEqual(profile.resolution, (640, 480))
            self.assertEqual(profile.pattern["dictionary"], "DICT_4X4_50")


if __name__ == "__main__":
    unittest.main()
