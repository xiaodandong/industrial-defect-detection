import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from src.camera_calibration.config import PatternConfig
from src.camera_calibration.planar import (
    compute_planar_calibration,
    compute_rectification_matrix,
    detect_charuco_points,
    load_planar_calibration,
    rectify_image,
    save_planar_calibration,
)
from src.camera_calibration.patterns.charuco import CharucoAdapter


class PlanarCalibrationTest(unittest.TestCase):
    def test_synthetic_board_homography_and_rectification(self) -> None:
        pattern = PatternConfig(
            kind="charuco",
            dictionary="DICT_4X4_50",
            squares=(9, 6),
            square_length_mm=10.0,
            marker_length_mm=6.0,
            legacy_pattern=True,
        )
        adapter = CharucoAdapter(pattern)
        board_image = adapter.generate_board_image((900, 600))
        board_bgr = cv2.cvtColor(board_image, cv2.COLOR_GRAY2BGR)

        # Simulate a slightly rotated and perspective-distorted camera view.
        warp = np.array(
            [
                [1.03, 0.04, 45.0],
                [-0.02, 0.98, 35.0],
                [3e-5, -2e-5, 1.0],
            ],
            dtype=np.float64,
        )
        warped = cv2.warpPerspective(
            board_bgr,
            warp,
            (1000, 720),
            borderValue=(255, 255, 255),
        )

        detection = detect_charuco_points(
            warped,
            pattern,
            use_clahe=False,
        )
        self.assertGreaterEqual(detection.corner_count, 35)

        calibration = compute_planar_calibration(
            detection,
            pattern,
            image_size=(1000, 720),
            source_image="synthetic",
            camera_id="test",
        )
        self.assertFalse(calibration.camera_intrinsics_calibrated)
        self.assertLess(calibration.quality["inlier_rms_error_px"], 2.0)
        self.assertAlmostEqual(calibration.board_bounds_mm[2], 90.0)
        self.assertAlmostEqual(calibration.board_bounds_mm[3], 60.0)

        product = (
            calibration.board_to_image_matrix @ calibration.image_to_board_matrix
        )
        product = product / product[2, 2]
        np.testing.assert_allclose(product, np.eye(3), atol=1e-6)

        rectified, transform = rectify_image(
            warped,
            calibration,
            px_per_mm=10.0,
            margin_mm=0.0,
        )
        self.assertEqual(transform.output_size, (900, 600))
        self.assertEqual(rectified.shape[:2], (600, 900))

        native, native_transform = rectify_image(
            warped,
            calibration,
            px_per_mm=calibration.px_per_mm_center,
            output_size=(1000, 720),
        )
        self.assertEqual(native_transform.output_size, (1000, 720))
        self.assertEqual(native.shape[:2], (720, 1000))

        # Check that a known board point maps to the expected rectified pixel.
        center_mm = np.array([[45.0, 30.0]], dtype=np.float64)
        mapped = cv2.perspectiveTransform(
            center_mm.reshape(-1, 1, 2),
            calibration.image_to_board_matrix
            @ calibration.board_to_image_matrix,
        )
        np.testing.assert_allclose(mapped.reshape(-1, 2), center_mm, atol=1e-6)
        transform_round_trip = compute_rectification_matrix(
            calibration,
            px_per_mm=10.0,
            margin_mm=0.0,
        )
        np.testing.assert_allclose(
            transform_round_trip.matrix,
            transform.matrix,
            atol=0.0,
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "planar_calibration.json"
            save_planar_calibration(path, calibration)
            loaded = load_planar_calibration(path)
            np.testing.assert_allclose(
                loaded.image_to_board_matrix,
                calibration.image_to_board_matrix,
                atol=1e-9,
            )
            self.assertEqual(loaded.resolution, (1000, 720))
            self.assertEqual(loaded.pattern["squares"], [9, 6])


if __name__ == "__main__":
    unittest.main()
