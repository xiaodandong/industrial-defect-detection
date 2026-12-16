import unittest

import cv2

from src.camera_calibration.config import PatternConfig
from src.camera_calibration.patterns.charuco import CharucoAdapter


class CharucoAdapterTest(unittest.TestCase):
    def test_generated_board_can_be_detected(self) -> None:
        config = PatternConfig(
            kind="charuco",
            dictionary="DICT_4X4_50",
            squares=(7, 5),
            square_length_mm=40.0,
            marker_length_mm=30.0,
        )
        adapter = CharucoAdapter(config)
        board_image = adapter.generate_board_image((900, 700))
        image = cv2.cvtColor(board_image, cv2.COLOR_GRAY2BGR)
        result = adapter.detect(image)

        self.assertGreaterEqual(result.corner_count, 20)
        self.assertGreater(result.marker_count, 0)


if __name__ == "__main__":
    unittest.main()
