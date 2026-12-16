from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


class DetectionError(RuntimeError):
    pass


@dataclass(frozen=True)
class DetectionResult:
    object_points: np.ndarray
    image_points: np.ndarray
    corner_ids: np.ndarray
    marker_count: int

    @property
    def corner_count(self) -> int:
        return int(self.image_points.shape[0])


class PatternAdapter(ABC):
    @abstractmethod
    def detect(self, image: np.ndarray) -> DetectionResult:
        raise NotImplementedError

    @abstractmethod
    def generate_board_image(self, output_size: tuple[int, int]) -> np.ndarray:
        raise NotImplementedError
