"""Synthetic fields of view, so the test suite needs no downloaded data.

The benchmark is 80 MB and is not redistributed here, which would make every
test that touches it unrunnable on a fresh clone.  The fixtures below draw
ellipses on a black background with a little noise: enough structure for the
segmentation, metric and post-processing code to be exercised honestly, and the
ground truth is exact by construction.
"""

from __future__ import annotations

import numpy as np
import pytest


def draw_nuclei(
    shape: tuple[int, int] = (120, 160),
    centres: tuple[tuple[int, int], ...] = ((30, 40), (30, 110), (85, 45), (85, 115)),
    radius: int = 14,
    noise: float = 0.02,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return an image and its exact labelled annotation."""
    rng = np.random.default_rng(seed)
    rows, cols = np.ogrid[: shape[0], : shape[1]]
    labels = np.zeros(shape, dtype=np.int32)
    image = np.zeros(shape, dtype=np.float32)
    for index, (row, col) in enumerate(centres, start=1):
        disc = ((rows - row) / radius) ** 2 + ((cols - col) / (radius * 1.2)) ** 2 <= 1.0
        labels[disc] = index
        image[disc] = 0.75
    image = image + rng.normal(0.0, noise, shape).astype(np.float32)
    return np.clip(image, 0.0, 1.0), labels


@pytest.fixture
def field():
    return draw_nuclei()


@pytest.fixture
def touching_field():
    """Two nuclei close enough to merge under a plain threshold."""
    return draw_nuclei(shape=(90, 140), centres=((45, 48), (45, 76)), radius=16)
