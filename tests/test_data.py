"""Decoding and target construction, the places where silent corruption lives."""

from __future__ import annotations

import numpy as np
from PIL import Image

from microvision.data import decode_mask, normalise, three_class_target
from tests.conftest import draw_nuclei


def test_decoding_separates_touching_nuclei_that_share_a_colour(tmp_path):
    """The reason decode_mask exists: colours repeat, instances must not."""
    colours = np.zeros((40, 90), dtype=np.uint8)
    colours[10:30, 10:30] = 1
    colours[10:30, 60:80] = 1  # same colour, far away: a different nucleus
    path = tmp_path / "mask.png"
    Image.fromarray(colours).save(path)
    labels = decode_mask(path)
    assert labels.max() == 2
    assert labels[20, 20] != labels[20, 70]


def test_decoding_keeps_background_at_zero(tmp_path):
    colours = np.zeros((20, 20), dtype=np.uint8)
    colours[5:15, 5:15] = 3
    path = tmp_path / "mask.png"
    Image.fromarray(colours).save(path)
    labels = decode_mask(path)
    assert labels[0, 0] == 0
    assert labels.max() == 1


def test_normalise_is_robust_to_a_single_hot_pixel():
    image = np.full((50, 50), 0.2, dtype=np.float32)
    image[0, 0] = 1000.0
    scaled = normalise(image)
    assert scaled.max() <= 1.0
    assert 0.0 <= scaled[25, 25] <= 1.0


def test_normalise_handles_a_flat_image():
    assert normalise(np.full((10, 10), 0.4, dtype=np.float32)).max() == 0.0


def test_three_class_target_marks_boundaries_only_where_nuclei_touch():
    _, separate = draw_nuclei()
    assert (three_class_target(separate) == 2).sum() == 0

    touching = np.zeros((40, 60), dtype=np.int32)
    touching[10:30, 10:30] = 1
    touching[10:30, 30:50] = 2
    assert (three_class_target(touching) == 2).sum() > 0


def test_three_class_target_covers_every_nucleus_pixel():
    _, labels = draw_nuclei()
    target = three_class_target(labels)
    assert np.array_equal(target > 0, labels > 0)
