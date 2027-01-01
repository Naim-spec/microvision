"""The classical baseline and the post-processing that follows the network."""

from __future__ import annotations

import numpy as np

from microvision.classical import drop_small, foreground, segment
from microvision.metrics import agreement, average_f1
from microvision.postprocess import to_instances


def test_the_baseline_finds_well_separated_nuclei(field):
    image, labels = field
    assert average_f1(segment(image), labels) > 0.8


def test_the_baseline_separates_nuclei_that_touch(touching_field):
    """Without the watershed this returns one object instead of two."""
    image, labels = touching_field
    assert segment(image).max() == labels.max() == 2


def test_the_baseline_returns_nothing_on_an_empty_field():
    assert segment(np.zeros((60, 60), dtype=np.float32)).max() == 0


def test_small_objects_are_dropped_and_labels_stay_consecutive():
    labels = np.zeros((40, 40), dtype=np.int32)
    labels[2:20, 2:20] = 1
    labels[30, 30] = 2  # a single-pixel speck
    cleaned = drop_small(labels, min_area=40)
    assert cleaned.max() == 1
    assert set(np.unique(cleaned)) == {0, 1}


def test_foreground_is_empty_when_there_is_no_signal():
    assert not foreground(np.zeros((30, 30), dtype=np.float32)).any()


def test_post_processing_separates_nuclei_joined_only_by_a_boundary_band():
    """The point of the third class: interiors seed, boundary is grown back."""
    shape = (40, 80)
    interior = np.zeros(shape, dtype=np.float32)
    interior[8:32, 8:36] = 1.0
    interior[8:32, 44:72] = 1.0
    boundary = np.zeros(shape, dtype=np.float32)
    boundary[8:32, 36:44] = 1.0
    background = 1.0 - interior - boundary
    labels = to_instances(np.stack([background, interior, boundary]))
    assert labels.max() == 2


def test_post_processing_returns_nothing_without_interior():
    blank = np.zeros((30, 30), dtype=np.float32)
    probabilities = np.stack([np.ones_like(blank), blank, blank])
    assert to_instances(probabilities).max() == 0


def test_a_merged_prediction_is_penalised_at_object_level(touching_field):
    image, labels = touching_field
    merged = (labels > 0).astype(np.int32)
    assert agreement(merged, labels, 0.5).f1 < agreement(segment(image), labels, 0.5).f1
