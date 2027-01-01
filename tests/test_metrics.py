"""The metrics have to be wrong in the ways we expect, and right otherwise."""

from __future__ import annotations

import numpy as np

from microvision.metrics import (
    agreement,
    average_f1,
    count_error,
    iou_table,
    pixel_accuracy,
    summarise,
)
from tests.conftest import draw_nuclei


def test_a_perfect_prediction_scores_one():
    _, labels = draw_nuclei()
    assert average_f1(labels, labels) == 1.0
    assert agreement(labels, labels, 0.9).f1 == 1.0


def test_relabelling_does_not_change_the_score():
    """Instance identifiers are arbitrary; permuting them must change nothing."""
    _, labels = draw_nuclei()
    permuted = np.where(labels > 0, labels.max() + 1 - labels, 0)
    assert average_f1(permuted, labels) == 1.0


def test_an_empty_prediction_scores_zero_but_keeps_high_pixel_accuracy():
    """The headline claim of the project, asserted rather than asserted about."""
    _, labels = draw_nuclei()
    empty = np.zeros_like(labels)
    assert average_f1(empty, labels) == 0.0
    assert pixel_accuracy(empty, labels) > 0.8


def test_merging_two_nuclei_costs_one_object_but_almost_no_pixels():
    _, labels = draw_nuclei(shape=(90, 140), centres=((45, 48), (45, 76)), radius=16)
    merged = (labels > 0).astype(np.int32)
    assert count_error(merged, labels) == -1
    # Every pixel is still on the right side of the foreground boundary, so the
    # usual metric is perfect; at object level a third of the score is gone.
    assert pixel_accuracy(merged, labels) == 1.0
    result = agreement(merged, labels, 0.5)
    assert result.precision == 1.0
    assert result.recall == 0.5
    assert abs(result.f1 - 2 / 3) < 1e-9
    assert average_f1(merged, labels) < average_f1(labels, labels)


def test_splitting_a_nucleus_is_charged_as_a_false_positive():
    """One-to-one matching must not let one truth absorb two predictions."""
    _, labels = draw_nuclei(centres=((40, 60),), radius=18)
    split = labels.copy()
    split[:, 60:] = np.where(labels[:, 60:] > 0, 2, 0)
    result = agreement(split, labels, 0.5)
    assert result.predicted == 2
    assert result.matched <= 1
    assert result.precision <= 0.5


def test_iou_table_has_one_row_per_prediction_and_one_column_per_truth():
    _, labels = draw_nuclei()
    table = iou_table(labels, labels)
    assert table.shape == (labels.max(), labels.max())
    assert np.allclose(np.diag(table), 1.0)


def test_summarise_pools_objects_rather_than_averaging_rates():
    """A big field and a small one must not carry the same weight."""
    _, small = draw_nuclei(shape=(60, 60), centres=((30, 30),), radius=10)
    _, big = draw_nuclei()
    pooled = summarise([(np.zeros_like(small), small), (big, big)])
    # Four of the five nuclei are found, so recall is 0.8, not the 0.5 that
    # averaging the two images' rates would give.
    assert abs(pooled["recall@0.5"] - 0.8) < 1e-9
