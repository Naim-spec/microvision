"""Object-level agreement between a predicted and an annotated segmentation.

Pixel accuracy is the wrong instrument here.  Background covers roughly 87% of
every field of view, so a model that returns an empty mask already scores 0.87,
and a model that merges every touching pair of nuclei barely loses a pixel.
What a biologist reads off these images is a count and a per-nucleus
measurement, and both break when two nuclei are reported as one.  The metrics
below therefore match predicted objects to annotated ones and count how many
survive an intersection-over-union threshold.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

THRESHOLDS = (0.5, 0.6, 0.7, 0.8, 0.9)


@dataclass(frozen=True)
class Agreement:
    """Counts and derived rates at one IoU threshold."""

    threshold: float
    matched: int
    predicted: int
    annotated: int

    @property
    def precision(self) -> float:
        return self.matched / self.predicted if self.predicted else 0.0

    @property
    def recall(self) -> float:
        return self.matched / self.annotated if self.annotated else 0.0

    @property
    def f1(self) -> float:
        total = self.precision + self.recall
        return 2 * self.precision * self.recall / total if total else 0.0


def iou_table(predicted: np.ndarray, annotated: np.ndarray) -> np.ndarray:
    """Intersection over union for every predicted/annotated pair.

    Built from a joint histogram rather than a double loop: at a hundred nuclei
    per field and fifty fields per split, pairwise masking is slow enough to
    discourage running the evaluation often, and an evaluation that is not run
    is an evaluation that silently rots.
    """
    n_pred = int(predicted.max())
    n_true = int(annotated.max())
    if n_pred == 0 or n_true == 0:
        return np.zeros((n_pred, n_true), dtype=np.float64)
    joint = np.histogram2d(
        predicted.ravel(),
        annotated.ravel(),
        bins=(np.arange(n_pred + 2) - 0.5, np.arange(n_true + 2) - 0.5),
    )[0]
    intersection = joint[1:, 1:]
    pred_area = joint[1:, :].sum(axis=1, keepdims=True)
    true_area = joint[:, 1:].sum(axis=0, keepdims=True)
    union = pred_area + true_area - intersection
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(union > 0, intersection / union, 0.0)


def agreement(
    predicted: np.ndarray, annotated: np.ndarray, threshold: float = 0.5
) -> Agreement:
    """Match objects one-to-one, then count the matches above `threshold`.

    The matching is solved as an assignment problem.  Taking each prediction's
    best overlap independently would let one annotated nucleus absorb several
    predictions, which flatters a model that splits nuclei; one-to-one matching
    charges those extra fragments as false positives, which is what they are.
    """
    table = iou_table(predicted, annotated)
    if table.size == 0:
        return Agreement(threshold, 0, int(predicted.max()), int(annotated.max()))
    rows, cols = linear_sum_assignment(-table)
    matched = int((table[rows, cols] >= threshold).sum())
    return Agreement(threshold, matched, int(predicted.max()), int(annotated.max()))


def average_f1(
    predicted: np.ndarray,
    annotated: np.ndarray,
    thresholds: tuple[float, ...] = THRESHOLDS,
) -> float:
    """Mean object-level F1 across thresholds: one number, loosely comparable."""
    return float(np.mean([agreement(predicted, annotated, t).f1 for t in thresholds]))


def pixel_accuracy(predicted: np.ndarray, annotated: np.ndarray) -> float:
    """Foreground/background accuracy, reported only to show what it hides."""
    return float(((predicted > 0) == (annotated > 0)).mean())


def count_error(predicted: np.ndarray, annotated: np.ndarray) -> int:
    """Signed difference in nucleus count, the quantity most often reported."""
    return int(predicted.max()) - int(annotated.max())


def summarise(
    pairs: list[tuple[np.ndarray, np.ndarray]],
    thresholds: tuple[float, ...] = THRESHOLDS,
) -> dict[str, float]:
    """Aggregate a whole split by pooling object counts, not by averaging rates.

    Averaging per-image F1 gives a field with three nuclei the same weight as a
    field with two hundred.  Pooling the counts first weights each nucleus
    equally, which matches how the error would show up in a real screen.
    """
    totals = {t: [0, 0, 0] for t in thresholds}
    accuracies, errors = [], []
    for predicted, annotated in pairs:
        for t in thresholds:
            a = agreement(predicted, annotated, t)
            totals[t][0] += a.matched
            totals[t][1] += a.predicted
            totals[t][2] += a.annotated
        accuracies.append(pixel_accuracy(predicted, annotated))
        errors.append(count_error(predicted, annotated))
    out: dict[str, float] = {}
    f1s = []
    for t in thresholds:
        matched, predicted_n, annotated_n = totals[t]
        a = Agreement(t, matched, predicted_n, annotated_n)
        out[f"f1@{t:g}"] = a.f1
        out[f"precision@{t:g}"] = a.precision
        out[f"recall@{t:g}"] = a.recall
        f1s.append(a.f1)
    out["mean_f1"] = float(np.mean(f1s))
    out["pixel_accuracy"] = float(np.mean(accuracies))
    out["count_bias"] = float(np.mean(errors))
    out["count_mae"] = float(np.mean(np.abs(errors)))
    return out
