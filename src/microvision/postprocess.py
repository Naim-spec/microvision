"""Turning a three-class probability map into labelled nuclei."""

from __future__ import annotations

import numpy as np
from scipy import ndimage
from skimage.segmentation import watershed

from .classical import drop_small


def to_instances(
    probabilities: np.ndarray,
    interior_threshold: float = 0.6,
    foreground_threshold: float = 0.6,
    min_area: int = 80,
) -> np.ndarray:
    """Label interiors, then grow them over the foreground by watershed.

    The default thresholds were chosen by a sweep on the validation split
    (scripts/tune.py), never on test.  The sweep matters: across the grid the
    mean F1 moves from 0.70 to 0.79 on the same network, so a model reported
    with arbitrary thresholds is reported below its own ability.

    Two thresholds rather than one.  The seeds come from the interior class
    alone, which the network predicts only away from the shared edges, so
    touching nuclei start as separate components.  The region they are allowed
    to grow into is interior plus boundary, so the nuclei recover their true
    extent instead of stopping short by the width of the boundary band.
    """
    interior = probabilities[1]
    boundary = probabilities[2]
    seeds_mask = interior > interior_threshold
    region = (interior + boundary) > foreground_threshold
    if not seeds_mask.any():
        return np.zeros(interior.shape, dtype=np.int32)
    seeds, _ = ndimage.label(seeds_mask)
    labels = watershed(-interior, seeds, mask=region)
    return drop_small(labels, min_area)
