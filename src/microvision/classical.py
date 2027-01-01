"""A segmentation baseline that does not learn anything.

Before reaching for a network it is worth knowing what thresholding and a
watershed already achieve, because on clean fluorescence images that is a great
deal.  Reporting the learned model against this baseline rather than against
nothing is the difference between "the network works" and "the network is worth
its cost".
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage
from skimage.feature import peak_local_max
from skimage.filters import threshold_otsu
from skimage.segmentation import watershed

from .data import normalise


def foreground(image: np.ndarray) -> np.ndarray:
    """Otsu threshold on the contrast-normalised field of view."""
    scaled = normalise(image)
    try:
        level = threshold_otsu(scaled)
    except ValueError:
        return np.zeros(scaled.shape, dtype=bool)
    return scaled > level


def segment(
    image: np.ndarray,
    min_distance: int = 9,
    min_area: int = 40,
    smoothing: float = 1.0,
) -> np.ndarray:
    """Threshold, split touching nuclei by watershed, drop specks.

    The seeds are the local maxima of the distance transform, so two nuclei that
    touch still present two maxima and get a ridge between them.  The distance
    map is smoothed first: without it, a ragged nucleus edge produces several
    maxima a few pixels apart and the nucleus is shattered into fragments.
    """
    mask = foreground(image)
    if not mask.any():
        return np.zeros(image.shape, dtype=np.int32)
    distance = ndimage.distance_transform_edt(mask)
    if smoothing > 0:
        distance = ndimage.gaussian_filter(distance, smoothing)
    peaks = peak_local_max(
        distance, min_distance=min_distance, labels=mask, exclude_border=False
    )
    seeds = np.zeros(mask.shape, dtype=np.int32)
    if len(peaks):
        seeds[tuple(peaks.T)] = np.arange(1, len(peaks) + 1)
    else:
        seeds, _ = ndimage.label(mask)
    labels = watershed(-distance, seeds, mask=mask)
    return drop_small(labels, min_area)


def drop_small(labels: np.ndarray, min_area: int) -> np.ndarray:
    """Remove objects below `min_area` pixels and renumber from one.

    Debris and single-pixel noise would otherwise be counted as nuclei, and
    every one of them is a false positive at every IoU threshold.
    """
    if labels.max() == 0:
        return labels.astype(np.int32)
    areas = np.bincount(labels.ravel())
    keep = np.flatnonzero(areas >= min_area)
    keep = keep[keep > 0]
    remap = np.zeros(labels.max() + 1, dtype=np.int32)
    remap[keep] = np.arange(1, len(keep) + 1)
    return remap[labels]
