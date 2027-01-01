"""Loading and decoding of the BBBC039 nuclei benchmark.

The benchmark stores each field of view as a 16-bit TIFF and its annotation as
an RGBA PNG.  The red channel of that PNG holds a graph colouring rather than
instance identifiers: background is 0 and every nucleus carries a small integer
chosen so that touching nuclei never share a value.  Decoding therefore means
taking the connected components of each colour separately, which is what
`decode_mask` does.  Reading the red channel as if it were a label image would
merge every pair of nuclei that happens to share a colour and touch.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tifffile
from PIL import Image
from scipy import ndimage

SPLITS = ("training", "validation", "test")
IMAGE_SHAPE = (520, 696)


@dataclass(frozen=True)
class Dataset:
    """A resolved split: paired paths for images and their annotations."""

    name: str
    images: tuple[Path, ...]
    masks: tuple[Path, ...]

    def __len__(self) -> int:
        return len(self.images)

    def __iter__(self):
        yield from zip(self.images, self.masks, strict=True)


def _root(root: str | Path | None) -> Path:
    return Path(root) if root is not None else Path("data/raw")


def load_split(name: str, root: str | Path | None = None) -> Dataset:
    """Resolve one of the benchmark's own partitions.

    The partitions ship with the data and are used unchanged.  Drawing fresh
    random splits would make the numbers incomparable with published work, and
    would also risk putting two fields of view from the same plate well on
    either side of the split.
    """
    if name not in SPLITS:
        raise ValueError(f"unknown split {name!r}, expected one of {SPLITS}")
    base = _root(root)
    listing = base / "metadata" / f"{name}.txt"
    if not listing.exists():
        raise FileNotFoundError(
            f"{listing} is missing. See data/README.md for how to fetch BBBC039."
        )
    stems = [line.strip().removesuffix(".png") for line in listing.read_text().splitlines()]
    stems = [s for s in stems if s]
    images, masks = [], []
    for stem in stems:
        image = base / "images" / f"{stem}.tif"
        mask = base / "masks" / f"{stem}.png"
        if image.exists() and mask.exists():
            images.append(image)
            masks.append(mask)
    return Dataset(name=name, images=tuple(images), masks=tuple(masks))


def read_image(path: str | Path) -> np.ndarray:
    """Read one field of view as float32 scaled to roughly [0, 1].

    The sensor is 12-bit stored in a 16-bit container, so the nominal maximum
    is 4095 rather than 65535.  Scaling by the wrong constant would leave every
    image at a sixteenth of its intended brightness; it would still train, but
    any intensity threshold carried over from another dataset would be wrong.
    """
    array = tifffile.imread(str(path)).astype(np.float32)
    return array / 4095.0


def decode_mask(path: str | Path) -> np.ndarray:
    """Turn an annotation PNG into a labelled matrix, one integer per nucleus."""
    png = np.asarray(Image.open(path))
    colours = png[..., 0] if png.ndim == 3 else png
    labels = np.zeros(colours.shape, dtype=np.int32)
    next_label = 0
    for colour in np.unique(colours):
        if colour == 0:
            continue
        components, found = ndimage.label(colours == colour)
        components = np.where(components > 0, components + next_label, 0)
        labels = np.maximum(labels, components)
        next_label += found
    return labels


def normalise(image: np.ndarray) -> np.ndarray:
    """Per-image contrast normalisation between the 1st and 99th percentiles.

    Illumination varies across the plate, so a single global scaling leaves the
    dim fields of view nearly black.  Percentiles rather than min and max keep a
    few hot pixels from deciding the whole scale.
    """
    low, high = np.percentile(image, (1.0, 99.0))
    if high - low < 1e-6:
        return np.zeros_like(image)
    return np.clip((image - low) / (high - low), 0.0, 1.0)


def three_class_target(labels: np.ndarray, width: int = 2) -> np.ndarray:
    """Convert instances into background / interior / boundary classes.

    Predicting a single foreground mask cannot separate nuclei that touch: they
    arrive as one blob and no amount of post-processing recovers the join.
    Giving the network a third class for the pixels where two nuclei meet turns
    the separation into something it can learn, and leaves interiors that are
    already disconnected for the labelling step.
    """
    target = np.zeros(labels.shape, dtype=np.int64)
    target[labels > 0] = 1
    if labels.max() == 0:
        return target
    # A pixel sits on a boundary when dilating its own nucleus reaches another.
    footprint = ndimage.generate_binary_structure(2, 2)
    expanded = ndimage.grey_dilation(labels, footprint=footprint, size=None)
    eroded = ndimage.grey_erosion(
        np.where(labels > 0, labels, labels.max() + 1), footprint=footprint
    )
    touching = (labels > 0) & (expanded != eroded)
    for _ in range(max(width - 1, 0)):
        touching = ndimage.binary_dilation(touching, footprint) & (labels > 0)
    target[touching] = 2
    return target
