"""Nuclei instance segmentation on BBBC039.

The package is organised so that each question in the README has a module:
`classical` is the baseline that does not learn, `unet` and `train` are the one
that does, `metrics` is how they are compared, and `postprocess` is the step
between a probability map and countable nuclei.
"""

from __future__ import annotations

__version__ = "0.1.0"

__all__ = [
    "classical",
    "data",
    "metrics",
    "postprocess",
    "plots",
    "train",
    "unet",
]
