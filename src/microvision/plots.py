"""Figures for the report.  Each one answers a question asked in the README."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from skimage.segmentation import find_boundaries  # noqa: E402

from .metrics import THRESHOLDS  # noqa: E402

FIGURES = Path("docs/figures")


def _save(figure, name: str) -> Path:
    FIGURES.mkdir(parents=True, exist_ok=True)
    path = FIGURES / name
    figure.tight_layout()
    figure.savefig(path, dpi=130)
    plt.close(figure)
    return path


def segmentation_panel(image, truth, classical, network, name="segmentation.png") -> Path:
    """One field of view with both methods' outlines drawn over the raw image.

    Outlines rather than filled masks: a filled overlay hides exactly the thing
    worth looking at, which is whether two touching nuclei were separated.
    """
    figure, axes = plt.subplots(1, 4, figsize=(17, 3.6))
    axes[0].imshow(image, cmap="gray")
    axes[0].set_title("Hoechst channel")
    for axis, labels, title in zip(
        axes[1:],
        (truth, classical, network),
        (
            f"annotation ({int(truth.max())} nuclei)",
            f"Otsu + watershed ({int(classical.max())})",
            f"U-Net ({int(network.max())})",
        ),
        strict=True,
    ):
        axis.imshow(image, cmap="gray")
        outline = find_boundaries(labels, mode="inner")
        overlay = np.zeros((*labels.shape, 4))
        overlay[outline] = (1.0, 0.75, 0.0, 1.0)
        axis.imshow(overlay)
        axis.set_title(title)
    for axis in axes:
        axis.set_xticks([])
        axis.set_yticks([])
    return _save(figure, name)


def threshold_curve(comparison: dict, name="thresholds.png") -> Path:
    """Object-level F1 against the IoU threshold, for both methods.

    The whole argument of the project is in the crossing of these two lines: the
    network is ahead while the question is "is there a nucleus here", and behind
    once the question becomes "is this exactly its shape".
    """
    figure, axis = plt.subplots(figsize=(6.2, 4.2))
    for method, style in (("classical", "o--"), ("network", "s-")):
        values = [comparison[method][f"f1@{t:g}"] for t in THRESHOLDS]
        label = "Otsu + watershed" if method == "classical" else "U-Net"
        axis.plot(THRESHOLDS, values, style, label=label)
    axis.set_xlabel("IoU threshold for counting a nucleus as found")
    axis.set_ylabel("object-level F1")
    axis.set_title(f"Agreement on the {comparison['split']} split ({comparison['nuclei']} nuclei)")
    axis.grid(alpha=0.3)
    axis.legend()
    return _save(figure, name)


def metric_contrast(comparison: dict, name="metric_contrast.png") -> Path:
    """Pixel accuracy beside count error, to show what the first one hides."""
    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    methods = ("empty_mask", "classical", "network")
    labels = ("empty mask", "Otsu + watershed", "U-Net")
    axes[0].bar(labels, [comparison[m]["pixel_accuracy"] for m in methods], color="#7aa6c2")
    axes[0].set_ylim(0.75, 1.0)
    axes[0].set_ylabel("pixel accuracy")
    axes[0].set_title("What the usual metric says")
    axes[1].bar(labels, [abs(comparison[m]["count_bias"]) for m in methods], color="#c2866f")
    axes[1].set_ylabel("|mean count error| per field")
    axes[1].set_title("What the count says")
    for axis in axes:
        axis.tick_params(axis="x", rotation=12)
        axis.grid(alpha=0.3, axis="y")
    return _save(figure, name)


def budget_curve(runs: Path = Path("runs"), name="annotation_budget.png") -> Path:
    """Performance against the number of annotated images, at a fixed schedule."""
    points = []
    for path in sorted(runs.glob("budget-*.json")):
        if path.name.endswith(".log.json"):
            continue  # the live training log, not a finished run
        record = json.loads(path.read_text())
        points.append(
            (
                record["settings"]["images"],
                record["validation"]["mean_f1"],
                record["validation"]["f1@0.5"],
                record["validation"]["count_mae"],
            )
        )
    points.sort()
    images = [p[0] for p in points]
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].plot(images, [p[1] for p in points], "o-", label="mean F1")
    axes[0].plot(images, [p[2] for p in points], "s-", label="F1 @ IoU 0.5")
    axes[0].set_ylabel("object-level F1")
    axes[0].legend()
    axes[1].plot(images, [p[3] for p in points], "d-", color="#c2866f")
    axes[1].set_ylabel("mean absolute count error per field")
    for axis in axes:
        axis.set_xlabel("annotated training images")
        axis.set_xscale("log")
        axis.set_xticks(images)
        axis.set_xticklabels([str(i) for i in images])
        axis.grid(alpha=0.3)
    figure.suptitle("Annotation budget, identical 300-step schedule, one seed")
    return _save(figure, name)


def training_history(runs: Path = Path("runs"), name="training.png") -> Path:
    """Loss and validation F1 against optimiser step for the headline run."""
    record = json.loads((runs / "full.log.json").read_text())
    history = record["history"]
    steps = [h["step"] for h in history]
    figure, axis = plt.subplots(figsize=(6.4, 4.2))
    axis.plot(steps, [h["loss"] for h in history], "o-", color="#7aa6c2", label="training loss")
    axis.set_xlabel("optimiser step")
    axis.set_ylabel("weighted cross-entropy")
    twin = axis.twinx()
    twin.plot(
        steps, [h["mean_f1"] for h in history], "s-", color="#c2866f",
        label="validation mean F1",
    )
    twin.set_ylabel("validation mean F1")
    axis.grid(alpha=0.3)
    figure.legend(loc="lower center", ncol=2, frameon=False)
    axis.set_title("Headline run: 100 images, 900 steps")
    return _save(figure, name)
