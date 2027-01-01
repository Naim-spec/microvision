"""Training and inference for the nuclei segmentation network."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .data import Dataset, decode_mask, load_split, normalise, read_image, three_class_target
from .metrics import summarise
from .postprocess import to_instances
from .unet import UNet, class_weights


@dataclass(frozen=True)
class Settings:
    """Everything that decides a run, recorded next to its results.

    Held in one frozen object so that a run can be reproduced from the JSON it
    writes.  The annotation-budget study varies `images` alone and keeps the
    rest fixed; a comparison across budgets is only meaningful if the training
    schedule does not move with them.
    """

    steps: int = 1200
    patch: int = 192
    batch: int = 4
    width: int = 24
    depth: int = 4
    learning_rate: float = 1.0e-3
    images: int | None = None
    boundary_width: int = 2
    seed: int = 0
    evaluate_every: int = 200
    evaluate_on: int = 8


DEFAULT = Settings()


def _pad_to_multiple(array: np.ndarray, factor: int = 16) -> tuple[np.ndarray, tuple[int, int]]:
    """Pad by reflection so the encoder's four poolings divide the size.

    A 520x696 field is not a multiple of sixteen, so without this the decoder
    returns a map a pixel or two short of the input and the mask no longer lines
    up with the image.  Reflection rather than zeros: a black border would look
    like background and pull the prediction down near the edge.
    """
    height, width = array.shape[-2:]
    pad_h = (-height) % factor
    pad_w = (-width) % factor
    if pad_h or pad_w:
        array = np.pad(array, ((0, pad_h), (0, pad_w)), mode="reflect")
    return array, (height, width)


def prepare(dataset: Dataset, limit: int | None = None, boundary_width: int = 2):
    """Read a split into memory as normalised images and three-class targets."""
    items = list(dataset)
    if limit is not None:
        items = items[:limit]
    images, targets = [], []
    for image_path, mask_path in items:
        images.append(normalise(read_image(image_path)))
        targets.append(three_class_target(decode_mask(mask_path), width=boundary_width))
    return images, targets


def _sample_patch(image, target, patch, rng):
    """One random crop, flipped and rotated by a multiple of a right angle.

    A field of view has no canonical orientation, so these transformations
    produce images the microscope could genuinely have taken; the augmentation
    adds variety without inventing anything the model will not see again.
    """
    height, width = image.shape
    top = rng.integers(0, max(height - patch, 1))
    left = rng.integers(0, max(width - patch, 1))
    crop = image[top : top + patch, left : left + patch]
    label = target[top : top + patch, left : left + patch]
    k = int(rng.integers(0, 4))
    crop, label = np.rot90(crop, k), np.rot90(label, k)
    if rng.random() < 0.5:
        crop, label = np.fliplr(crop), np.fliplr(label)
    return np.ascontiguousarray(crop), np.ascontiguousarray(label)


@torch.no_grad()
def predict(model: nn.Module, image: np.ndarray) -> np.ndarray:
    """Class probabilities for a whole field of view, at its original size."""
    model.eval()
    padded, (height, width) = _pad_to_multiple(normalise(image))
    tensor = torch.from_numpy(padded).float()[None, None]
    logits = model(tensor)[0]
    probabilities = torch.softmax(logits, dim=0).numpy()
    return probabilities[:, :height, :width]


def segment(model: nn.Module, image: np.ndarray, **kwargs) -> np.ndarray:
    """Predict and label in one call."""
    return to_instances(predict(model, image), **kwargs)


def evaluate(model: nn.Module, dataset: Dataset, limit: int | None = None) -> dict[str, float]:
    """Object-level scores on a split, through the full inference path.

    Scoring the post-processed labels rather than the raw class map is the only
    honest option: every threshold and the watershed sit between the network and
    the answer, and a model selected on pixel loss can easily be the worse one
    once those steps run.
    """
    pairs = []
    for image_path, mask_path in list(dataset)[:limit]:
        predicted = segment(model, read_image(image_path))
        pairs.append((predicted, decode_mask(mask_path)))
    return summarise(pairs)


def fit(
    settings: Settings = DEFAULT,
    root: str | Path | None = None,
    log: Path | None = None,
    checkpoint: Path | None = None,
    budget: int | None = None,
) -> tuple[nn.Module, list[dict]]:
    """Train on the training split, tracking validation F1 as it goes.

    Training can stop and restart: pass `checkpoint` and the run reloads the
    model, the optimiser and the step counter from it, and `budget` caps how
    many steps this call performs.  This exists because the study is meant to
    run on two CPU cores, where a full schedule outlives any single session.
    """
    torch.manual_seed(settings.seed)
    torch.set_num_threads(2)
    rng = np.random.default_rng(settings.seed)

    training = load_split("training", root=root)
    validation = load_split("validation", root=root)
    images, targets = prepare(training, settings.images, settings.boundary_width)
    if not images:
        raise RuntimeError("no training images found; see data/README.md")

    model = UNet(width=settings.width, depth=settings.depth)
    optimiser = torch.optim.Adam(model.parameters(), lr=settings.learning_rate)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=settings.steps)
    weights = class_weights(torch.from_numpy(np.concatenate([t.ravel() for t in targets])))
    loss_function = nn.CrossEntropyLoss(weight=weights)

    history: list[dict] = []
    start = 0
    if checkpoint is not None and checkpoint.exists():
        state = torch.load(checkpoint, weights_only=False)
        model.load_state_dict(state["model"])
        optimiser.load_state_dict(state["optimiser"])
        schedule.load_state_dict(state["schedule"])
        history = state["history"]
        start = state["step"]
        print(f"resumed at step {start}", flush=True)

    def save(step: int) -> None:
        if checkpoint is None:
            return
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model": model.state_dict(),
                "optimiser": optimiser.state_dict(),
                "schedule": schedule.state_dict(),
                "history": history,
                "step": step,
                "settings": asdict(settings),
            },
            checkpoint,
        )

    stop = settings.steps if budget is None else min(settings.steps, start + budget)
    running = 0.0
    for step in range(start + 1, stop + 1):
        model.train()
        picks = rng.integers(0, len(images), settings.batch)
        crops, labels = zip(
            *[_sample_patch(images[i], targets[i], settings.patch, rng) for i in picks],
            strict=True,
        )
        x = torch.from_numpy(np.stack(crops)).float()[:, None]
        y = torch.from_numpy(np.stack(labels)).long()
        optimiser.zero_grad()
        loss = loss_function(model(x), y)
        loss.backward()
        optimiser.step()
        schedule.step()
        running += float(loss.detach())

        if step % settings.evaluate_every == 0 or step == settings.steps:
            scores = evaluate(model, validation, settings.evaluate_on)
            entry = {
                "step": step,
                "loss": running / settings.evaluate_every,
                "mean_f1": scores["mean_f1"],
                "f1@0.5": scores["f1@0.5"],
                "count_mae": scores["count_mae"],
            }
            history.append(entry)
            running = 0.0
            if log is not None:
                record = {"settings": asdict(settings), "history": history}
                log.write_text(json.dumps(record, indent=2))
            print(
                f"step {step:5d}  loss {entry['loss']:.4f}  "
                f"val mean F1 {entry['mean_f1']:.4f}  count MAE {entry['count_mae']:.1f}",
                flush=True,
            )
            save(step)
    save(stop)
    return model, history
