"""Command line entry point: `microvision <experiment>`."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .classical import segment as classical_segment
from .data import decode_mask, load_split, read_image
from .metrics import summarise
from .train import Settings, fit
from .train import segment as network_segment
from .unet import UNet


def _load_model(checkpoint: Path) -> UNet:
    state = torch.load(checkpoint, weights_only=False)
    model = UNet(width=state["settings"]["width"], depth=state["settings"]["depth"])
    model.load_state_dict(state["model"])
    return model


def _baseline(args) -> None:
    dataset = load_split(args.split, root=args.root)
    pairs = [
        (classical_segment(read_image(i)), decode_mask(m)) for i, m in list(dataset)[: args.limit]
    ]
    print(json.dumps(summarise(pairs), indent=2))


def _train(args) -> None:
    settings = Settings(steps=args.steps, images=args.images)
    runs = Path(args.runs)
    runs.mkdir(parents=True, exist_ok=True)
    fit(
        settings,
        root=args.root,
        log=runs / "cli.log.json",
        checkpoint=runs / "cli.pt",
        budget=args.budget,
    )


def _evaluate(args) -> None:
    model = _load_model(Path(args.checkpoint))
    dataset = load_split(args.split, root=args.root)
    pairs = [
        (network_segment(model, read_image(i)), decode_mask(m))
        for i, m in list(dataset)[: args.limit]
    ]
    print(json.dumps(summarise(pairs), indent=2))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="microvision", description=__doc__)
    sub = parser.add_subparsers(dest="experiment", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--root", default="data/raw", help="where BBBC039 was unpacked")
    common.add_argument("--split", default="validation", choices=("training", "validation", "test"))
    common.add_argument("--limit", type=int, default=None, help="score only the first N fields")

    sub.add_parser("baseline", parents=[common], help="score Otsu + watershed").set_defaults(
        run=_baseline
    )

    train = sub.add_parser("train", help="train the network")
    train.add_argument("--root", default="data/raw")
    train.add_argument("--runs", default="runs")
    train.add_argument("--steps", type=int, default=900)
    train.add_argument("--images", type=int, default=None, help="cap the training set")
    train.add_argument("--budget", type=int, default=None, help="steps for this call only")
    train.set_defaults(run=_train)

    evaluate = sub.add_parser("evaluate", parents=[common], help="score a trained network")
    evaluate.add_argument("--checkpoint", default="runs/full.pt")
    evaluate.set_defaults(run=_evaluate)

    args = parser.parse_args(argv)
    args.run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
