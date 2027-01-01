"""Run one experiment, in as many sittings as it takes.

Each job keeps a checkpoint under runs/, so calling this script again continues
where the last call stopped.  `--budget` limits how many optimiser steps a
single call performs, which is what makes the study runnable on two CPU cores.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from microvision.data import load_split  # noqa: E402
from microvision.train import Settings, evaluate, fit  # noqa: E402

# The headline model trains for longer than the budget runs.  The budget runs
# all share one schedule so that the only thing separating them is how many
# annotated images they were allowed to see.
JOBS: dict[str, Settings] = {
    "full": Settings(steps=900, images=None, evaluate_every=150),
    "budget-5": Settings(steps=300, images=5, evaluate_every=150),
    "budget-15": Settings(steps=300, images=15, evaluate_every=150),
    "budget-50": Settings(steps=300, images=50, evaluate_every=150),
    "budget-100": Settings(steps=300, images=100, evaluate_every=150),
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", choices=sorted(JOBS))
    parser.add_argument("--budget", type=int, default=None, help="steps for this call")
    parser.add_argument("--root", default="data/raw")
    parser.add_argument("--runs", default="runs")
    args = parser.parse_args()

    settings = JOBS[args.job]
    runs = Path(args.runs)
    runs.mkdir(parents=True, exist_ok=True)
    checkpoint = runs / f"{args.job}.pt"

    model, history = fit(
        settings,
        root=args.root,
        log=runs / f"{args.job}.log.json",
        checkpoint=checkpoint,
        budget=args.budget,
    )
    done = history and history[-1]["step"] >= settings.steps
    if not done:
        reached = history[-1]["step"] if history else 0
        print(f"PARTIAL {args.job}: {reached}/{settings.steps} steps", flush=True)
        return 0

    result = {"job": args.job, "settings": asdict(settings), "history": history}
    result["validation"] = evaluate(model, load_split("validation", root=args.root))
    if args.job == "full":
        result["test"] = evaluate(model, load_split("test", root=args.root))
    runs.mkdir(parents=True, exist_ok=True)
    (runs / f"{args.job}.json").write_text(json.dumps(result, indent=2))
    print(f"DONE {args.job}", flush=True)
    for key in ("mean_f1", "f1@0.5", "f1@0.9", "count_mae", "pixel_accuracy"):
        line = f"  {key:16s} val {result['validation'][key]:.4f}"
        if "test" in result:
            line += f"   test {result['test'][key]:.4f}"
        print(line, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
