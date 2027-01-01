"""Choose the post-processing thresholds on the validation split.

The network outputs probabilities; three numbers turn them into nuclei.  Those
numbers are fitted here, on validation, and never on test.  Tuning them on test
would be the same mistake as tuning a model there: the reported score would
stop being an estimate of performance on images nobody has looked at.
"""

from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from microvision.data import decode_mask, load_split, read_image  # noqa: E402
from microvision.metrics import summarise  # noqa: E402
from microvision.postprocess import to_instances  # noqa: E402
from microvision.train import predict  # noqa: E402
from microvision.unet import UNet  # noqa: E402

INTERIOR = (0.3, 0.4, 0.5, 0.6, 0.7)
FOREGROUND = (0.3, 0.4, 0.5, 0.6)
MIN_AREA = (20, 40, 80)


def main() -> int:
    root = sys.argv[1] if len(sys.argv) > 1 else "data/raw"
    limit = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    state = torch.load("runs/full.pt", weights_only=False)
    model = UNet(width=state["settings"]["width"], depth=state["settings"]["depth"])
    model.load_state_dict(state["model"])

    validation = load_split("validation", root=root)
    # The probability maps are the expensive part, so they are computed once and
    # every threshold combination is then scored against the same maps.
    maps, truths = [], []
    for image_path, mask_path in list(validation)[:limit]:
        maps.append(predict(model, read_image(image_path)))
        truths.append(decode_mask(mask_path))
    print(f"cached {len(maps)} probability maps", flush=True)

    rows = []
    for interior, foreground, area in itertools.product(INTERIOR, FOREGROUND, MIN_AREA):
        if foreground > interior:
            continue  # the grow region must not be stricter than the seeds
        pairs = [
            (to_instances(m, interior, foreground, area), t)
            for m, t in zip(maps, truths, strict=True)
        ]
        scores = summarise(pairs)
        rows.append(
            {
                "interior_threshold": interior,
                "foreground_threshold": foreground,
                "min_area": area,
                "mean_f1": scores["mean_f1"],
                "f1@0.5": scores["f1@0.5"],
                "f1@0.9": scores["f1@0.9"],
                "count_mae": scores["count_mae"],
            }
        )
    rows.sort(key=lambda r: -r["mean_f1"])
    Path("runs/tuning.json").write_text(json.dumps(rows, indent=2))
    header = f"{'interior':>9} {'fg':>5} {'area':>5} {'meanF1':>8}"
    print(f"{header} {'F1@.5':>7} {'F1@.9':>7} {'cntMAE':>7}")
    for r in rows[:8]:
        print(
            f"{r['interior_threshold']:9.2f} {r['foreground_threshold']:5.2f} "
            f"{r['min_area']:5d} {r['mean_f1']:8.4f} {r['f1@0.5']:7.4f} "
            f"{r['f1@0.9']:7.4f} {r['count_mae']:7.2f}"
        )
    print("worst:", {k: round(v, 4) if isinstance(v, float) else v for k, v in rows[-1].items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
