"""Score the classical baseline and the network on one split, side by side."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from microvision.classical import segment as classical_segment  # noqa: E402
from microvision.data import decode_mask, load_split, read_image  # noqa: E402
from microvision.metrics import summarise  # noqa: E402
from microvision.train import segment as network_segment  # noqa: E402
from microvision.unet import UNet  # noqa: E402

KEYS = ("mean_f1", "f1@0.5", "f1@0.7", "f1@0.9", "precision@0.5", "recall@0.5",
        "pixel_accuracy", "count_bias", "count_mae")


def main() -> int:
    split = sys.argv[1] if len(sys.argv) > 1 else "test"
    root = sys.argv[2] if len(sys.argv) > 2 else "data/raw"
    state = torch.load("runs/full.pt", weights_only=False)
    model = UNet(width=state["settings"]["width"], depth=state["settings"]["depth"])
    model.load_state_dict(state["model"])

    dataset = load_split(split, root=root)
    classical, network, empty = [], [], []
    for image_path, mask_path in dataset:
        image = read_image(image_path)
        truth = decode_mask(mask_path)
        classical.append((classical_segment(image), truth))
        network.append((network_segment(model, image), truth))
        empty.append((truth * 0, truth))

    results = {
        "split": split,
        "fields": len(dataset),
        "nuclei": int(sum(int(t.max()) for _, t in classical)),
        "classical": summarise(classical),
        "network": summarise(network),
        "empty_mask": summarise(empty),
    }
    Path(f"runs/compare-{split}.json").write_text(json.dumps(results, indent=2))
    print(f"{split}: {results['fields']} fields, {results['nuclei']} annotated nuclei")
    print(f"{'metric':<16}{'classical':>11}{'network':>11}{'empty':>11}")
    for key in KEYS:
        print(
            f"{key:<16}{results['classical'][key]:11.4f}"
            f"{results['network'][key]:11.4f}{results['empty_mask'][key]:11.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
