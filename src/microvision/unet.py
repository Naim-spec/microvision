"""A small U-Net that predicts background, nucleus interior and shared boundary.

The network is deliberately modest: four resolution levels and a narrow stem.
The benchmark holds a hundred annotated fields, which is far too few to fit a
large encoder without it memorising them, and the whole study is meant to run on
a CPU so that the numbers can be reproduced without special hardware.
"""

from __future__ import annotations

import torch
from torch import nn

CLASSES = 3


class Block(nn.Module):
    """Two 3x3 convolutions, each followed by normalisation and a ReLU.

    Group normalisation rather than batch normalisation: the batches here hold a
    handful of patches, and batch statistics estimated from four samples are
    noisy enough to make training depend on the batch size.
    """

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        groups = max(1, min(8, out_channels // 8))
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(groups, out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(groups, out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class UNet(nn.Module):
    """Encoder, decoder and skip connections, with `CLASSES` output channels."""

    def __init__(self, width: int = 16, depth: int = 4) -> None:
        super().__init__()
        self.depth = depth
        widths = [width * 2**i for i in range(depth + 1)]
        self.down = nn.ModuleList()
        channels = 1
        for w in widths[:-1]:
            self.down.append(Block(channels, w))
            channels = w
        self.bottom = Block(channels, widths[-1])
        self.up = nn.ModuleList()
        self.merge = nn.ModuleList()
        channels = widths[-1]
        for w in reversed(widths[:-1]):
            self.up.append(nn.ConvTranspose2d(channels, w, 2, stride=2))
            self.merge.append(Block(2 * w, w))
            channels = w
        self.head = nn.Conv2d(channels, CLASSES, 1)
        self.pool = nn.MaxPool2d(2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = []
        for block in self.down:
            x = block(x)
            skips.append(x)
            x = self.pool(x)
        x = self.bottom(x)
        for up, merge, skip in zip(self.up, self.merge, reversed(skips), strict=True):
            x = up(x)
            # Odd input sizes leave the upsampled tensor a pixel short; cropping
            # the skip keeps the concatenation legal without padding the output.
            x = torch.cat([skip[..., : x.shape[-2], : x.shape[-1]], x], dim=1)
            x = merge(x)
        return self.head(x)

    @property
    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


def class_weights(target: torch.Tensor) -> torch.Tensor:
    """Inverse-frequency weights, so the boundary class is not ignored.

    Boundary pixels are about one in a thousand.  Unweighted cross-entropy
    reaches a good loss by never predicting that class at all, which costs
    almost nothing on the loss and everything on the task: without a predicted
    boundary the touching nuclei stay merged.
    """
    counts = torch.bincount(target.reshape(-1), minlength=CLASSES).float()
    counts = torch.clamp(counts, min=1.0)
    weights = counts.sum() / (CLASSES * counts)
    return weights / weights.mean()
