"""Shapes, weighting and the padding that makes full-field inference legal."""

from __future__ import annotations

import numpy as np
import torch

from microvision.train import _pad_to_multiple, predict, segment
from microvision.unet import CLASSES, UNet, class_weights
from tests.conftest import draw_nuclei


def test_the_network_returns_one_map_per_class_at_the_input_size():
    model = UNet(width=8, depth=3)
    output = model(torch.zeros(2, 1, 64, 64))
    assert output.shape == (2, CLASSES, 64, 64)


def test_inference_works_on_a_size_that_is_not_a_multiple_of_sixteen():
    """The benchmark's 520x696 fields are exactly this case."""
    model = UNet(width=8, depth=3)
    image = np.random.default_rng(0).random((130, 174)).astype(np.float32)
    probabilities = predict(model, image)
    assert probabilities.shape == (CLASSES, 130, 174)


def test_padding_restores_the_original_size():
    array = np.zeros((130, 174), dtype=np.float32)
    padded, original = _pad_to_multiple(array, 16)
    assert padded.shape[0] % 16 == 0 and padded.shape[1] % 16 == 0
    assert original == (130, 174)


def test_probabilities_sum_to_one_everywhere():
    model = UNet(width=8, depth=3)
    image = np.random.default_rng(1).random((64, 64)).astype(np.float32)
    assert np.allclose(predict(model, image).sum(axis=0), 1.0, atol=1e-5)


def test_class_weights_favour_the_rare_boundary_class():
    """Unweighted, the network reaches a good loss by never predicting class 2."""
    target = torch.zeros(10000, dtype=torch.long)
    target[:1200] = 1
    target[:20] = 2
    weights = class_weights(target)
    assert weights[2] > weights[1] > weights[0]


def test_segment_returns_an_integer_label_image():
    model = UNet(width=8, depth=3)
    image, _ = draw_nuclei()
    labels = segment(model, image)
    assert labels.dtype == np.int32
    assert labels.min() == 0
