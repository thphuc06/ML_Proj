"""Tests of the ResNet-18 code (src/models/cnn) on synthetic images; no project image and no test data is read."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pytest
import torch
from PIL import Image
from torchvision.transforms import v2

from models.cnn import predict, tune
from models.cnn.model import (AUGMENTATIONS, augmenter, build_model, count_parameters, freeze, normalize,
                              resize_transform)
from models.data import default_transform


def image(seed=0, size=640):
    return Image.fromarray(np.random.default_rng(seed).integers(0, 256, (size, size, 3), dtype=np.uint8))


def test_preprocessing_equals_shared_default_transform():
    # resize (cached in training, run per image in predict.py) then normalise == models.data.default_transform
    for size in (224, 384):
        ours = normalize(resize_transform(size)(image()).unsqueeze(0))[0]
        assert torch.allclose(ours, default_transform(size)(image()), atol=1e-6)


def test_no_horizontal_flip_in_any_augmentation():
    for level in AUGMENTATIONS:
        aug = augmenter(level, 224)
        ops = [] if aug is None else aug.transforms
        assert not any(isinstance(op, (v2.RandomHorizontalFlip, v2.RandomVerticalFlip)) for op in ops)


def test_augmentation_keeps_shape_and_dtype():
    x = resize_transform(224)(image())
    for level in AUGMENTATIONS:
        aug = augmenter(level, 224)
        y = x if aug is None else aug(x)
        assert y.shape == x.shape and y.dtype == torch.uint8


def test_parameter_count_and_one_logit():
    model = build_model(pretrained=None)
    total, trainable = count_parameters(model)
    assert total == trainable == 11_177_025  # ResNet-18 without its 1000-class layer + Linear(512, 1)
    assert model(torch.zeros(2, 3, 224, 224)).shape == (2, 1)


def test_freeze_until_layer2():
    model = build_model(pretrained=None)
    frozen = freeze(model, "layer2")
    assert len(frozen) == 4  # conv1, bn1, layer1, layer2
    assert not any(p.requires_grad for m in frozen for p in m.parameters())
    assert all(p.requires_grad for p in model.layer3.parameters())
    with pytest.raises(ValueError):
        freeze(build_model(pretrained=None), "layer9")


def test_tuning_settings_fixed_and_capped():
    a, b = tune.settings(12), tune.settings(12)
    assert a == b and a[0] == {} and len({tuple(sorted(s.items())) for s in a[1:]}) == 11
    assert tune.MAX_TRIALS == 15


def test_predict_needs_load():
    predict._state.clear()
    with pytest.raises(RuntimeError):
        predict.predict(["x"])
