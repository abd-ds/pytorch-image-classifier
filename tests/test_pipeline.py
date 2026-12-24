import torch

from src.data import augment, preprocess
from src.model import Classifier


def test_augment_keeps_shape_and_values():
    images = torch.randint(0, 256, (8, 3, 32, 32), dtype=torch.uint8)
    result = augment(images)
    assert result.shape == images.shape
    assert result.min() >= 0 and result.max() <= 255


def test_augment_without_padding_only_flips():
    images = torch.randint(0, 256, (8, 3, 32, 32), dtype=torch.uint8)
    for before, after in zip(images.float(), augment(images, padding=0), strict=True):
        assert torch.equal(after, before) or torch.equal(after, before.flip(-1))


def test_preprocess_resizes():
    images = torch.zeros(2, 3, 32, 32, dtype=torch.uint8)
    assert preprocess(images, 96).shape == (2, 3, 96, 96)


def test_frozen_layers_do_not_change():
    model = Classifier(10, freeze_until="layer3", pretrained=False).train()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    optimizer = torch.optim.SGD(model.parameter_groups(0.1, 0.1))
    model(torch.randn(4, 3, 64, 64)).sum().backward()
    optimizer.step()
    after = model.state_dict()
    assert torch.equal(
        before["net.layer1.0.bn1.running_mean"], after["net.layer1.0.bn1.running_mean"]
    )
    assert torch.equal(before["net.layer2.0.conv1.weight"], after["net.layer2.0.conv1.weight"])
    assert not torch.equal(before["net.layer4.0.conv1.weight"], after["net.layer4.0.conv1.weight"])
