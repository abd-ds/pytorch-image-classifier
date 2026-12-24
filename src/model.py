"""ResNet-18 with a new classification head."""

import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

STAGES = ["conv1", "bn1", "layer1", "layer2", "layer3", "layer4", "fc"]


class Classifier(nn.Module):
    def __init__(self, num_classes: int, freeze_until: str = "conv1", pretrained: bool = True):
        super().__init__()
        self.net = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
        self.net.fc = nn.Linear(self.net.fc.in_features, num_classes)
        self.frozen = STAGES[: STAGES.index(freeze_until)]
        for name in self.frozen:
            getattr(self.net, name).requires_grad_(False)

    def train(self, mode: bool = True):
        super().train(mode)
        # Frozen batch norm must also stop updating its running statistics.
        for name in self.frozen:
            getattr(self.net, name).eval()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def parameter_groups(self, backbone_lr: float, head_lr: float) -> list[dict]:
        head = list(self.net.fc.parameters())
        head_ids = {id(p) for p in head}
        backbone = [p for p in self.parameters() if p.requires_grad and id(p) not in head_ids]
        return [{"params": backbone, "lr": backbone_lr}, {"params": head, "lr": head_lr}]


def load_checkpoint(path: str, device: str = "cpu") -> tuple[Classifier, dict]:
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model = Classifier(len(checkpoint["classes"]), pretrained=False).to(device)
    model.load_state_dict(checkpoint["model"])
    return model.eval(), checkpoint
