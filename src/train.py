"""Fine-tune the classifier.

Usage: python -m src.train --config configs/resnet18.yaml
"""

import argparse
import time
from pathlib import Path

import torch
import yaml
from torch import nn
from torch.utils.tensorboard import SummaryWriter

from src.data import CLASSES, augment, make_loaders, preprocess
from src.model import Classifier


@torch.no_grad()
def accuracy(model, loader, image_size, device) -> float:
    model.eval()
    correct = 0
    for images, labels in loader:
        logits = model(preprocess(images, image_size).to(device))
        correct += (logits.argmax(1).cpu() == labels).sum().item()
    return correct / len(loader.dataset)


def train(config: dict) -> float:
    torch.manual_seed(config["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_loader, val_loader = make_loaders(config)
    model = Classifier(len(CLASSES), config["freeze_until"]).to(device)

    optimizer = torch.optim.AdamW(
        model.parameter_groups(config["backbone_lr"], config["head_lr"]),
        weight_decay=config["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=[config["backbone_lr"], config["head_lr"]],
        total_steps=config["epochs"] * len(train_loader),
    )
    loss_fn = nn.CrossEntropyLoss(label_smoothing=config["label_smoothing"])
    checkpoint_path = Path(config["checkpoint"])
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    best, stale = 0.0, 0
    with SummaryWriter() as writer:
        for epoch in range(1, config["epochs"] + 1):
            start, total_loss = time.time(), 0.0
            model.train()
            for images, labels in train_loader:
                inputs = preprocess(augment(images), config["image_size"]).to(device)
                loss = loss_fn(model(inputs), labels.to(device))
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                scheduler.step()
                total_loss += loss.item() * len(labels)

            train_loss = total_loss / len(train_loader.dataset)
            val_accuracy = accuracy(model, val_loader, config["image_size"], device)
            writer.add_scalar("loss/train", train_loss, epoch)
            writer.add_scalar("accuracy/val", val_accuracy, epoch)
            print(
                f"epoch {epoch}: train loss {train_loss:.4f}, "
                f"val accuracy {val_accuracy:.4f}, {time.time() - start:.0f}s",
                flush=True,
            )

            if val_accuracy > best:
                best, stale = val_accuracy, 0
                torch.save(
                    {
                        "model": model.state_dict(),
                        "classes": CLASSES,
                        "image_size": config["image_size"],
                        "val_accuracy": val_accuracy,
                    },
                    checkpoint_path,
                )
            else:
                stale += 1
                if stale >= config["patience"]:
                    print("Stopping early")
                    break
    return best


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/resnet18.yaml"))
    args = parser.parse_args()
    print(f"best val accuracy {train(yaml.safe_load(args.config.read_text())):.4f}")
