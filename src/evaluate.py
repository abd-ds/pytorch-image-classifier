"""Score a checkpoint on the test set and save the reports.

Usage: python -m src.evaluate --config configs/resnet18.yaml
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import yaml
from sklearn.metrics import ConfusionMatrixDisplay, classification_report

from src.data import make_test_loader, preprocess
from src.model import load_checkpoint


@torch.no_grad()
def evaluate(config: dict, output_dir: Path) -> dict:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, checkpoint = load_checkpoint(config["checkpoint"], device)
    loader = make_test_loader(config)
    predictions = torch.cat(
        [
            model(preprocess(images, checkpoint["image_size"]).to(device)).argmax(1).cpu()
            for images, _ in loader
        ]
    )
    images, labels = loader.dataset.tensors
    classes = checkpoint["classes"]

    print(classification_report(labels, predictions, target_names=classes, digits=3))
    report = classification_report(labels, predictions, target_names=classes, output_dict=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")

    figure, axis = plt.subplots(figsize=(8, 7))
    ConfusionMatrixDisplay.from_predictions(
        labels, predictions, display_labels=classes, cmap="Blues", xticks_rotation=45, ax=axis
    )
    figure.savefig(output_dir / "confusion_matrix.png", dpi=130, bbox_inches="tight")

    # The first test images, not hand-picked ones.
    figure, axes = plt.subplots(2, 6, figsize=(12, 5.4))
    for index, axis in enumerate(axes.flat):
        axis.imshow(images[index].permute(1, 2, 0))
        correct = predictions[index] == labels[index]
        axis.set_title(
            f"{classes[predictions[index]]}\n(true: {classes[labels[index]]})",
            color="green" if correct else "red",
            fontsize=10,
        )
        axis.axis("off")
    figure.tight_layout()
    figure.savefig(output_dir / "sample_predictions.png", dpi=130)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/resnet18.yaml"))
    parser.add_argument("--output-dir", type=Path, default=Path("reports"))
    args = parser.parse_args()
    evaluate(yaml.safe_load(args.config.read_text()), args.output_dir)
