"""Classify one image.

Usage: python -m src.predict photo.jpg --checkpoint checkpoints/best.pt
"""

import argparse

import torch
from PIL import Image, ImageOps
from torchvision.transforms.functional import pil_to_tensor

from src.data import preprocess
from src.model import load_checkpoint


@torch.no_grad()
def predict(image: Image.Image, checkpoint_path: str, top_k: int = 3) -> list[tuple[str, float]]:
    model, checkpoint = load_checkpoint(checkpoint_path)
    image = ImageOps.exif_transpose(image).convert("RGB")
    square = ImageOps.fit(image, (min(image.size),) * 2)
    inputs = preprocess(pil_to_tensor(square)[None], checkpoint["image_size"])
    scores, indices = model(inputs).softmax(1)[0].topk(top_k)
    return [
        (checkpoint["classes"][i], s)
        for i, s in zip(indices.tolist(), scores.tolist(), strict=True)
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image")
    parser.add_argument("--checkpoint", default="checkpoints/best.pt")
    args = parser.parse_args()
    for label, score in predict(Image.open(args.image), args.checkpoint):
        print(f"{label:<12}{score:.3f}")
