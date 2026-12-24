"""Export a checkpoint to ONNX and check that it matches PyTorch.

Usage: python -m src.export --checkpoint checkpoints/best.pt
"""

import argparse

import numpy as np
import onnxruntime
import torch

from src.model import load_checkpoint


def export(checkpoint_path: str, output_path: str) -> float:
    """Return the largest output difference between PyTorch and ONNX Runtime."""
    model, checkpoint = load_checkpoint(checkpoint_path)
    size = checkpoint["image_size"]
    torch.onnx.export(
        model,
        (torch.randn(2, 3, size, size),),
        output_path,
        input_names=["images"],
        output_names=["logits"],
        dynamic_shapes=({0: torch.export.Dim("batch")},),
        dynamo=True,
        external_data=False,
    )
    session = onnxruntime.InferenceSession(output_path, providers=["CPUExecutionProvider"])
    inputs = torch.randn(4, 3, size, size)
    with torch.no_grad():
        expected = model(inputs).numpy()
    actual = session.run(None, {"images": inputs.numpy()})[0]
    return float(np.abs(expected - actual).max())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="checkpoints/best.pt")
    parser.add_argument("--output", default="checkpoints/model.onnx")
    args = parser.parse_args()
    print(f"saved {args.output}, max difference {export(args.checkpoint, args.output):.2e}")
