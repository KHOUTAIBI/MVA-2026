"""Measure the patch variance retained by three PCs at each OpenCLIP attention block."""

import argparse

import numpy as np
import open_clip
import torch
from PIL import Image


@torch.inference_mode()
def extract(image, weights):
    model, _, preprocess = open_clip.create_model_and_transforms("ViT-B-32", pretrained=weights)
    model.eval()
    maps, fractions = [], []

    def record(module, inputs, output):
        tokens = output[0] if isinstance(output, tuple) else output
        # A single image has 49 patch tokens preceded by the class token.
        x = tokens.squeeze(0).reshape(50, -1)[1:].float().cpu().numpy()
        u, s, _ = np.linalg.svd(x - x.mean(axis=0), full_matrices=False)
        maps.append((u[:, :3] * s[:3]).T.reshape(3, 7, 7))
        fractions.append((s[:3] ** 2).sum() / (s**2).sum())

    handles = [
        block.attn.register_forward_hook(record) for block in model.visual.transformer.resblocks
    ]
    try:
        model.encode_image(preprocess(image).unsqueeze(0))
    finally:
        for handle in handles:
            handle.remove()
    return np.array(maps), np.array(fractions)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image")
    parser.add_argument(
        "--weights", default="laion2b_s34b_b79k", help="OpenCLIP tag or local weights"
    )
    args = parser.parse_args()
    torch.set_num_threads(4)
    with Image.open(args.image) as image:
        maps, variance = extract(image.convert("RGB"), args.weights)
    print("Variance by layer", variance.round(3))
    np.savez_compressed("layers.npz", maps=maps, variance=variance)
