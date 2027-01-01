"""Evaluate PointNet on the vertex labels of the RNA test split."""

import argparse
from pathlib import Path

import numpy as np
import torch
from pointnet import PointNetSeg


def load_vertices(path):
    with path.open() as stream:
        if stream.readline().strip() != "OFF":
            raise ValueError(f"Expected an OFF file: {path}")
        count = int(stream.readline().split()[0])
        x = torch.from_numpy(np.loadtxt(stream, max_rows=count, dtype=np.float32))
    x -= x.mean(0)
    return x / x.norm(dim=1).max()


@torch.inference_mode()
def evaluate(root, checkpoint):
    net = PointNetSeg(n_cls=260, seg_hidden_dims=[512, 256], use_bn=False)
    state = torch.load(checkpoint, weights_only=True, map_location="cpu")
    net.load_state_dict(state.get("model_state_dict", state))
    net.eval()
    correct = total = 0
    for name in (root / "test.txt").read_text().split():
        vertices = load_vertices(root / "off" / name)
        labels = np.loadtxt(root / "labels" / Path(name).with_suffix(".txt"), dtype=int) + 1
        logits, _ = net(vertices[None])
        predicted = logits[0].argmax(-1).numpy()
        if predicted.shape != labels.shape:
            raise ValueError(f"Inconsistent labels in {name}")
        hits = int((labels == predicted).sum())
        print(name, hits, len(labels))
        correct += hits
        total += len(labels)
    print(f"Vertex accuracy {correct / total:.4%}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    evaluate(args.dataset, args.checkpoint)
