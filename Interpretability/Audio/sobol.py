"""Jansen total effects on the six-way tone classifier from the MVA Sobol practical."""

from pathlib import Path

import numpy as np
import torch
from torch import nn


class SmallSpecCNN(nn.Module):
    def __init__(self, n_classes=2):
        super().__init__()

        self.net = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=16, kernel_size=3, padding=1),
            nn.BatchNorm2d(num_features=16),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )

        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten(), nn.Linear(32, n_classes)
        )

    def forward(self, x):
        z = self.net(x)
        logits = self.head(z)
        return logits


def total_effects(model, x, target, masks, bands):
    # The first block contains A. Each subsequent block replaces one column
    # of A with the corresponding column of B in the replicated design.
    def scores(block):
        masked = x * torch.from_numpy(block[:, bands])[:, None, :, None]
        return model(masked)[:, target]

    baseline = scores(masks[0])
    variance = baseline.var()
    return np.array(
        [float((baseline - scores(m)).square().mean() / (2 * variance)) for m in masks[1:]]
    )


@torch.inference_mode()
def main():
    directory = Path(__file__).parent
    torch.set_num_threads(4)
    model = SmallSpecCNN(6).eval()
    with np.load(directory / "cnn.npz") as weights:
        model.load_state_dict({k: torch.from_numpy(v) for k, v in weights.items()})
    with np.load(directory / "designs.npz") as data:
        x = torch.from_numpy(data["spectrogram"]).float()[None]
        target = int(model(x).argmax())
        print("Predicted tone (Hz)", (220, 450, 550, 660, 880, 1100)[target])
        for k in (4, 8, 12):
            bands = data[f"bands{k}"]
            effects = total_effects(model, x, target, data[f"masks{k}"], bands)
            print(k, "bands", effects.round(4), "strongest band", 1 + effects.argmax())


if __name__ == "__main__":
    main()
