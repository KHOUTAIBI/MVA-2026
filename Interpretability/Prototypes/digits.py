"""Reproduce the 32-dimensional nearest-prototype classifier on sklearn digits."""

import numpy as np
import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def main():
    torch.manual_seed(0)
    torch.set_num_threads(4)
    x, y = load_digits(return_X_y=True)
    train, test, labels, truth = train_test_split(
        x.astype("f4"), y, test_size=0.25, stratify=y, random_state=0
    )
    scaler = StandardScaler()
    train = torch.from_numpy(scaler.fit_transform(train))
    test = torch.from_numpy(scaler.transform(test))
    encoder = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 32))
    classifier = nn.Sequential(encoder, nn.Linear(32, 10))
    optimizer = torch.optim.Adam(classifier.parameters(), lr=1e-3)
    batches = DataLoader(
        TensorDataset(train, torch.from_numpy(labels)), batch_size=128, shuffle=True
    )
    for _ in range(25):
        for inputs, targets in batches:
            loss = nn.functional.cross_entropy(classifier(inputs), targets)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    with torch.inference_mode():
        z = encoder(train).numpy()
        query = encoder(test).numpy()
    prototypes = np.stack([z[labels == c].mean(0) for c in range(10)])
    predicted = np.linalg.norm(query[:, None] - prototypes[None], axis=-1).argmin(1)
    _, singular, axes = np.linalg.svd(z - z.mean(0), full_matrices=False)
    centered = query - query.mean(0)
    retained = ((centered @ axes[:3].T) ** 2).sum() / (centered**2).sum()
    print(f"Correct predictions {(truth == predicted).sum()}/{len(truth)}")
    print(
        f"Training variance retained by three PCs {(singular[:3] ** 2).sum() / (singular**2).sum():.2%}"
    )
    print(f"Test variance retained by three PCs {retained:.2%}")


if __name__ == "__main__":
    main()
