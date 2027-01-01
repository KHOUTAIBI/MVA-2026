"""Optimise the initial momentum of a Gaussian landmark flow with L-BFGS."""

from pathlib import Path

import numpy as np
import torch


def shoot(q, p, steps=49, sigma=0.25):
    q = q.clone().requires_grad_()
    for _ in range(steps):
        k = torch.exp(-(q[:, None] - q[None]).square().sum(-1) / sigma**2)
        energy = 0.5 * (p * (k @ p)).sum()
        dp, dq = torch.autograd.grad(energy, (p, q), create_graph=True)
        p, q = p - dq / steps, q + dp / steps
    return q


def main():
    torch.set_num_threads(2)
    pairs = np.loadtxt(Path(__file__).with_name("landmarks.csv"), delimiter=",", skiprows=1)
    source, target = torch.tensor(pairs).chunk(2, dim=1)
    momentum = torch.zeros_like(source, requires_grad=True)
    optimizer = torch.optim.LBFGS([momentum], max_iter=100, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        loss = (shoot(source, momentum) - target).square().sum()
        loss.backward()
        return loss

    initial = optimizer.step(closure)
    print(f"Squared landmark error {initial.item():.6f} to {closure().item():.6f}")
    np.save("momentum.npy", momentum.detach().numpy())


if __name__ == "__main__":
    main()
