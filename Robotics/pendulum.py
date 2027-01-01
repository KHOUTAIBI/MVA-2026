"""Train or replay the PPO policy for the two pendulum rollouts in the animation."""
from pathlib import Path

import gymnasium as gym
import numpy as np

WEIGHTS = Path(__file__).with_name("ppo_28672.npz")


def train():
    import torch
    from stable_baselines3 import PPO

    torch.set_num_threads(1)
    with gym.make("InvertedPendulum-v4") as env:
        model = PPO("MlpPolicy", env, seed=42, device="cpu")
        model.learn(total_timesteps=28_672)
    state = model.policy.state_dict()
    np.savez_compressed(WEIGHTS, **{k: v.cpu().numpy() for k, v in state.items()
                                   if k.startswith(("mlp_extractor.policy_net", "action_net"))})


def policy():
    # Deterministic mean of the SB3 Gaussian policy. Store only its actor weights.
    with np.load(WEIGHTS) as weights:
        layers = [(weights[k + ".weight"], weights[k + ".bias"]) for k in
                  ("mlp_extractor.policy_net.0", "mlp_extractor.policy_net.2", "action_net")]

    def predict(observation):
        x = observation.astype(np.float32)
        for w, b in layers[:-1]:
            x = np.tanh(w @ x + b)
        w, b = layers[-1]
        return np.clip(w @ x + b, -3, 3)
    return predict


def rollout(predict, delayed):
    with gym.make("InvertedPendulum-v4") as env:
        env.reset(seed=0)
        # Controlled perturbation for both trials, with the cart and pole at rest.
        env.unwrapped.set_state(np.array([0., .15]), np.zeros(2))
        observation = np.array([0., .15, 0., 0.])
        previous = np.zeros(4)
        control = np.zeros(1, dtype=np.float32)
        states = [observation]
        alpha = env.unwrapped.dt / .2
        for _ in range(1000):
            action = predict(observation)
            control = control + alpha * (action - control) if delayed else action
            state, _, terminated, truncated, _ = env.step(control)
            states.append(state)
            # TP4 DelayWrapper filters the measured state as well as the command.
            previous = previous + alpha * (state - previous)
            observation = previous if delayed else state
            if terminated or truncated:
                break
    return np.array(states)


def compare():
    predict = policy()
    direct, filtered = (rollout(predict, delay) for delay in (False, True))
    print(f"PPO episode lengths: direct {len(direct)-1}, filtered {len(filtered)-1} steps")
    return dict(direct=direct, filtered=filtered)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", action="store_true", help="retrain and replace the actor weights")
    if parser.parse_args().train:
        train()
    compare()
