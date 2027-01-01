"""Minimal adapter between the course server's state interface and Jericho."""

from dataclasses import dataclass

from jericho import FrotzEnv


@dataclass
class State:
    observation: str
    score: int
    moves: int
    done: bool
    reward: int


class TextAdventureEnv:
    def __init__(self, path):
        self.env = FrotzEnv(path)

    def reset(self):
        text, info = self.env.reset()
        return State(text, info["score"], info["moves"], False, 0)

    def step(self, action):
        text, reward, done, info = self.env.step(action)
        return State(text, info["score"], info["moves"], done, reward)
