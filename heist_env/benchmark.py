"""
The random-policy run (card "Environment tests and speed check"): play many
episodes with random valid actions, check nothing crashes, and measure how many
environment steps run per second.

Two random policies are run and reported apart:
    "uniform": every agent picks uniformly from its valid actions
        (info["action_mask"]). Both ground agents start on the exit cell, so
        most episodes end at once with an early exit.
    "no_early_exit": the same, but neither ground agent picks EXIT before the
        thief carries the painting. Episodes then run on to a catch, a timeout
        or (rarely) a win, so the run reaches the rest of the environment.

Run it from the repo root:

    python -m heist_env.benchmark --episodes 1000 --seed 0
"""

import argparse
import time
import warnings
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import gymnasium as gym
import numpy as np


from heist_env.actions import HackerAction, ThiefAction
from heist_env.agents import Agent
from heist_env.env import HeistEnv

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "env" / "heist.yaml"

# The keys the codebase uses itself and does not pass to gym.make.
CODEBASE_KEYS = ("name", "time_limit")

# Each policy's name, and whether it may pick EXIT before the steal.
POLICIES = {"uniform": True, "no_early_exit": False}


@dataclass
class BenchmarkResult:
    """
    What one random-policy run measured.

    Attributes:
        episodes: How many episodes were played to their end.
        steps: How many env.step calls ran, over every episode.
        step_seconds: Wall-clock seconds spent inside env.step.
        reset_seconds: Wall-clock seconds spent inside env.reset.
        outcomes: How many episodes ended with each outcome, keyed by
            info["metrics"]["outcome"] ("win", "caught", "timeout",
            "early_exit").
        steals: How many episodes had the thief carrying the painting at the
            end.
    """

    episodes: int = 0
    steps: int = 0
    step_seconds: float = 0.0
    reset_seconds: float = 0.0
    outcomes: Counter = field(default_factory=Counter)
    steals: int = 0

    @property
    def steps_per_second(self) -> float:
        """
        env.step calls per second of time spent inside env.step.
        """
        return self.steps / self.step_seconds

    @property
    def total_steps_per_second(self) -> float:
        """
        env.step calls per second of time spent in env.step and env.reset
        together: the rate a training loop would see.
        """
        return self.steps / (self.step_seconds + self.reset_seconds)


def load_env_kwargs(path: Path = CONFIG_PATH) -> dict:
    """
    Read the environment config and return the keyword arguments gym.make
    passes to HeistEnv: every key except name and time_limit, as the codebase
    does.

    Parameters:
        path: The env config file.

    Returns:
        dict: The keyword arguments for gym.make.
    """
    import yaml  # A dev dependency, only needed to run this module.

    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    for key in CODEBASE_KEYS:
        config.pop(key)
    return config


def random_actions(
    masks: Sequence[np.ndarray],
    rng: np.random.Generator,
    *,
    early_exit: bool,
    carrying: bool,
) -> list[int]:
    """
    Pick one random valid action per agent.

    Parameters:
        masks: info["action_mask"]: one bool mask per agent, in agent order.
        rng: The generator to draw from.
        early_exit: Whether a ground agent may pick EXIT before the steal.
        carrying: Whether the thief carries the painting.

    Returns:
        list[int]: One action ID per agent, in agent order, as Python ints.
    """

    # Copy action masks for safety
    action_masks = [mask.copy() for mask in masks]

    # Prevent early exit for random policy agents
    if not early_exit and not carrying:
        action_masks[Agent.THIEF.value][ThiefAction.EXIT.value] = False
        action_masks[Agent.HACKER.value][HackerAction.EXIT.value] = False

    # Pick random valid actions for each agent
    actions = [int(rng.choice(np.flatnonzero(mask))) for mask in action_masks]

    return actions


def run_episodes(
    env: gym.Env,
    n_episodes: int,
    *,
    seed: int,
    early_exit: bool,
) -> BenchmarkResult:
    """
    Play n_episodes episodes to their end with random_actions and time them.

    Parameters:
        env: The environment, from gym.make (the wrapper is fine).
        n_episodes: How many episodes to play.
        seed: Seeds the first reset and the action generator. Later resets
            pass no seed, so the environment's own sequence carries on.
        early_exit: Passed on to random_actions.

    Returns:
        BenchmarkResult: The counts and timings.
    """
    # TODO (Ethan, 2.14):
    # 1. Make rng = np.random.default_rng(seed) and an empty BenchmarkResult.
    # 2. For each episode: reset (seed=seed on the first only, no seed after),
    #    timing the call with time.perf_counter() into reset_seconds.
    # 3. Step until terminated or truncated. Each step: pick actions with
    #    random_actions(info["action_mask"], rng, ...), reading carrying from
    #    env.unwrapped.thief_carrying_painting. Time only the env.step call
    #    into step_seconds, so picking actions does not count against the
    #    environment. Count every step.
    # 4. At the episode's end: count info["metrics"]["outcome"] and whether the
    #    thief is carrying, and count the episode.

    rng = np.random.default_rng(seed)
    result = BenchmarkResult()

    # Make sure the env is a HeistEnv (fixes pylance)
    heist = env.unwrapped
    if not isinstance(heist, HeistEnv):
        raise TypeError(f"expected a HeistEnv, got {type(heist).__name__}")

    # Run episodes
    for episode in range(n_episodes):
        # Reset the environment
        reset_start = time.perf_counter()
        obs, info = env.reset(seed=seed if episode == 0 else None)
        reset_end = time.perf_counter()
        result.reset_seconds += reset_end - reset_start

        terminated = False
        truncated = False

        # Step until terminated or truncated
        while not (terminated or truncated):
            carrying = heist.thief_carrying_painting
            actions = random_actions(
                info["action_mask"],
                rng,
                early_exit=early_exit,
                carrying=carrying,
            )

            # time a step only, so picking actions does not count
            step_start = time.perf_counter()
            obs, reward, terminated, truncated, info = env.step(actions)
            step_end = time.perf_counter()
            
            result.step_seconds += step_end - step_start
            result.steps += 1

        # Count the episode's outcome and whether the thief is carrying
        outcome = info["metrics"]["outcome"]
        result.outcomes[outcome] += 1

        if heist.thief_carrying_painting:
            result.steals += 1

        result.episodes += 1

    return result


def format_report(results: dict[str, BenchmarkResult]) -> str:
    """
    Lay out one line per policy: episodes, steps, steps per second (step only
    and with resets) and the outcome counts.

    Parameters:
        results: One BenchmarkResult per policy name.

    Returns:
        str: The report, one line per policy.
    """
    lines = []
    for name, result in results.items():
        outcomes = ", ".join(
            f"{outcome} {count}" for outcome, count in sorted(result.outcomes.items())
        )
        lines.append(
            f"{name}: {result.episodes} episodes, {result.steps} steps, "
            f"{result.steps_per_second:,.0f} steps/s "
            f"({result.total_steps_per_second:,.0f} with resets); "
            f"{outcomes}; steals {result.steals}"
        )
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> None:
    """
    Run every policy in POLICIES on the config's environment and print the
    report.

    Parameters:
        argv: The command-line arguments; None reads sys.argv.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--episodes", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    # gymnasium's passive checker expects one float reward; HeistEnv returns
    # one per agent, as the codebase expects (the same filter as pyproject.toml).
    warnings.filterwarnings(
        "ignore", message=r".*The reward returned by `step\(\)` must be a float"
    )

    kwargs = load_env_kwargs()
    results = {}
    for name, early_exit in POLICIES.items():
        env = gym.make("heist_env:Heist-v0", **kwargs)
        results[name] = run_episodes(
            env, args.episodes, seed=args.seed, early_exit=early_exit
        )
        env.close()
    print(format_report(results))


if __name__ == "__main__":
    main()
