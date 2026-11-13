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

Add --workers N to split each policy's episodes across N processes, one per
CPU core. With one worker (the default) a seed always gives the same steps and
outcomes. With N workers each worker gets its own seed drawn from --seed, so a
run repeats exactly only with the same --seed and --workers.
"""

import argparse
import time
import warnings
from collections import Counter
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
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
CODEBASE_KEYS = ("name", "time_limit", "time_limit_wrapper", "wrappers")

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
        wall_seconds: Wall-clock seconds the whole run took, from start to
            finish. With several workers, step_seconds and reset_seconds add
            up every worker's time, so only this one shows the real speed-up.
            0 when not measured.
    """

    episodes: int = 0
    steps: int = 0
    step_seconds: float = 0.0
    reset_seconds: float = 0.0
    outcomes: Counter = field(default_factory=Counter)
    steals: int = 0
    wall_seconds: float = 0.0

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

    @property
    def wall_steps_per_second(self) -> float:
        """
        env.step calls per second of wall-clock time, over every worker
        together: the rate the whole machine reaches.
        """
        return self.steps / self.wall_seconds

    def merge(self, other: "BenchmarkResult") -> "BenchmarkResult":
        """
        Add another worker's counts and times to this result's.

        Parameters:
            other: The other worker's result.

        Returns:
            BenchmarkResult: A new result with both sets of counts and times
            added. wall_seconds is left at 0, for the caller to time.
        """
        return BenchmarkResult(
            episodes=self.episodes + other.episodes,
            steps=self.steps + other.steps,
            step_seconds=self.step_seconds + other.step_seconds,
            reset_seconds=self.reset_seconds + other.reset_seconds,
            outcomes=self.outcomes + other.outcomes,
            steals=self.steals + other.steals,
        )


def load_env_kwargs(path: Path = CONFIG_PATH) -> dict:
    """
    Read the environment config and return the keyword arguments gym.make
    passes to HeistEnv: every key except name, time_limit, time_limit_wrapper
    and wrappers, as the codebase does.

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
        action_masks[Agent.THIEF][ThiefAction.EXIT] = False
        action_masks[Agent.HACKER][HackerAction.EXIT] = False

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
        _, info = env.reset(seed=seed if episode == 0 else None)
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
            _, _, terminated, truncated, info = env.step(actions)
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


def worker_seeds(seed: int, workers: int) -> list[int]:
    """
    Give each worker its own seed.

    One worker keeps seed itself, so a one-worker run matches a run from
    before workers existed. Several workers get seeds spawned from seed by
    numpy's SeedSequence, so they never share a seed with each other or with
    the workers of a run on a nearby seed (seed + 1 would).

    Parameters:
        seed: The run's seed, from --seed.
        workers: How many workers.

    Returns:
        list[int]: One seed per worker.
    """
    if workers == 1:
        return [seed]
    children = np.random.SeedSequence(seed).spawn(workers)
    return [int(child.generate_state(1)[0]) for child in children]


def split_episodes(n_episodes: int, workers: int) -> list[int]:
    """
    Split n_episodes as evenly as possible over the workers; the first ones
    take one extra when it does not divide.

    Parameters:
        n_episodes: How many episodes in total.
        workers: How many workers.

    Returns:
        list[int]: Each worker's episode count, adding up to n_episodes.
    """
    share, extra = divmod(n_episodes, workers)
    return [share + (1 if worker < extra else 0) for worker in range(workers)]


def run_worker(
    kwargs: dict, n_episodes: int, seed: int, early_exit: bool
) -> BenchmarkResult:
    """
    One worker's share of a run: build its own environment, play its episodes
    and close it. A top-level function, so another process can run it.

    Parameters:
        kwargs: The keyword arguments for gym.make, from load_env_kwargs.
        n_episodes: How many episodes this worker plays.
        seed: This worker's seed.
        early_exit: Passed on to run_episodes.

    Returns:
        BenchmarkResult: This worker's counts and timings.
    """
    _ignore_reward_warning()
    env = gym.make("heist_env:Heist-v0", **kwargs)
    try:
        return run_episodes(env, n_episodes, seed=seed, early_exit=early_exit)
    finally:
        env.close()


def run_policy(
    kwargs: dict,
    n_episodes: int,
    *,
    seed: int,
    early_exit: bool,
    workers: int,
    executor: Optional[ProcessPoolExecutor] = None,
) -> BenchmarkResult:
    """
    Play one policy's n_episodes, split over workers, and time the whole run.

    Parameters:
        kwargs: The keyword arguments for gym.make.
        n_episodes: How many episodes in total.
        seed: The run's seed; see worker_seeds.
        early_exit: Passed on to run_episodes.
        workers: How many workers. Without an executor they run one after
            another in this process (the tests use this).
        executor: The process pool that runs the workers side by side.

    Returns:
        BenchmarkResult: Every worker's results added up, with wall_seconds
        set to the run's wall-clock time.
    """
    start = time.perf_counter()

    # Workers with no episodes (more workers than episodes) are left out.
    shares = [
        (count, worker_seed)
        for count, worker_seed in zip(
            split_episodes(n_episodes, workers), worker_seeds(seed, workers)
        )
        if count > 0
    ]

    if executor is None:
        parts = [run_worker(kwargs, n, s, early_exit) for n, s in shares]
    else:
        futures = [
            executor.submit(run_worker, kwargs, n, s, early_exit) for n, s in shares
        ]
        parts = [future.result() for future in futures]

    result = BenchmarkResult()
    for part in parts:
        result = result.merge(part)
    result.wall_seconds = time.perf_counter() - start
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
            + (
                f"; {result.wall_seconds:,.1f} s wall, "
                f"{result.wall_steps_per_second:,.0f} steps/s overall"
                if result.wall_seconds > 0
                else ""
            )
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
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="processes to split each policy's episodes over (default 1)",
    )
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be at least 1")

    _ignore_reward_warning()

    kwargs = load_env_kwargs()
    results = {}

    # One pool for both policies, so the processes start only once.
    executor = ProcessPoolExecutor(args.workers) if args.workers > 1 else None
    try:
        for name, early_exit in POLICIES.items():
            results[name] = run_policy(
                kwargs,
                args.episodes,
                seed=args.seed,
                early_exit=early_exit,
                workers=args.workers,
                executor=executor,
            )
    finally:
        if executor is not None:
            executor.shutdown()
    print(format_report(results))


def _ignore_reward_warning() -> None:
    """
    gymnasium's passive checker expects one float reward; HeistEnv returns one
    per agent, as the codebase expects (the same filter as pyproject.toml).
    Each worker process calls it too, since filters do not cross processes.
    """
    warnings.filterwarnings(
        "ignore", message=r".*The reward returned by `step\(\)` must be a float"
    )


if __name__ == "__main__":
    main()
