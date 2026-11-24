"""
Tests for the episode metrics wrapper (heist_env/metrics.py): the flat keys,
the wrapper on the real environment, and the codebase's real logger writing
them to its CSV.
"""

from pathlib import Path

import gymnasium as gym
import numpy as np
import pandas as pd
import pytest
import yaml
from limits import ALGORITHM_GAMMA
from omegaconf import DictConfig, OmegaConf

from heist_env.actions import CommunicatorAction, HackerAction, ThiefAction
from heist_env.env import CATCH_KEYS
from heist_env.metrics import OUTCOMES, PREFIX, HeistMetrics, flatten_metrics
from heist_env.radio import MESSAGE_COUNT_KEYS

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "env" / "heist.yaml"

# Every key flatten_metrics gives, without PREFIX.
KEYS = {
    "win",
    "caught",
    "timeout",
    "early_exit",
    "win_steps",
    "alarm_trips",
    "trip_count",
    "thief_sent",
    "thief_dropped",
    "hacker_sent",
    "hacker_dropped",
    "communicator_sent",
    "communicator_dropped",
    "holds",
    "hold_steps",
    "shaping",
    "steal",
    *MESSAGE_COUNT_KEYS,
    *CATCH_KEYS,
}

# The thief walks straight out of the entrance: an early exit on step 1.
EXIT_AT_ONCE = [ThiefAction.EXIT, HackerAction.STAY, CommunicatorAction.SILENT]


def episode_metrics(**changes):
    """
    Return info["metrics"] as HeistEnv._metrics builds it, for a caught
    episode with no messages and no holds, with some values changed.
    """
    metrics = {
        "outcome": "caught",
        "caught": True,
        "timeout": False,
        "steps_to_win": None,
        "alarm_trips": 0,
        "messages_sent": [0, 0, 0],
        "messages_dropped": [0, 0, 0],
        "hold_lengths": [],
        "trip_count": 0,
        "shaping": 0.0,
        "stolen": False,
        "message_counts": {key: 0 for key in MESSAGE_COUNT_KEYS},
        **{key: False for key in CATCH_KEYS},
    }
    metrics.update(changes)
    return metrics


# flatten_metrics


@pytest.mark.parametrize("outcome", OUTCOMES)
def test_every_outcome_gives_the_same_keys(outcome):
    """
    Test that every outcome gives the same keys, all under PREFIX, all
    floats: the CSV logger writes its column names once, from the first row.
    """
    steps = 40 if outcome == "win" else None
    flat = flatten_metrics(episode_metrics(outcome=outcome, steps_to_win=steps))

    assert {key.removeprefix(PREFIX) for key in flat} == KEYS
    assert all(key.startswith(PREFIX) for key in flat)
    assert all(type(value) is float for value in flat.values())


@pytest.mark.parametrize("outcome", OUTCOMES)
def test_the_outcome_is_one_and_the_rest_zero(outcome):
    """
    Test that the episode's outcome is 1.0 and the other three are 0.0, so
    the mean over episodes is each outcome's rate.
    """
    steps = 40 if outcome == "win" else None
    flat = flatten_metrics(episode_metrics(outcome=outcome, steps_to_win=steps))

    for other in OUTCOMES:
        assert flat[PREFIX + other] == float(other == outcome), other


def test_win_steps_is_the_steps_on_a_win_and_zero_otherwise():
    """
    Test win_steps: the steps the win took, and 0.0 when steps_to_win is None,
    so mean(win_steps) / mean(win) is the average steps to win.
    """
    win = flatten_metrics(episode_metrics(outcome="win", steps_to_win=57))
    loss = flatten_metrics(episode_metrics(outcome="timeout"))

    assert win[PREFIX + "win_steps"] == 57.0
    assert loss[PREFIX + "win_steps"] == 0.0


def test_messages_go_to_the_right_agent():
    """
    Test that each agent's sent and dropped counts land on its own keys, in
    Agent order: thief, hacker, communicator.
    """
    flat = flatten_metrics(
        episode_metrics(messages_sent=[5, 7, 11], messages_dropped=[1, 2, 3])
    )

    assert flat[PREFIX + "thief_sent"] == 5.0
    assert flat[PREFIX + "hacker_sent"] == 7.0
    assert flat[PREFIX + "communicator_sent"] == 11.0
    assert flat[PREFIX + "thief_dropped"] == 1.0
    assert flat[PREFIX + "hacker_dropped"] == 2.0
    assert flat[PREFIX + "communicator_dropped"] == 3.0


@pytest.mark.parametrize(
    "lengths, holds, steps", [([], 0.0, 0.0), ([3], 1.0, 3.0), ([3, 5], 2.0, 8.0)]
)
def test_holds_count_and_total_length(lengths, holds, steps):
    """
    Test that holds counts the holds and hold_steps adds up their lengths, so
    mean(hold_steps) / mean(holds) is the mean hold length. No holds gives 0.
    """
    flat = flatten_metrics(episode_metrics(hold_lengths=lengths))

    assert flat[PREFIX + "holds"] == holds
    assert flat[PREFIX + "hold_steps"] == steps


def test_counts_are_copied():
    """
    Test the alarm trip and TRIP counts.
    """
    flat = flatten_metrics(episode_metrics(alarm_trips=4, trip_count=2))

    assert flat[PREFIX + "alarm_trips"] == 4.0
    assert flat[PREFIX + "trip_count"] == 2.0


def test_message_counts_and_catch_details_are_copied():
    """
    Test that each message's count and each catch detail lands on its own key.
    """
    counts = {key: index for index, key in enumerate(MESSAGE_COUNT_KEYS)}
    flat = flatten_metrics(
        episode_metrics(
            message_counts=counts, hacker_caught=True, hacker_caught_holding=True
        )
    )

    for key, count in counts.items():
        assert flat[PREFIX + key] == float(count), key
    for key in CATCH_KEYS:
        expected = float(key in ("hacker_caught", "hacker_caught_holding"))
        assert flat[PREFIX + key] == expected, key


def test_flatten_metrics_reads_the_environments_own_metrics(make_env):
    """
    Test flatten_metrics on the dict HeistEnv really builds, not just the
    test's copy: an early exit on the first step.
    """
    env = make_env()
    env.reset(seed=0)

    *_, info = env.step(EXIT_AT_ONCE)

    flat = flatten_metrics(info["metrics"])
    assert flat[PREFIX + "early_exit"] == 1.0
    assert {key.removeprefix(PREFIX) for key in flat} == KEYS


# The wrapper


def test_the_wrapper_flattens_the_last_step_only(make_env):
    """
    Test HeistMetrics on the real environment: a step that doesn't end the
    episode passes through unchanged, and the last step's info has the flat
    keys instead of metrics, state and action_mask.
    """
    env = HeistMetrics(make_env())
    env.reset(seed=0)

    *_, terminated, _, info = env.step(
        [ThiefAction.STAY, HackerAction.STAY, CommunicatorAction.SILENT]
    )
    assert not terminated
    assert {"action_mask", "state"} <= set(info)
    assert not any(key.startswith(PREFIX) for key in info)

    *_, terminated, _, info = env.step(EXIT_AT_ONCE)
    assert terminated
    assert not {"metrics", "state", "action_mask"} & set(info)
    assert info[PREFIX + "early_exit"] == 1.0


def test_gym_make_alone_keeps_the_metrics_dict(make_env):
    """
    Test that the wrapper is opt-in: gym.make("Heist-v0") still gives
    info["metrics"] as a dict, as CLAUDE.md says and the evaluation reads.
    """
    env = make_env()
    env.reset(seed=0)

    *_, info = env.step(EXIT_AT_ONCE)

    assert isinstance(info["metrics"], dict)


# Through the codebase


@pytest.fixture
def codebase():
    """
    Fixture for the codebase's make_env, squash_info and FileSystemLogger, or
    skip if the codebase is not installed.
    """
    envs = pytest.importorskip("marlbase.utils.envs")
    loggers = pytest.importorskip("marlbase.utils.loggers")
    return envs, loggers


def codebase_env(envs, seed=0):
    """
    Build the environment the way run.py does, with the config's wrappers.
    """
    config = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    defaults = {"clear_info": False, "observe_id": False, "standardise_rewards": False}
    return envs.make_env(
        seed, gamma=ALGORITHM_GAMMA, **DictConfig({**defaults, **config})
    )


def test_the_config_adds_the_wrapper(codebase):
    """
    Test codebase change 10.9: the config's "heist_env.metrics:HeistMetrics"
    entry is found and wraps the environment.
    """
    envs, _ = codebase
    env = codebase_env(envs)

    wrapper, found = env, False
    while isinstance(wrapper, gym.Wrapper):
        found = found or isinstance(wrapper, HeistMetrics)
        wrapper = wrapper.env
    assert found


def finished_episodes(envs, count):
    """
    Return the last-step info of `count` finished episodes of random valid
    actions, from the environment built the way run.py builds it. In training,
    the codebase's vector env passes on exactly this dict as
    info["final_info"], and ac/train.py hands it to the logger.
    """
    env = codebase_env(envs)
    rng = np.random.default_rng(0)
    _, info = env.reset(seed=0)
    finished = []
    while len(finished) < count:
        actions = [
            int(rng.choice(np.flatnonzero(mask))) for mask in info["action_mask"]
        ]
        _, _, terminated, truncated, info = env.step(actions)
        if terminated or truncated:
            finished.append(info)
            _, info = env.reset()
    return finished


def test_the_codebase_logger_writes_the_heist_columns(codebase, tmp_path, monkeypatch):
    """
    Test the card's done-when through the codebase's real logger: finished
    episodes, logged in two windows by FileSystemLogger,
    give a results.csv with a mean_ column per heist key, and both rows line
    up with the header. The win, caught, timeout and early-exit rates add up
    to 1.
    """
    envs, loggers = codebase
    monkeypatch.chdir(tmp_path)
    cfg = OmegaConf.create({"algorithm": {"total_steps": 100}, "seed": 0})
    logger = loggers.FileSystemLogger("heist", cfg)

    for window in range(2):
        infos = finished_episodes(envs, 6)
        infos.append({"updates": window, "environment_steps": 50 * window})
        logger.log_metrics(infos)

    table = pd.read_csv(tmp_path / "results.csv")
    expected = {f"{PREFIX}mean_{key}" for key in KEYS}
    assert expected <= set(table.columns)
    assert len(table) == 2
    assert not table[sorted(expected)].isna().any().any()
    rates = sum(table[f"{PREFIX}mean_{outcome}"] for outcome in OUTCOMES)
    assert np.allclose(rates, 1.0)
    assert not any("state" in column or "action_mask" in column for column in table)
