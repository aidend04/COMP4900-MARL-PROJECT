from pathlib import Path

import gymnasium as gym
import pytest
import yaml
from limits import LIMITS
from omegaconf import DictConfig

import heist_env  # noqa: F401
from heist_env.grid_map import load_baseline_map

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "env" / "heist.yaml"

# The keys the codebase uses itself and does not pass to gym.make.
CODEBASE_KEYS = ("name", "time_limit", "time_limit_wrapper", "wrappers")


@pytest.fixture
def baseline():
    """
    Fixture to load the baseline map for testing.
    """
    return load_baseline_map(**LIMITS)


@pytest.fixture
def env_kwargs():
    """
    Fixture for the keyword arguments gym.make passes to HeistEnv: every key in
    configs/env/heist.yaml except name, time_limit, time_limit_wrapper and
    wrappers.
    """
    config = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    for key in CODEBASE_KEYS:
        config.pop(key)
    return config


@pytest.fixture
def make_env(env_kwargs):
    """
    Fixture for a factory that builds the environment the way the codebase
    does: gym.make with the config as a Hydra DictConfig, so lists arrive as
    ListConfig. Keyword arguments override config keys.

    The factory returns the gym.make wrapper, so gymnasium's passive checker
    runs on reset and step. Use .unwrapped to read the environment's state.
    """

    def make(**overrides):
        config = {**env_kwargs, **overrides}
        return gym.make("heist_env:Heist-v0", **DictConfig(config))

    return make
