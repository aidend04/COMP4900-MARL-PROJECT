"""
Tests that the observations reach the codebase's training loop: the config's
wrappers include the codebase's FlattenObservation, which turns each agent's
observation tuple into one flat vector.

These build the environment with the codebase's own make_env, so they need the
codebase (marlbase) installed, and are skipped without it.
"""

from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest
import yaml
from gymnasium import spaces
from omegaconf import DictConfig

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "env" / "heist.yaml"

# The codebase's own env keys from its default.yaml, which ours merge into.
CODEBASE_DEFAULTS = {
    "clear_info": False,
    "observe_id": False,
    "standardise_rewards": False,
}


@pytest.fixture
def codebase_env():
    """
    Fixture for a factory that builds the environment the way run.py does:
    the codebase's make_env with our config merged into its defaults, so the
    config's wrappers are applied.
    """
    envs = pytest.importorskip("marlbase.utils.envs")
    config = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))

    def make(seed=0):
        return envs.make_env(seed, **DictConfig({**CODEBASE_DEFAULTS, **config}))

    return make


def test_the_config_flattens_observations():
    """
    Test that the config asks for the codebase's FlattenObservation wrapper.
    """
    config = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))

    assert config["wrappers"] == ["FlattenObservation"]


def test_each_agent_gets_one_flat_vector(codebase_env):
    """
    Test that every agent's observation is one 1-D vector, as long as its
    whole observation tuple, and that each agent's space now has a shape, which
    ac/train.py reads.
    """
    env = codebase_env()
    raw_spaces = env.unwrapped.observation_space

    obs, _ = env.reset(seed=0)

    assert len(obs) == 3
    for vector, space, raw_space in zip(obs, env.observation_space, raw_spaces):
        assert vector.ndim == 1
        assert space.shape == (spaces.flatdim(raw_space),)
        assert space.contains(vector.astype(space.dtype))


@pytest.mark.parametrize("seed", range(3))
def test_flattening_keeps_every_number(codebase_env, make_env, seed):
    """
    Test that the flat vectors hold exactly the numbers of the tuples, in
    order, at reset and after some steps: flattening changes the shape only.
    """
    wrapped = codebase_env(seed)
    raw = make_env()
    actions = [4, 4, 0]  # STAY, STAY, SILENT

    flat, _ = wrapped.reset(seed=seed)
    tuples, _ = raw.reset(seed=seed)
    for _ in range(5):
        for vector, observation, space in zip(
            flat, tuples, raw.unwrapped.observation_space
        ):
            assert np.array_equal(vector, spaces.flatten(space, observation))
        flat, *_ = wrapped.step(actions)
        tuples, *_ = raw.step(actions)


def test_the_training_loop_can_read_the_spaces(codebase_env):
    """
    Test the line in ac/train.py that crashed before the wrapper:
    envs.observation_space[0].shape[0] on a vector of environments, which
    gives the number of environments.
    """
    envs = gym.vector.SyncVectorEnv([lambda: codebase_env() for _ in range(2)])

    assert envs.observation_space[0].shape[0] == 2
