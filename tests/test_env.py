from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest
import yaml
from omegaconf import DictConfig

import heist_env  # noqa: F401
from heist_env.actions import CommunicatorAction, HackerAction, ThiefAction
from heist_env.agents import Agent
from heist_env.alarms import Alarms, alarm_radius
from heist_env.comm_map import CommunicatorMap
from heist_env.env import HeistEnv
from heist_env.frame import frame_offset
from heist_env.grid_map import load_baseline_map
from heist_env.observations import communicator_observation, ground_observation
from heist_env.radio import Message

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "env" / "heist.yaml"

# The keys the codebase uses itself and does not pass to gym.make.
CODEBASE_KEYS = ("name", "time_limit")


@pytest.fixture
def env_kwargs():
    """
    Fixture for the keyword arguments gym.make passes to HeistEnv: every key in
    configs/env/heist.yaml except name and time_limit.
    """
    config = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    for key in CODEBASE_KEYS:
        config.pop(key)
    return config


@pytest.fixture
def env(env_kwargs):
    """
    Fixture for a HeistEnv built the way the codebase builds it: gym.make with
    the config as a Hydra DictConfig, so lists arrive as ListConfig.
    """
    return gym.make("heist_env:Heist-v0", **DictConfig(env_kwargs)).unwrapped


def test_gym_make_builds_heist_env(env):
    """
    Test that gym.make with the real config builds a HeistEnv. gym.make also
    runs gymnasium's passive checker, which fails without both spaces.

    Parameters:
        env: The environment from gym.make.
    """
    assert isinstance(env, HeistEnv)


def test_n_agents_is_three(env):
    """
    Test that n_agents is 3, which the codebase's wrappers read.

    Parameters:
        env: The environment from gym.make.
    """
    assert env.n_agents == len(Agent) == 3


def test_action_space_has_one_discrete_per_agent(env):
    """
    Test that the action space is one Discrete per agent, in agent order,
    sized by that agent's action enum (10, 12, 10).

    Parameters:
        env: The environment from gym.make.
    """
    assert isinstance(env.action_space, gym.spaces.Tuple)
    assert [space.n for space in env.action_space] == [
        len(ThiefAction),
        len(HackerAction),
        len(CommunicatorAction),
    ]
    assert [space.n for space in env.action_space] == [10, 12, 10]


@pytest.mark.parametrize(
    "agent, shapes",
    [
        (Agent.THIEF, [(8, 5, 5), (5,), (13,)]),
        (Agent.HACKER, [(8, 5, 5), (5,), (13,)]),
        (Agent.COMMUNICATOR, [(7, 12, 16), (1,), (2, 13)]),
    ],
)
def test_observation_space_shapes(env, agent, shapes):
    """
    Test each agent's observation space against the layout in CLAUDE.md:
    three float32 Boxes in [0, 1] of the given shapes. The communicator's grid
    is (channels, height, width), so a 16x12 frame gives (7, 12, 16).

    Parameters:
        env: The environment from gym.make.
        agent: The agent to check.
        shapes: The expected shape of each of its three Boxes.
    """
    space = env.observation_space[agent]

    assert isinstance(space, gym.spaces.Tuple)
    assert [box.shape for box in space] == shapes
    for box in space:
        assert box.dtype == np.float32
        assert np.all(box.low == 0) and np.all(box.high == 1)


def test_observation_space_has_three_agents(env):
    """
    Test that the observation space is a Tuple with one entry per agent.

    Parameters:
        env: The environment from gym.make.
    """
    assert isinstance(env.observation_space, gym.spaces.Tuple)
    assert len(env.observation_space) == env.n_agents


def test_observation_space_contains_real_observations(env):
    """
    Test that observations built by the real builders, on the baseline map at
    the start of an episode, fit the observation space.

    Parameters:
        env: The environment from gym.make.
    """
    grid_map = load_baseline_map(
        env.painting_min_distance,
        env.min_map_size,
        env.max_map_size,
        env.n_max_hall_alarms,
    )
    radius = alarm_radius(
        grid_map.width,
        grid_map.height,
        small=env.alarm_radius_small,
        large=env.alarm_radius_large,
        max_side=env.alarm_radius_max_side,
    )
    alarms = Alarms(grid_map, radius)
    comm_map = CommunicatorMap.from_grid_map(grid_map, env.max_map_size)
    offset = frame_offset(grid_map.grid.shape, env.max_map_size)
    start = grid_map.entrance
    nothing = (Message.NONE, None)

    ground = ground_observation(
        grid_map.grid,
        alarms,
        start,
        start,
        grid_map.guard_start,
        False,
        False,
        nothing,
        0.0,
        offset,
        env.max_map_size,
        env.ground_observation_window,
    )
    communicator = communicator_observation(
        comm_map, start, start, nothing, nothing, 0.0, env.max_map_size
    )

    assert env.observation_space.contains((ground, ground, communicator))


def test_agents_do_not_share_boxes(env):
    """
    Test that the thief and the hacker each get their own Boxes, since a Box
    keeps its own sampling rng.

    Parameters:
        env: The environment from gym.make.
    """
    thief, hacker, _ = env.observation_space

    for thief_box, hacker_box in zip(thief, hacker):
        assert thief_box is not hacker_box


def test_every_config_key_is_stored(env, env_kwargs):
    """
    Test that every config key is stored on the environment under its own
    name, with the config's value.

    Parameters:
        env: The environment from gym.make.
        env_kwargs: The config keys passed to it.
    """
    for key, value in env_kwargs.items():
        stored = getattr(env, key)
        if isinstance(value, list):
            assert stored == tuple(value), key
        elif isinstance(value, dict):
            assert dict(stored) == value, key
        else:
            assert stored == value, key


def test_hydra_lists_are_stored_as_tuples(env):
    """
    Test that the list keys, which Hydra passes as ListConfig, are stored as
    plain tuples.

    Parameters:
        env: The environment from gym.make.
    """
    assert env.min_map_size == (10, 10)
    assert env.max_map_size == (16, 12)
    assert env.guard_search_pace == (1, 2)
    for value in (env.min_map_size, env.max_map_size, env.guard_search_pace):
        assert type(value) is tuple


def test_rewards_read_by_key(env):
    """
    Test that each reward can be read as rewards["name"], which works on a
    plain dict and on Hydra's DictConfig.

    Parameters:
        env: The environment from gym.make.
    """
    assert env.rewards["win"] == 1
    assert env.rewards["caught"] == -1
    assert env.rewards["timeout"] == -1
    assert env.rewards["early_exit"] == -2
    assert env.rewards["safe_exit"] == 0
    assert env.rewards["alarm_triggered"] == -0.25


def test_render_mode_defaults_to_none(env_kwargs):
    """
    Test that render_mode defaults to None, and that the value gym.make passes
    is stored.

    Parameters:
        env_kwargs: The config keys.
    """
    assert HeistEnv(**env_kwargs).render_mode is None
    assert HeistEnv(**env_kwargs, render_mode="rgb_array").render_mode == "rgb_array"


def test_missing_key_raises(env_kwargs):
    """
    Test that a config without a key raises at construction, instead of
    storing None and failing later.

    Parameters:
        env_kwargs: The config keys.
    """
    del env_kwargs["step_cost"]

    with pytest.raises(TypeError, match="step_cost"):
        HeistEnv(**env_kwargs)


def test_unknown_key_raises(env_kwargs):
    """
    Test that a misspelled config key raises at construction.

    Parameters:
        env_kwargs: The config keys.
    """
    env_kwargs["step_cots"] = env_kwargs.pop("step_cost")

    with pytest.raises(TypeError, match="step_cots"):
        HeistEnv(**env_kwargs)


def test_arguments_are_keyword_only(env_kwargs):
    """
    Test that the config can't be passed by position, so a reordered argument
    list can never swap two values.

    Parameters:
        env_kwargs: The config keys.
    """
    with pytest.raises(TypeError):
        HeistEnv(*env_kwargs.values())


def test_window_size_follows_config(env_kwargs):
    """
    Test that the ground window's shape comes from ground_observation_window,
    not a hardcoded 5.

    Parameters:
        env_kwargs: The config keys.
    """
    env_kwargs["ground_observation_window"] = 7
    env = HeistEnv(**env_kwargs)

    assert env.observation_space[Agent.THIEF][0].shape == (8, 7, 7)
    assert env.observation_space[Agent.HACKER][0].shape == (8, 7, 7)


def test_frame_size_follows_config(env_kwargs):
    """
    Test that the communicator's grid comes from max_map_size, as (height,
    width), not a hardcoded 16x12.

    Parameters:
        env_kwargs: The config keys.
    """
    env_kwargs["max_map_size"] = [14, 11]
    env = HeistEnv(**env_kwargs)

    assert env.observation_space[Agent.COMMUNICATOR][0].shape == (7, 11, 14)
