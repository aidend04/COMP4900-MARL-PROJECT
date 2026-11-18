"""
Tests for the guard switch (card "Add guard on/off switch").

With guard: false no guard spawns, so nobody is caught and alerts go unheard,
but every observation and true-state shape stays the same: the guard channel,
guard_last_reported and the alert queue stay all zero. Alarms still alert and
still cost -0.125. REPORT_GUARD and GUARD_WARNING stay legal and carry no
position. The map rules are unchanged, so the first map matches guard: true.
Later random maps differ, because the guard's spawn and patrol draw from the
same np_random as the map seed.

The baseline map (heist_env/maps/baseline.txt):

    #E########      entrance (0, 1), painting (6, 6), guard start (1, 8)
    #........#      the painting's alarm zone: rows 5 to 7, cols 5 to 7
    #........#
    #..##....#
    #..##....#
    #........#
    #.....P..#
    #........#
    #........#
    ##########
"""

import numpy as np
import pytest

from heist_env.actions import CommunicatorAction as C
from heist_env.actions import HackerAction as H
from heist_env.actions import ThiefAction as T
from heist_env.agents import Agent
from heist_env.comm_map import CHANNELS
from heist_env.observations import (
    GROUND_CHANNELS,
    STATE_CHANNELS,
    STATE_SCALARS,
    message_slot,
)
from heist_env.radio import Message

PAINTING = (6, 6)
# Above the painting's zone.
ABOVE_ZONE = (4, 6)
# The baseline guard's start, and a cell beside it, inside its sight.
GUARD_START = (1, 8)
BESIDE_GUARD = (1, 7)

STEP_COST = 0.001
ALARM = 0.125

QUIET = (T.STAY, H.STAY, C.SILENT)

EVAL_MAPS = (
    "eval_no_alarms",
    "eval_one_alarm_avoidable",
    "eval_one_alarm_unavoidable",
    "eval_one_alarm_unavoidable_large",
    "eval_two_alarms_avoidable",
    "eval_two_alarms_unavoidable",
)


def state_parts(env, state):
    """
    Split a true state into its grids and its alert queue.

    Parameters:
        env: The unwrapped environment.
        state: info["state"].

    Returns:
        (grids, queue): grids of shape (len(STATE_CHANNELS), height, width) and
        the queue of shape (n_max_hall_alarms + 1, 3), each slot (x, y,
        present).
    """
    width, height = env.max_map_size
    n_grid = len(STATE_CHANNELS) * height * width
    slots = env.n_max_hall_alarms + 1
    grids = state[:n_grid].reshape(len(STATE_CHANNELS), height, width)
    queue = state[n_grid : n_grid + slots * 3].reshape(slots, 3)
    return grids, queue


def assert_no_guard_anywhere(env, obs, info):
    """
    Assert that no observation or true state shows a guard: the ground
    windows' guard channel, the communicator's guard_last_reported channel, the
    true state's guard and guard_last_reported grids, its alert queue and its
    guard_pace scalar are all zero.

    Parameters:
        env: The unwrapped environment.
        obs: The observations tuple, in agent order.
        info: The info dict with "state".
    """
    guard_channel = GROUND_CHANNELS.index("guard")
    for agent in (Agent.THIEF, Agent.HACKER):
        assert not obs[agent][0][guard_channel].any()

    reported = obs[Agent.COMMUNICATOR][0][CHANNELS.index("guard_last_reported")]
    assert not reported.any()

    grids, queue = state_parts(env, info["state"])
    assert not grids[STATE_CHANNELS.index("guard")].any()
    assert not grids[STATE_CHANNELS.index("guard_last_reported")].any()
    assert not queue.any()
    pace = STATE_SCALARS.index("guard_pace") - len(STATE_SCALARS)
    assert info["state"][pace] == 0


def assert_rewards(rewards, value):
    """
    Assert that all three agents get the same reward, equal to value.

    Parameters:
        rewards: The rewards step returned.
        value: The expected reward.
    """
    assert len(rewards) == 3
    assert rewards == pytest.approx([value] * 3)


@pytest.fixture
def env(make_env, env_kwargs):
    """
    Fixture for the unwrapped environment on the baseline map with the guard
    off, reset with seed 0.

    Reward shaping and the steal reward are off (shaping_scale 0, rewards.steal
    0), so the reward checks see only the spec's step cost and alarm penalty.
    Both have their own tests in test_reward_shaping.py.
    """
    rewards = {**env_kwargs["rewards"], "steal": 0}
    env = make_env(
        map="baseline", guard=False, shaping_scale=0, rewards=rewards
    ).unwrapped
    env.reset(seed=0)
    return env


# Config.


def test_config_turns_the_guard_on(env_kwargs):
    """
    Test that the config's guard switch is on by default.

    Parameters:
        env_kwargs: The config's environment keys.
    """
    assert env_kwargs["guard"] is True


# Shapes.


def test_spaces_are_the_same(make_env):
    """
    Test the card's "done when": the observation and action spaces are the same
    with the guard on and off.

    Parameters:
        make_env: The environment factory.
    """
    on, off = make_env(), make_env(guard=False)

    assert off.observation_space == on.observation_space
    assert off.action_space == on.action_space


@pytest.mark.parametrize("seed", range(5))
def test_first_observations_and_state_have_the_same_shapes(make_env, seed):
    """
    Test the card's "done when": every observation array, the true state and
    the masks have the same shapes with the guard on and off.

    Parameters:
        make_env: The environment factory.
        seed: The reset seed.
    """
    obs_on, info_on = make_env().reset(seed=seed)
    obs_off, info_off = make_env(guard=False).reset(seed=seed)

    for agent_on, agent_off in zip(obs_on, obs_off):
        for part_on, part_off in zip(agent_on, agent_off):
            assert np.shape(part_off) == np.shape(part_on)
    assert info_off["state"].shape == info_on["state"].shape
    assert info_off["state"].dtype == info_on["state"].dtype
    assert np.shape(info_off["action_mask"]) == np.shape(info_on["action_mask"])


# Maps.


@pytest.mark.parametrize("seed", range(10))
def test_first_map_matches_guard_on(make_env, seed):
    """
    Test that the map rules are unchanged: the same seed gives the same first
    random map, with the same alarms, with the guard on and off. Only the first
    map is checked; later maps differ (see the module docstring).

    Parameters:
        make_env: The environment factory.
        seed: The reset seed.
    """
    on = make_env().unwrapped
    off = make_env(guard=False).unwrapped
    on.reset(seed=seed)
    off.reset(seed=seed)

    np.testing.assert_array_equal(off.grid_map.grid, on.grid_map.grid)
    assert off.alarms.positions == on.alarms.positions
    assert off.T_max == on.T_max


@pytest.mark.parametrize("name", ("baseline",) + EVAL_MAPS)
def test_every_named_map_runs_without_a_guard(make_env, name):
    """
    Test that the baseline and every evaluation map reset and step with the
    guard off, and show no guard.

    Parameters:
        make_env: The environment factory.
        name: The map's file name without .txt.
    """
    wrapped = make_env(map=name, guard=False)
    obs, info = wrapped.reset(seed=0)
    assert_no_guard_anywhere(wrapped.unwrapped, obs, info)

    obs, _, terminated, _, info = wrapped.step(QUIET)
    assert terminated is False
    assert_no_guard_anywhere(wrapped.unwrapped, obs, info)


# Random runs.


@pytest.mark.parametrize("seed", range(5))
def test_random_run_never_shows_or_meets_a_guard(make_env, seed):
    """
    Test a 300-step run of random valid actions on random maps with the guard
    off: observations fit the space, no observation or true state ever shows a
    guard, and no episode ends caught. A finished episode is reset.

    Parameters:
        make_env: The environment factory.
        seed: The seed for the environment and the action choices.
    """
    wrapped = make_env(guard=False)
    env = wrapped.unwrapped
    rng = np.random.default_rng(seed)
    obs, info = wrapped.reset(seed=seed)
    assert_no_guard_anywhere(env, obs, info)

    for _ in range(300):
        actions = [
            int(rng.choice(np.flatnonzero(mask))) for mask in info["action_mask"]
        ]
        obs, rewards, terminated, _, info = wrapped.step(actions)

        assert env.observation_space.contains(obs)
        assert np.all((info["state"] >= 0) & (info["state"] <= 1))
        assert_no_guard_anywhere(env, obs, info)

        if terminated:
            assert info["metrics"]["outcome"] != "caught"
            assert info["metrics"]["caught"] is False
            obs, info = wrapped.reset()


def test_same_seed_same_actions_same_episode(make_env):
    """
    Test that with the guard off, the same seed and the same actions give the
    same episode.

    Parameters:
        make_env: The environment factory.
    """
    runs = []
    for _ in range(2):
        wrapped = make_env(guard=False)
        rng = np.random.default_rng(3)
        _, info = wrapped.reset(seed=3)
        states = [info["state"]]
        for _ in range(50):
            actions = [
                int(rng.choice(np.flatnonzero(mask))) for mask in info["action_mask"]
            ]
            _, _, terminated, _, info = wrapped.step(actions)
            states.append(info["state"])
            if terminated:
                _, info = wrapped.reset()
        runs.append(np.stack(states))

    np.testing.assert_array_equal(runs[0], runs[1])


# Catching.


def test_guard_on_catches_beside_its_start(make_env):
    """
    Control for the next test: with the guard on, a thief beside the baseline
    guard's start is caught on the first step.

    Parameters:
        make_env: The environment factory.
    """
    env = make_env(map="baseline").unwrapped
    env.reset(seed=0)
    env.thief_position = BESIDE_GUARD

    _, _, terminated, _, info = env.step(QUIET)

    assert terminated is True
    assert info["metrics"]["outcome"] == "caught"


def test_nobody_is_caught_until_the_timeout(env):
    """
    Test that with the guard off, a thief parked beside where the guard would
    start is never caught: the episode runs to T_max and ends in a timeout.

    Parameters:
        env: The baseline environment with the guard off.
    """
    env.thief_position = BESIDE_GUARD
    env.hacker_position = GUARD_START

    for _ in range(env.T_max - 1):
        _, rewards, terminated, _, _ = env.step(QUIET)
        assert terminated is False
        assert_rewards(rewards, -STEP_COST)

    _, _, terminated, _, info = env.step(QUIET)
    assert terminated is True
    assert info["metrics"]["outcome"] == "timeout"
    assert info["metrics"]["caught"] is False


# Alarms.


def test_alarm_still_alerts_and_costs(env):
    """
    Test that with the guard off, the thief entering an armed zone still
    alerts and still costs -0.125, and the episode goes on.

    Parameters:
        env: The baseline environment with the guard off.
    """
    env.thief_position = ABOVE_ZONE
    _, rewards, terminated, _, info = env.step((T.DOWN, H.STAY, C.SILENT))

    assert terminated is False
    assert_rewards(rewards, -STEP_COST - ALARM)
    assert env.alarms.alerts == [PAINTING]

    grids, queue = state_parts(env, info["state"])
    assert grids[STATE_CHANNELS.index("alarm_zone_alert")].any()
    assert not queue.any()


def test_trip_still_works(env):
    """
    Test that with the guard off, a hacker TRIP inside a zone is still allowed
    and still alerts, with no -0.125 and no catch.

    Parameters:
        env: The baseline environment with the guard off.
    """
    env.hacker_position = PAINTING
    info = env._make_info()
    assert info["action_mask"][Agent.HACKER][H.TRIP]

    _, rewards, terminated, _, _ = env.step((T.STAY, H.TRIP, C.SILENT))

    assert terminated is False
    assert_rewards(rewards, -STEP_COST)
    assert env.alarms.alerts == [PAINTING]


# Radio.


def test_report_guard_is_legal_and_carries_no_position(env):
    """
    Test that with the guard off, REPORT_GUARD is still in both ground agents'
    masks, and reaches the communicator with no position. The communicator's
    guard_last_reported stays empty.

    Parameters:
        env: The baseline environment with the guard off.
    """
    info = env._make_info()
    assert info["action_mask"][Agent.THIEF][T.REPORT_GUARD]
    assert info["action_mask"][Agent.HACKER][H.REPORT_GUARD]

    obs, *_ = env.step((T.REPORT_GUARD, H.REPORT_GUARD, C.SILENT))
    thief_slot, hacker_slot = obs[Agent.COMMUNICATOR][2]
    expected = message_slot(
        Message.REPORT_GUARD, None, env.comm_map.offset, env.max_map_size
    )

    np.testing.assert_array_equal(thief_slot, expected)
    np.testing.assert_array_equal(hacker_slot, expected)
    assert env.comm_map.guard_last_reported is None


@pytest.mark.parametrize(
    "action, receiver",
    [(C.GUARD_WARNING_THIEF, Agent.THIEF), (C.GUARD_WARNING_HACKER, Agent.HACKER)],
)
def test_guard_warning_is_legal_and_carries_no_position(env, action, receiver):
    """
    Test that with the guard off, GUARD_WARNING to either ground agent is
    still in the communicator's mask, and arrives with no position.

    Parameters:
        env: The baseline environment with the guard off.
        action: The communicator's GUARD_WARNING action.
        receiver: The agent it goes to.
    """
    info = env._make_info()
    assert info["action_mask"][Agent.COMMUNICATOR][action]

    obs, *_ = env.step((T.STAY, H.STAY, action))
    expected = message_slot(
        Message.GUARD_WARNING, None, env.comm_map.offset, env.max_map_size
    )

    np.testing.assert_array_equal(obs[receiver][2], expected)


# Rendering.


def test_render_without_a_guard(make_env):
    """
    Test that a frame renders with the guard off, at the same size as with the
    guard on.

    Parameters:
        make_env: The environment factory.
    """
    pytest.importorskip("PIL")
    on = make_env(map="baseline", render_mode="rgb_array")
    off = make_env(map="baseline", guard=False, render_mode="rgb_array")
    on.reset(seed=0)
    off.reset(seed=0)

    frame = off.render()

    assert frame is not None
    assert frame.shape == on.render().shape
    assert frame.dtype == np.uint8
