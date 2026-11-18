"""
Tests for HeistEnv.reset (card "Step function and reset").

The tests read the episode's state through these attributes, which reset sets:
grid_map, alarms, guard, comm_map, thief_position, hacker_position, t and T_max.
"""

import shutil
from importlib import resources
from math import ceil

import numpy as np
import pytest

from heist_env.actions import CommunicatorAction, HackerAction, ThiefAction
from heist_env.agents import Agent
from heist_env.alarms import AlarmState
from heist_env.comm_map import CHANNELS
from heist_env.grid_map import bfs_distances
from heist_env.observations import GROUND_SCALARS, true_state_size
from heist_env.radio import Message, is_visible
from heist_env.tiles import Tile

# The baseline map (heist_env/maps/baseline.txt): entrance (0, 1), guard start
# (1, 8), 61 cells that are not walls, so T_max = 2 * 61 + ceil(61 / 4) = 138.
BASELINE_ENTRANCE = (0, 1)
BASELINE_GUARD_START = (1, 8)
BASELINE_T_MAX = 138

# A map file copied from the baseline map, for the named-map tests.
NAMED_MAP = "_test_named_map"


def assert_observations_equal(a, b):
    """
    Assert that two observation tuples hold the same arrays.

    Parameters:
        a: The first observation tuple, in agent order.
        b: The second.
    """
    assert len(a) == len(b)
    for agent_a, agent_b in zip(a, b):
        for array_a, array_b in zip(agent_a, agent_b):
            np.testing.assert_array_equal(array_a, array_b)


def slot_message(slot):
    """
    Return the Message a message slot holds (the index of its one-hot).

    Parameters:
        slot: A message slot of MESSAGE_SLOT_SIZE floats.
    """
    return Message(int(np.argmax(slot[: len(Message)])))


@pytest.fixture
def named_map(monkeypatch, tmp_path):
    """
    Fixture for a map file in heist_env/maps that is not the baseline map. The
    working folder is moved to an empty temporary folder, as Hydra does, so the
    file must be found in the package, not by a relative path.
    """
    maps = resources.files("heist_env.maps")
    target = maps.joinpath(f"{NAMED_MAP}.txt")
    shutil.copyfile(maps.joinpath("baseline.txt"), target)
    monkeypatch.chdir(tmp_path)
    yield NAMED_MAP
    target.unlink()


def test_reset_returns_observations_and_info(make_env):
    """
    Test that reset returns (observations, info): the observations fit the
    observation space, and info holds one mask per agent, each padded to 12,
    and the true state.

    Parameters:
        make_env: The environment factory.
    """
    env = make_env()
    obs, info = env.reset(seed=0)
    unwrapped = env.unwrapped

    assert isinstance(obs, tuple)
    assert unwrapped.observation_space.contains(obs)
    assert [len(mask) for mask in info["action_mask"]] == [12, 12, 12]
    assert info["state"].shape == (
        true_state_size(unwrapped.max_map_size, unwrapped.n_max_hall_alarms),
    )
    assert info["state"].dtype == np.float32


def test_reset_without_seed_on_a_new_env(make_env):
    """
    Test that reset() with no seed works on a new environment. Gymnasium
    allows this, and the tests and scripts call it.

    Parameters:
        make_env: The environment factory.
    """
    obs, _ = make_env().reset()

    assert len(obs) == 3


def test_same_seed_same_start(make_env):
    """
    Test that two resets with the same seed give the same map, guard start,
    observations and true state.

    Parameters:
        make_env: The environment factory.
    """
    a, b = make_env(), make_env()
    obs_a, info_a = a.reset(seed=11)
    obs_b, info_b = b.reset(seed=11)

    assert a.unwrapped.grid_map == b.unwrapped.grid_map
    assert a.unwrapped.guard.position == b.unwrapped.guard.position
    assert_observations_equal(obs_a, obs_b)
    np.testing.assert_array_equal(info_a["state"], info_b["state"])


def test_different_seeds_give_different_maps(make_env):
    """
    Test that different seeds give different random maps.

    Parameters:
        make_env: The environment factory.
    """
    env = make_env()
    maps = set()
    for seed in range(5):
        env.reset(seed=seed)
        maps.add(env.unwrapped.grid_map)

    assert len(maps) == 5


def test_unseeded_resets_give_new_maps(make_env):
    """
    Test that reset() with no seed, as the codebase calls it after every
    episode, gives a new random map each time.

    Parameters:
        make_env: The environment factory.
    """
    env = make_env()
    env.reset(seed=0)
    maps = {env.unwrapped.grid_map}
    for _ in range(5):
        env.reset()
        maps.add(env.unwrapped.grid_map)

    assert len(maps) == 6


def test_first_seed_fixes_the_sequence(make_env):
    """
    Test that the first seed fixes every later unseeded episode: two
    environments seeded the same give the same maps and guard starts.

    Parameters:
        make_env: The environment factory.
    """
    a, b = make_env(), make_env()
    a.reset(seed=7)
    b.reset(seed=7)
    for _ in range(3):
        a.reset()
        b.reset()
        assert a.unwrapped.grid_map == b.unwrapped.grid_map
        assert a.unwrapped.guard.position == b.unwrapped.guard.position


def test_reset_seeds_np_random(make_env):
    """
    Test that reset(seed) seeds gymnasium's np_random (super().reset), which
    step uses for the guard's patrol. Two environments reset with the same
    seed must leave np_random in the same state.

    Parameters:
        make_env: The environment factory.
    """
    a, b, c = make_env(), make_env(), make_env()
    a.reset(seed=3)
    b.reset(seed=3)
    c.reset(seed=4)

    state_a = a.unwrapped.np_random.bit_generator.state
    assert state_a == b.unwrapped.np_random.bit_generator.state
    assert state_a != c.unwrapped.np_random.bit_generator.state


def test_baseline_start(make_env):
    """
    Test the start on the baseline map: both ground agents on the entrance,
    the guard on its fixed start, and T_max from the map's 61 open cells.

    Parameters:
        make_env: The environment factory.
    """
    env = make_env(map="baseline")
    for seed in range(3):
        env.reset(seed=seed)
        unwrapped = env.unwrapped

        assert unwrapped.thief_position == BASELINE_ENTRANCE
        assert unwrapped.hacker_position == BASELINE_ENTRANCE
        assert unwrapped.guard.position == BASELINE_GUARD_START
        assert unwrapped.T_max == BASELINE_T_MAX


def test_named_map_loads_from_the_package(make_env, named_map, baseline):
    """
    Test that a map named in the config is loaded from heist_env/maps by name,
    even when the working folder is elsewhere (Hydra changes into the run's
    output folder).

    Parameters:
        make_env: The environment factory.
        named_map: The name of a map file copied from the baseline map.
        baseline: The baseline map.
    """
    env = make_env(map=named_map)
    env.reset(seed=0)

    np.testing.assert_array_equal(env.unwrapped.grid_map.grid, baseline.grid)


def test_named_map_spawns_the_guard_at_random(make_env, named_map):
    """
    Test that on a named map other than the baseline, the guard spawns at
    random, at least guard_spawn_min_distance steps from the entrance.

    Parameters:
        make_env: The environment factory.
        named_map: The name of a map file copied from the baseline map.
    """
    env = make_env(map=named_map)
    starts = set()
    for seed in range(20):
        env.reset(seed=seed)
        unwrapped = env.unwrapped
        distances = bfs_distances(unwrapped.grid_map.grid, unwrapped.grid_map.entrance)
        assert distances[unwrapped.guard.position] >= (
            unwrapped.guard_spawn_min_distance
        )
        starts.add(unwrapped.guard.position)

    assert len(starts) > 1


def test_missing_named_map_raises(make_env):
    """
    Test that a map name with no file raises FileNotFoundError.

    Parameters:
        make_env: The environment factory.
    """
    with pytest.raises(FileNotFoundError):
        make_env(map="no_such_map").reset(seed=0)


@pytest.mark.parametrize("seed", range(10))
def test_t_max_from_open_cells(make_env, seed):
    """
    Test T_max = 2N + ceil(N / 4) on random maps, where N is the number of
    cells that are not walls, and that it is a Python int.

    Parameters:
        make_env: The environment factory.
        seed: The reset seed.
    """
    env = make_env()
    env.reset(seed=seed)
    unwrapped = env.unwrapped
    n = int((unwrapped.grid_map.grid != Tile.WALL).sum())

    assert unwrapped.T_max == 2 * n + ceil(n / 4)
    assert type(unwrapped.T_max) is int


def test_first_observation_values(make_env):
    """
    Test the first observations: tau is 0, every message slot reads NONE, and
    the communicator knows no alarm and no guard position.

    Parameters:
        make_env: The environment factory.
    """
    obs, _ = make_env().reset(seed=0)
    thief, hacker, communicator = obs
    tau = GROUND_SCALARS.index("tau")

    for ground in (thief, hacker):
        assert ground[1][tau] == 0
        assert ground[1][GROUND_SCALARS.index("carrying")] == 0
        assert ground[1][GROUND_SCALARS.index("holding")] == 0
        assert slot_message(ground[2]) == Message.NONE

    assert communicator[1][0] == 0
    for slot in communicator[2]:
        assert slot_message(slot) == Message.NONE
    assert not communicator[0][CHANNELS.index("known_alarm")].any()
    assert not communicator[0][CHANNELS.index("guard_last_reported")].any()


def test_reset_clears_the_last_episode(make_env):
    """
    Test that nothing from the last episode stays after reset: a known alarm,
    a guard position, a disabled alarm, a queued alert, a carried painting, an
    exit, a message on a line, or a metric count. The metrics are compared on
    an early exit right after the reset.

    Parameters:
        make_env: The environment factory.
    """
    fresh = make_env()
    fresh_obs, fresh_info = fresh.reset(seed=5)

    env = make_env()
    env.reset(seed=5)
    unwrapped = env.unwrapped
    unwrapped.comm_map.write_alarm(unwrapped.alarms.positions[0])
    unwrapped.comm_map.write_guard(unwrapped.guard.position)
    unwrapped.alarms.states[0] = AlarmState.DISABLED
    unwrapped.guard.queue.append(unwrapped.alarms.positions[0])
    unwrapped.thief_carrying_painting = True
    unwrapped.thief_exited = True
    unwrapped.hacker_exited = True
    unwrapped.thief_line = (Message.WAIT, None)
    unwrapped.hacker_line = (Message.WAIT, None)
    unwrapped.communicator_lines = ((Message.DROPPED, None), (Message.DROPPED, None))
    unwrapped.metrics["alarm_trips"] = 3
    unwrapped.metrics["messages_sent"][0] = 4
    unwrapped.metrics["messages_dropped"][2] = 1
    unwrapped.metrics["trip_count"] = 2
    unwrapped.metrics["hold_lengths"].append(5)
    unwrapped.metrics["current_hold"] = 2
    unwrapped.t = 50

    obs, info = env.reset(seed=5)

    assert_observations_equal(obs, fresh_obs)
    np.testing.assert_array_equal(info["state"], fresh_info["state"])
    assert unwrapped.t == 0

    early_exit = (ThiefAction.EXIT, HackerAction.STAY, CommunicatorAction.SILENT)
    *_, fresh_end = fresh.step(early_exit)
    *_, end = env.step(early_exit)
    assert end["metrics"] == fresh_end["metrics"]
    assert end["metrics"]["messages_sent"] == [0, 0, 0]
    assert end["metrics"]["hold_lengths"] == []


def test_first_masks(make_env):
    """
    Test the first masks: both ground agents start on the exit, but EXIT is
    masked until the painting is stolen, and so are STEAL, HACK, RELEASE and
    TRIP. Every communicator action is valid, and only its 2 padding entries
    are False.

    Parameters:
        make_env: The environment factory.
    """
    _, info = make_env().reset(seed=0)
    thief, hacker, communicator = info["action_mask"]

    assert not thief[ThiefAction.EXIT]
    assert not thief[ThiefAction.STEAL]
    assert not hacker[HackerAction.EXIT]
    assert not hacker[HackerAction.HACK]
    assert not hacker[HackerAction.RELEASE]
    assert not hacker[HackerAction.TRIP]
    assert communicator[: len(CommunicatorAction)].all()
    assert not communicator[len(CommunicatorAction) :].any()


def test_no_communication_masks_at_reset(make_env):
    """
    Test that with the no-communication switch the communicator can only
    choose SILENT, from the first step.

    Parameters:
        make_env: The environment factory.
    """
    _, info = make_env(no_communication=True).reset(seed=0)

    assert np.flatnonzero(info["action_mask"][Agent.COMMUNICATOR]).tolist() == [
        CommunicatorAction.SILENT
    ]


@pytest.mark.parametrize("seed", range(30))
def test_safe_start(make_env, seed):
    """
    Test that the start is safe on random maps: the entrance is in no alarm
    zone, every alarm is ARMED, the guard queue is empty, and the guard is at
    least D_min steps from the entrance, out of sight of both agents.

    Parameters:
        make_env: The environment factory.
        seed: The reset seed.
    """
    env = make_env()
    env.reset(seed=seed)
    unwrapped = env.unwrapped
    grid = unwrapped.grid_map.grid
    entrance = unwrapped.grid_map.entrance
    window = 2 * unwrapped.guard_sight_radius + 1

    assert unwrapped.alarms.zone_at(entrance) is None
    assert all(state == AlarmState.ARMED for state in unwrapped.alarms.states)
    assert not unwrapped.guard.queue
    assert bfs_distances(grid, entrance)[unwrapped.guard.position] >= (
        unwrapped.guard_spawn_min_distance
    )
    assert not is_visible(grid, unwrapped.guard.position, entrance, window)


def test_impossible_map_raises(make_env):
    """
    Test that reset raises when no valid random map exists, instead of looping
    forever: no 16x12 map has a painting 1,000 steps from the entrance.

    Parameters:
        make_env: The environment factory.
    """
    env = make_env(painting_min_distance=1000)

    with pytest.raises(RuntimeError, match="Failed to generate a valid map"):
        env.reset(seed=0)
