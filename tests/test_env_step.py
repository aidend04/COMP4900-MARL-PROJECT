"""
Tests for HeistEnv.step (card "Step function and reset").

Most tests use the baseline map and set up a scene by writing the episode's
state through the attributes reset sets: thief_position, hacker_position,
thief_carrying_painting, t, T_max, guard and alarms. The guard is moved out of
the way unless the test is about it.

The baseline map (heist_env/maps/baseline.txt):

    #E########      entrance (0, 1), painting (6, 6), guard start (1, 8)
    #........#      the painting's alarm zone: rows 5 to 7, cols 5 to 7
    #........#      walls inside: (3, 3), (3, 4), (4, 3), (4, 4)
    #..##....#
    #..##....#
    #........#
    #.....P..#
    #........#
    #........#
    ##########
"""

from collections import deque

import numpy as np
import pytest

from heist_env.actions import CommunicatorAction as C
from heist_env.actions import HackerAction as H
from heist_env.actions import ThiefAction as T
from heist_env.agents import Agent
from heist_env.alarms import PAINTING_ALARM, AlarmState
from heist_env.comm_map import CHANNELS
from heist_env.env import CATCH_KEYS
from heist_env.guard import guard_sight, search_path
from heist_env.observations import (
    GROUND_CHANNELS,
    GROUND_SCALARS,
    MESSAGE_SLOT_SIZE,
    STATE_CHANNELS,
    STATE_MESSAGE_SLOTS,
    STATE_SCALARS,
    message_slot,
    true_state_size,
)
from heist_env.radio import MESSAGE_COUNT_KEYS, Message
from heist_env.tiles import is_walkable

ENTRANCE = (0, 1)
PAINTING = (6, 6)
# Above the painting's zone, in sight of the painting (5x5 window).
ABOVE_ZONE = (4, 6)
# In the painting's zone, beside the painting.
IN_ZONE = (5, 5)
# A cell far from every cell the tests use, to park the guard.
FAR = (8, 1)

STEP_COST = 0.001
# The end rewards in configs/env/heist.yaml.
CAUGHT = -1.5
TIMEOUT = -2
ALARM = 0.125

QUIET = (T.STAY, H.STAY, C.SILENT)

METRIC_KEYS = {
    "outcome",
    "caught",
    "timeout",
    "steps_to_win",
    "alarm_trips",
    "messages_sent",
    "messages_dropped",
    "hold_lengths",
    "trip_count",
    "shaping",
    "stolen",
    "message_counts",
    *CATCH_KEYS,
}


def slot_message(slot):
    """
    Return the Message a message slot holds (the index of its one-hot).

    Parameters:
        slot: A message slot of MESSAGE_SLOT_SIZE floats.
    """
    return Message(int(np.argmax(slot[: len(Message)])))


def expected_slot(env, message, position=None):
    """
    Return the message slot the environment should show for a message.

    Parameters:
        env: The unwrapped environment.
        message: The Message.
        position: The (row, col) it carries in map coordinates, or None.
    """
    return message_slot(message, position, env.comm_map.offset, env.max_map_size)


def frame_cell(env, position):
    """
    Return a map position shifted into the communicator's padded frame.

    Parameters:
        env: The unwrapped environment.
        position: (row, col) in map coordinates.
    """
    row_offset, col_offset = env.comm_map.offset
    return position[0] + row_offset, position[1] + col_offset


def state_grid(env, info, channel):
    """
    Return one grid of the true state in info, in the padded frame.

    Parameters:
        env: The unwrapped environment.
        info: The info step or reset returned.
        channel: The grid's name in STATE_CHANNELS.
    """
    width, height = env.max_map_size
    grids = info["state"][: len(STATE_CHANNELS) * height * width]
    return grids.reshape(len(STATE_CHANNELS), height, width)[
        STATE_CHANNELS.index(channel)
    ]


def state_scalar(info, name):
    """
    Return one scalar of the true state in info, by its name in STATE_SCALARS.
    The scalars are the end of the vector.

    Parameters:
        info: The info dict with "state".
        name: The scalar's name in STATE_SCALARS.
    """
    return info["state"][STATE_SCALARS.index(name) - len(STATE_SCALARS)]


def state_slots(info):
    """
    Return the true state's message slots in info as (4, MESSAGE_SLOT_SIZE):
    thief, hacker, then the communicator's thief line and hacker line. They
    sit just before the scalars.

    Parameters:
        info: The info dict with "state".
    """
    end = len(info["state"]) - len(STATE_SCALARS)
    start = end - STATE_MESSAGE_SLOTS * MESSAGE_SLOT_SIZE
    return info["state"][start:end].reshape(STATE_MESSAGE_SLOTS, MESSAGE_SLOT_SIZE)


def assert_rewards(rewards, value):
    """
    Assert that all three agents get the same reward, equal to value.

    Parameters:
        rewards: The rewards step returned.
        value: The expected reward.
    """
    assert len(rewards) == 3
    assert rewards == pytest.approx([value] * 3)


def freeze_guard(env):
    """
    Keep the guard still for the next step: queue its own cell, so its search
    step reaches it without moving and it goes back to patrol after.

    Parameters:
        env: The unwrapped environment.
    """
    env.guard.queue = deque([env.guard.position])
    env.guard.pace_index = 0


@pytest.fixture
def wrapped(make_env, env_kwargs):
    """
    Fixture for the gym.make wrapper of an environment on the baseline map,
    reset with seed 0, with the guard parked at FAR.

    Reward shaping and the steal reward are off (shaping_scale 0, rewards.steal
    0): these tests place the agents by hand after reset and check the rewards
    without them. Both have their own tests in test_reward_shaping.py.
    """
    rewards = {**env_kwargs["rewards"], "steal": 0}
    env = make_env(map="baseline", shaping_scale=0, rewards=rewards)
    env.reset(seed=0)
    env.unwrapped.guard.position = FAR
    return env


@pytest.fixture
def env(wrapped):
    """
    Fixture for the unwrapped environment of wrapped, for reading and setting
    its state.
    """
    return wrapped.unwrapped


# The return value.


def test_step_returns_the_gymnasium_tuple(wrapped):
    """
    Test that step returns (observations, rewards, terminated, truncated,
    info): observations that fit the space, a list of 3 Python floats, two
    bools, and info with the masks and the true state.

    Parameters:
        wrapped: The baseline environment, through gym.make's wrapper.
    """
    obs, rewards, terminated, truncated, info = wrapped.step(list(QUIET))
    env = wrapped.unwrapped

    assert env.observation_space.contains(obs)
    assert isinstance(rewards, list) and len(rewards) == 3
    assert all(type(reward) is float for reward in rewards)
    assert terminated is False and truncated is False
    assert [len(mask) for mask in info["action_mask"]] == [12, 12, 12]
    assert info["state"].shape == (
        true_state_size(env.max_map_size, env.n_max_hall_alarms),
    )


def test_step_accepts_numpy_actions(env):
    """
    Test that step accepts numpy ints, which the codebase can pass.

    Parameters:
        env: The baseline environment.
    """
    _, rewards, _, _, _ = env.step(np.array(QUIET, dtype=np.int64))

    assert_rewards(rewards, -STEP_COST)


@pytest.mark.parametrize("seed", range(5))
def test_random_run_of_100_steps(make_env, seed):
    """
    Test the card's "done when": a 100-step run of random valid actions on
    random maps passes. Every step returns observations that fit the space,
    the same reward for all three agents, a true state in [0, 1], and masks
    with at least one valid action. A finished episode is reset.

    Parameters:
        make_env: The environment factory.
        seed: The seed for the environment and the action choices.
    """
    env = make_env()
    rng = np.random.default_rng(seed)
    _, info = env.reset(seed=seed)

    for _ in range(100):
        actions = [
            int(rng.choice(np.flatnonzero(mask))) for mask in info["action_mask"]
        ]
        obs, rewards, terminated, truncated, info = env.step(actions)

        assert env.unwrapped.observation_space.contains(obs)
        assert len(set(rewards)) == 1
        assert truncated is False
        assert np.all((info["state"] >= 0) & (info["state"] <= 1))
        assert all(mask.any() for mask in info["action_mask"])

        if terminated:
            assert "metrics" in info
            _, info = env.reset()


def test_same_seed_same_actions_same_episode(make_env):
    """
    Test that the same seed and the same actions give the same episode, the
    guard's random patrol included.

    Parameters:
        make_env: The environment factory.
    """

    def run():
        env = make_env()
        rng = np.random.default_rng(1)
        _, info = env.reset(seed=1)
        history = []
        for _ in range(60):
            masks = info["action_mask"]
            actions = [int(rng.choice(np.flatnonzero(mask))) for mask in masks]
            obs, rewards, terminated, _, info = env.step(actions)
            history.append((obs, rewards, terminated, env.unwrapped.guard.position))
            if terminated:
                _, info = env.reset()
        return history

    for (obs_a, *rest_a), (obs_b, *rest_b) in zip(run(), run()):
        assert rest_a == rest_b
        for agent_a, agent_b in zip(obs_a, obs_b):
            for array_a, array_b in zip(agent_a, agent_b):
                np.testing.assert_array_equal(array_a, array_b)


# Time and the step cost.


def test_quiet_step_costs_the_step_cost(env):
    """
    Test that a step where nothing happens costs every agent -c and moves t
    and tau on by one.

    Parameters:
        env: The baseline environment.
    """
    obs, rewards, terminated, _, info = env.step(QUIET)
    tau = 1 / env.T_max

    assert_rewards(rewards, -STEP_COST)
    assert terminated is False
    assert env.t == 1
    for ground in obs[:2]:
        assert ground[1][GROUND_SCALARS.index("tau")] == pytest.approx(tau)
    assert obs[Agent.COMMUNICATOR][1][0] == pytest.approx(tau)
    assert state_scalar(info, "tau") == pytest.approx(tau)
    assert "metrics" not in info


# Moves.


def test_moves(env):
    """
    Test that a move goes one cell, and that moving off the map or into a wall
    leaves the agent where it is.

    Parameters:
        env: The baseline environment.
    """
    env.step((T.DOWN, H.UP, C.SILENT))
    assert env.thief_position == (1, 1)
    assert env.hacker_position == ENTRANCE

    env.thief_position = (3, 2)
    env.step((T.RIGHT, H.STAY, C.SILENT))
    assert env.thief_position == (3, 2)


def test_moved_position_shows_in_the_observation(env):
    """
    Test that the new position reaches the observations: the agent's own x
    and y, and the communicator's thief channel.

    Parameters:
        env: The baseline environment.
    """
    obs, *_ = env.step((T.DOWN, H.STAY, C.SILENT))
    thief_channel = obs[Agent.COMMUNICATOR][0][CHANNELS.index("thief")]

    assert thief_channel[frame_cell(env, (1, 1))] == 1
    assert thief_channel.sum() == 1


def test_both_ground_agents_can_share_a_cell(env):
    """
    Test that both ground agents may stand on the same cell: a move onto the
    other agent's cell goes through, and both observations show the other
    agent on the centre of the window.

    Parameters:
        env: The baseline environment.
    """
    env.thief_position = (2, 2)
    env.hacker_position = (1, 2)

    obs, *_ = env.step((T.STAY, H.DOWN, C.SILENT))

    assert env.thief_position == env.hacker_position == (2, 2)
    other = GROUND_CHANNELS.index("other_ground_agent")
    for agent in (Agent.THIEF, Agent.HACKER):
        window = obs[agent][0][other]
        centre = window.shape[0] // 2
        assert window[centre, centre] == 1


# The radio.


def test_report_reaches_the_communicator_next_step(env):
    """
    Test that a thief report shows in the communicator's thief slot in the
    observation step returns, and nowhere else.

    Parameters:
        env: The baseline environment.
    """
    obs, *_ = env.step((T.REPORT_DONE, H.STAY, C.SILENT))
    thief_slot, hacker_slot = obs[Agent.COMMUNICATOR][2]

    np.testing.assert_array_equal(thief_slot, expected_slot(env, Message.REPORT_DONE))
    assert slot_message(hacker_slot) == Message.NONE
    assert slot_message(obs[Agent.THIEF][2]) == Message.NONE
    assert slot_message(obs[Agent.HACKER][2]) == Message.NONE


def test_hacker_report_uses_the_hacker_line(env):
    """
    Test that a hacker report shows in the communicator's hacker slot.

    Parameters:
        env: The baseline environment.
    """
    obs, *_ = env.step((T.STAY, H.REPORT_DONE, C.SILENT))
    thief_slot, hacker_slot = obs[Agent.COMMUNICATOR][2]

    assert slot_message(thief_slot) == Message.NONE
    assert slot_message(hacker_slot) == Message.REPORT_DONE


@pytest.mark.parametrize(
    "action, receiver, message",
    [
        (C.GO_PAINTING_THIEF, Agent.THIEF, Message.GO_PAINTING),
        (C.GO_PAINTING_HACKER, Agent.HACKER, Message.GO_PAINTING),
        (C.GO_EXIT_THIEF, Agent.THIEF, Message.GO_EXIT),
        (C.GO_EXIT_HACKER, Agent.HACKER, Message.GO_EXIT),
    ],
)
def test_instruction_carries_its_position(env, action, receiver, message):
    """
    Test that GO_PAINTING and GO_EXIT reach only their receiver, with the
    painting's or the exit's position filled in.

    Parameters:
        env: The baseline environment.
        action: The communicator's action.
        receiver: The ground agent it is sent to.
        message: The Message the receiver sees.
    """
    obs, *_ = env.step((T.STAY, H.STAY, action))
    position = PAINTING if message == Message.GO_PAINTING else ENTRANCE
    other = Agent.HACKER if receiver == Agent.THIEF else Agent.THIEF

    np.testing.assert_array_equal(
        obs[receiver][2], expected_slot(env, message, position)
    )
    assert slot_message(obs[other][2]) == Message.NONE


def test_wait_carries_no_position(env):
    """
    Test that WAIT arrives with an all-zero payload.

    Parameters:
        env: The baseline environment.
    """
    obs, *_ = env.step((T.STAY, H.STAY, C.WAIT_HACKER))

    np.testing.assert_array_equal(
        obs[Agent.HACKER][2], expected_slot(env, Message.WAIT)
    )


def test_collision_drops_both_messages(env):
    """
    Test that a thief report and a communicator message on the thief's line in
    the same step are both dropped, and both sides see DROPPED. The hacker's
    line is not touched.

    Parameters:
        env: The baseline environment.
    """
    obs, *_ = env.step((T.REPORT_DONE, H.REPORT_DONE, C.WAIT_THIEF))
    thief_slot, hacker_slot = obs[Agent.COMMUNICATOR][2]

    assert slot_message(obs[Agent.THIEF][2]) == Message.DROPPED
    assert slot_message(thief_slot) == Message.DROPPED
    assert slot_message(hacker_slot) == Message.REPORT_DONE


def test_full_duplex_delivers_both_messages(make_env):
    """
    Test that with the full-duplex switch, a collision delivers both messages.

    Parameters:
        make_env: The environment factory.
    """
    env = make_env(map="baseline", full_duplex=True).unwrapped
    env.reset(seed=0)
    env.guard.position = FAR

    obs, *_ = env.step((T.REPORT_DONE, H.STAY, C.WAIT_THIEF))

    assert slot_message(obs[Agent.THIEF][2]) == Message.WAIT
    assert slot_message(obs[Agent.COMMUNICATOR][2][0]) == Message.REPORT_DONE


def test_message_lasts_one_step(env):
    """
    Test that a message shows for one step only: after a quiet step, every
    slot reads NONE again.

    Parameters:
        env: The baseline environment.
    """
    env.step((T.REPORT_DONE, H.STAY, C.GO_EXIT_HACKER))
    obs, *_ = env.step(QUIET)

    assert slot_message(obs[Agent.THIEF][2]) == Message.NONE
    assert slot_message(obs[Agent.HACKER][2]) == Message.NONE
    for slot in obs[Agent.COMMUNICATOR][2]:
        assert slot_message(slot) == Message.NONE


def test_report_alarm_marks_the_known_alarm(env):
    """
    Test that REPORT_ALARM with an alarm in sight carries its position and
    marks it on the communicator's map, and that GO_ALARM then sends the
    hacker there.

    Parameters:
        env: The baseline environment.
    """
    env.thief_position = ABOVE_ZONE
    obs, *_ = env.step((T.REPORT_ALARM, H.STAY, C.SILENT))
    known = obs[Agent.COMMUNICATOR][0][CHANNELS.index("known_alarm")]

    np.testing.assert_array_equal(
        obs[Agent.COMMUNICATOR][2][0],
        expected_slot(env, Message.REPORT_ALARM, PAINTING),
    )
    assert known[frame_cell(env, PAINTING)] == 1
    assert known.sum() == 1

    obs, *_ = env.step((T.STAY, H.STAY, C.GO_ALARM_HACKER))
    np.testing.assert_array_equal(
        obs[Agent.HACKER][2], expected_slot(env, Message.GO_ALARM, PAINTING)
    )


def test_report_alarm_with_nothing_in_sight(env):
    """
    Test that REPORT_ALARM with no alarm in sight is still delivered, with no
    position, and marks nothing.

    Parameters:
        env: The baseline environment.
    """
    obs, *_ = env.step((T.REPORT_ALARM, H.STAY, C.SILENT))

    np.testing.assert_array_equal(
        obs[Agent.COMMUNICATOR][2][0], expected_slot(env, Message.REPORT_ALARM)
    )
    assert not obs[Agent.COMMUNICATOR][0][CHANNELS.index("known_alarm")].any()


def test_report_guard_sets_the_last_reported_position(env):
    """
    Test that REPORT_GUARD with the guard in sight records its position, and
    that GUARD_WARNING then carries that position.

    Parameters:
        env: The baseline environment.
    """
    env.hacker_position = (2, 6)
    env.guard.position = (2, 8)
    freeze_guard(env)

    obs, _, terminated, _, _ = env.step((T.STAY, H.REPORT_GUARD, C.SILENT))
    reported = obs[Agent.COMMUNICATOR][0][CHANNELS.index("guard_last_reported")]

    assert terminated is False
    assert slot_message(obs[Agent.COMMUNICATOR][2][1]) == Message.REPORT_GUARD
    assert reported[frame_cell(env, (2, 8))] == 1

    env.guard.position = FAR
    obs, *_ = env.step((T.STAY, H.STAY, C.GUARD_WARNING_THIEF))
    np.testing.assert_array_equal(
        obs[Agent.THIEF][2], expected_slot(env, Message.GUARD_WARNING, (2, 8))
    )


def test_go_alarm_on_the_step_of_the_report_has_no_position(env):
    """
    Test that the communicator learns of a reported alarm only at t+1: a
    GO_ALARM sent on the same step as the thief's REPORT_ALARM (on the other
    line, so no collision) carries no position, and one sent on the next step
    carries the painting's alarm.

    Parameters:
        env: The baseline environment.
    """
    env.thief_position = ABOVE_ZONE

    obs, *_ = env.step((T.REPORT_ALARM, H.STAY, C.GO_ALARM_HACKER))

    np.testing.assert_array_equal(
        obs[Agent.HACKER][2], expected_slot(env, Message.GO_ALARM)
    )
    assert env.comm_map.known_alarms == {PAINTING}

    obs, *_ = env.step((T.STAY, H.STAY, C.GO_ALARM_HACKER))

    np.testing.assert_array_equal(
        obs[Agent.HACKER][2], expected_slot(env, Message.GO_ALARM, PAINTING)
    )


def test_guard_warning_on_the_step_of_the_report_uses_the_old_position(env):
    """
    Test that a GUARD_WARNING sent on the same step as a REPORT_GUARD carries
    the guard position the communicator had at the start of the step, not the
    one just reported.

    Parameters:
        env: The baseline environment.
    """
    env.comm_map.write_guard(FAR)
    env.hacker_position = (2, 6)
    env.guard.position = (2, 8)
    freeze_guard(env)

    obs, *_ = env.step((T.STAY, H.REPORT_GUARD, C.GUARD_WARNING_THIEF))

    np.testing.assert_array_equal(
        obs[Agent.THIEF][2], expected_slot(env, Message.GUARD_WARNING, FAR)
    )
    assert env.comm_map.guard_last_reported == (2, 8)


def test_report_uses_positions_from_the_start_of_the_step(env):
    """
    Test that a message's position is filled in stage 2, from the positions at
    the start of the step: REPORT_GUARD carries the cell the guard stood on,
    not the cell its patrol step (stage 6) takes it to.

    Parameters:
        env: The baseline environment.
    """
    env.hacker_position = (2, 5)
    env.guard.position = (2, 7)
    # Make the patrol step always move, so the guard leaves (2, 7).
    env.guard.patrol_move_probability = 1.0

    obs, *_ = env.step((T.STAY, H.REPORT_GUARD, C.SILENT))

    assert env.guard.position != (2, 7)
    assert env.comm_map.guard_last_reported == (2, 7)
    np.testing.assert_array_equal(
        obs[Agent.COMMUNICATOR][2][1],
        expected_slot(env, Message.REPORT_GUARD, (2, 7)),
    )


# STEAL.


def test_true_state_shows_the_communicators_map(env):
    """
    Test that the critics' state follows the communicator's map: both grids
    are empty until a report with a position is delivered, then they match the
    communicator's own known_alarm and guard_last_reported channels.

    Parameters:
        env: The baseline environment.
    """
    env.thief_position = ABOVE_ZONE
    env.hacker_position = (2, 6)
    env.guard.position = (2, 8)
    freeze_guard(env)

    _, _, _, _, info = env.step(QUIET)
    assert not state_grid(env, info, "known_alarm").any()
    assert not state_grid(env, info, "guard_last_reported").any()

    freeze_guard(env)
    obs, _, terminated, _, info = env.step((T.REPORT_ALARM, H.REPORT_GUARD, C.SILENT))

    assert terminated is False
    known = state_grid(env, info, "known_alarm")
    reported = state_grid(env, info, "guard_last_reported")
    assert known[frame_cell(env, PAINTING)] == 1 and known.sum() == 1
    assert reported[frame_cell(env, (2, 8))] == 1 and reported.sum() == 1
    communicator = obs[Agent.COMMUNICATOR][0]
    np.testing.assert_array_equal(known, communicator[CHANNELS.index("known_alarm")])
    np.testing.assert_array_equal(
        reported, communicator[CHANNELS.index("guard_last_reported")]
    )


def test_true_state_shows_what_every_agent_receives(env):
    """
    Test that the critics' state holds each receiver's message slot for the
    step, the same as in that agent's observation: here a report on the thief
    line and an instruction to the hacker, then NONE again one step later.

    Parameters:
        env: The baseline environment.
    """
    env.thief_position = ABOVE_ZONE

    obs, _, _, _, info = env.step((T.REPORT_ALARM, H.STAY, C.GO_PAINTING_HACKER))

    thief, hacker, from_thief, from_hacker = state_slots(info)
    np.testing.assert_array_equal(thief, expected_slot(env, Message.NONE))
    np.testing.assert_array_equal(
        hacker, expected_slot(env, Message.GO_PAINTING, PAINTING)
    )
    np.testing.assert_array_equal(
        from_thief, expected_slot(env, Message.REPORT_ALARM, PAINTING)
    )
    np.testing.assert_array_equal(from_hacker, expected_slot(env, Message.NONE))
    np.testing.assert_array_equal(thief, obs[Agent.THIEF][2])
    np.testing.assert_array_equal(hacker, obs[Agent.HACKER][2])
    np.testing.assert_array_equal(from_thief, obs[Agent.COMMUNICATOR][2][0])
    np.testing.assert_array_equal(from_hacker, obs[Agent.COMMUNICATOR][2][1])

    _, _, _, _, info = env.step(QUIET)
    for slot in state_slots(info):
        np.testing.assert_array_equal(slot, expected_slot(env, Message.NONE))


def test_true_state_shows_a_dropped_line(env):
    """
    Test that a collision shows as DROPPED in the critics' state on both ends
    of that line, and the other line stays NONE.

    Parameters:
        env: The baseline environment.
    """
    _, _, _, _, info = env.step((T.REPORT_DONE, H.STAY, C.WAIT_THIEF))

    thief, hacker, from_thief, from_hacker = state_slots(info)
    assert slot_message(thief) == Message.DROPPED
    assert slot_message(from_thief) == Message.DROPPED
    assert slot_message(hacker) == Message.NONE
    assert slot_message(from_hacker) == Message.NONE


def test_true_state_shows_the_guards_search_pace(env):
    """
    Test the guard_pace scalar: 0 while the guard patrols, then, once an alarm
    goes off, the cells of its next search step over the largest pace. The
    search moves 1 cell on the step of the alert, so 2 cells come next (1.0),
    then 1 cell (0.5).

    Parameters:
        env: The baseline environment.
    """
    _, _, _, _, info = env.step(QUIET)
    assert state_scalar(info, "guard_pace") == 0

    env.guard.position = FAR
    env.thief_position = ABOVE_ZONE
    _, _, _, _, info = env.step((T.DOWN, H.STAY, C.SILENT))
    assert env.guard.searching
    assert state_scalar(info, "guard_pace") == 1.0

    _, _, _, _, info = env.step(QUIET)
    assert env.guard.searching
    assert state_scalar(info, "guard_pace") == 0.5


def test_steal(env):
    """
    Test that STEAL on the painting cell, with the hacker holding the
    painting's alarm, makes the thief carry the painting, in its observation
    and in the true state, and masks STEAL after.

    Parameters:
        env: The baseline environment.
    """
    env.thief_position = PAINTING
    env.hacker_position = PAINTING
    env.alarms.hack(PAINTING_ALARM)
    obs, _, terminated, _, info = env.step((T.STEAL, H.HACK, C.SILENT))

    assert terminated is False
    assert obs[Agent.THIEF][1][GROUND_SCALARS.index("carrying")] == 1
    assert state_scalar(info, "carrying") == 1
    assert not info["action_mask"][Agent.THIEF][T.STEAL]


# Alarms.


def test_thief_entering_an_armed_zone(env):
    """
    Test that the thief entering an armed zone costs -0.125 once, and that the
    guard hears it and starts searching on the same step. Staying inside costs
    nothing more.

    Parameters:
        env: The baseline environment.
    """
    env.thief_position = ABOVE_ZONE
    _, rewards, *_ = env.step((T.DOWN, H.STAY, C.SILENT))

    assert_rewards(rewards, -STEP_COST - ALARM)
    assert env.guard.searching
    assert env.guard.position == search_path(env.grid_map.grid, FAR, PAINTING)[0]

    _, rewards, *_ = env.step(QUIET)
    assert_rewards(rewards, -STEP_COST)


def test_hacker_entering_an_armed_zone_sets_nothing_off(env):
    """
    Test that the hacker is invisible to alarms: walking into an armed zone
    and staying there costs only the step cost, the alarm stays armed and the
    guard hears nothing.

    Parameters:
        env: The baseline environment.
    """
    env.hacker_position = ABOVE_ZONE

    _, rewards, *_ = env.step((T.STAY, H.DOWN, C.SILENT))
    assert env.hacker_position == (5, 6)
    assert_rewards(rewards, -STEP_COST)

    _, rewards, *_ = env.step(QUIET)
    assert_rewards(rewards, -STEP_COST)
    assert env.alarms.states == [AlarmState.ARMED]
    assert not env.guard.queue
    assert not env.guard.searching


def test_hack_lets_the_thief_cross(env):
    """
    Test the hold: HACK disables the alarm and freezes the hacker, the thief
    crosses the zone with no alert, and RELEASE with the thief inside sets it
    off at once.

    Parameters:
        env: The baseline environment.
    """
    env.hacker_position = IN_ZONE
    env.thief_position = ABOVE_ZONE

    obs, rewards, _, _, info = env.step((T.STAY, H.HACK, C.SILENT))
    assert_rewards(rewards, -STEP_COST)
    assert obs[Agent.HACKER][1][GROUND_SCALARS.index("holding")] == 1
    assert state_scalar(info, "holding") == 1
    assert np.flatnonzero(info["action_mask"][Agent.HACKER]).tolist() == [
        H.HACK,
        H.RELEASE,
    ]

    _, rewards, *_ = env.step((T.DOWN, H.HACK, C.SILENT))
    assert_rewards(rewards, -STEP_COST)
    assert not env.guard.queue

    _, rewards, *_ = env.step((T.STAY, H.RELEASE, C.SILENT))
    assert_rewards(rewards, -STEP_COST - ALARM)
    assert PAINTING in env.guard.queue


def test_disabled_zone_shows_in_the_window(env):
    """
    Test that a held alarm shows as disabled in the thief's window.

    Parameters:
        env: The baseline environment.
    """
    env.hacker_position = IN_ZONE
    env.thief_position = ABOVE_ZONE
    obs, *_ = env.step((T.STAY, H.HACK, C.SILENT))
    window = obs[Agent.THIEF][0]

    assert window[GROUND_CHANNELS.index("alarm_disabled")].any()


def test_trip_alerts_the_guard_without_a_penalty(env):
    """
    Test that a hacker TRIP queues the alarm for the guard and costs no -0.125.

    Parameters:
        env: The baseline environment.
    """
    env.hacker_position = IN_ZONE
    _, rewards, *_ = env.step((T.STAY, H.TRIP, C.SILENT))

    assert_rewards(rewards, -STEP_COST)
    assert env.guard.searching


def test_trip_never_saves_the_thief_penalty(env):
    """
    Test that a thief entering a zone on the step of a TRIP still pays -0.125,
    and the alarm is queued exactly once. The guard reaches its own cell
    without moving, so the painting's alarm is all that is left in the queue.

    Parameters:
        env: The baseline environment.
    """
    env.hacker_position = IN_ZONE
    env.thief_position = ABOVE_ZONE
    env.guard.position = (8, 8)
    freeze_guard(env)
    _, rewards, *_ = env.step((T.DOWN, H.TRIP, C.SILENT))

    assert_rewards(rewards, -STEP_COST - ALARM)
    assert list(env.guard.queue) == [PAINTING]


# EXIT.


@pytest.mark.parametrize(
    "actions",
    [(T.EXIT, H.STAY, C.SILENT), (T.STAY, H.EXIT, C.SILENT)],
    ids=["thief", "hacker"],
)
def test_early_exit(env, actions):
    """
    Test that either ground agent using EXIT before the steal ends the episode
    at once with -2 (plus the step cost) for all three agents.

    Parameters:
        env: The baseline environment.
        actions: The actions with one EXIT.
    """
    _, rewards, terminated, truncated, info = env.step(actions)

    assert_rewards(rewards, -2 - STEP_COST)
    assert terminated is True and truncated is False
    assert info["metrics"]["outcome"] == "early_exit"


def test_early_exit_skips_the_alarm_check(env):
    """
    Test that an early exit ends the step after stage 4: a thief entering a
    zone on the same step pays no -0.125, and the guard does not move.

    Parameters:
        env: The baseline environment.
    """
    env.thief_position = ABOVE_ZONE
    _, rewards, *_ = env.step((T.DOWN, H.EXIT, C.SILENT))

    assert_rewards(rewards, -2 - STEP_COST)
    assert env.guard.position == FAR


def test_safe_exit(env):
    """
    Test that EXIT after the steal takes the agent off the grid without ending
    the episode: its mask keeps only STAY, its window and position read zero,
    the other agents no longer see it, and the true state no longer draws it.

    Parameters:
        env: The baseline environment.
    """
    env.thief_carrying_painting = True
    obs, rewards, terminated, _, info = env.step((T.EXIT, H.STAY, C.SILENT))
    thief = obs[Agent.THIEF]

    assert_rewards(rewards, -STEP_COST)
    assert terminated is False
    assert np.flatnonzero(info["action_mask"][Agent.THIEF]).tolist() == [T.STAY]
    assert not thief[0].any()
    assert thief[1][GROUND_SCALARS.index("x")] == 0
    assert thief[1][GROUND_SCALARS.index("y")] == 0
    other = obs[Agent.HACKER][0][GROUND_CHANNELS.index("other_ground_agent")]
    assert not other.any()
    assert not obs[Agent.COMMUNICATOR][0][CHANNELS.index("thief")].any()
    assert not state_grid(env, info, "thief").any()
    assert state_grid(env, info, "hacker")[frame_cell(env, ENTRANCE)] == 1


def test_steal_needs_the_painting_alarm_held(env):
    """
    Test that STEAL sent against the mask, with no hold, does nothing: the
    thief does not carry, and STEAL stays masked. The thief stands on the
    painting, inside its armed zone, so the step pays one alarm.

    Parameters:
        env: The baseline environment.
    """
    env.thief_position = PAINTING
    _, rewards, terminated, _, info = env.step((T.STEAL, H.STAY, C.SILENT))

    assert terminated is False
    assert_rewards(rewards, -STEP_COST - ALARM)
    assert not env.thief_carrying_painting
    assert state_scalar(info, "carrying") == 0
    assert not info["action_mask"][Agent.THIEF][T.STEAL]


def test_steal_mask_follows_the_painting_alarm_hold(env):
    """
    Test the STEAL mask through the environment: masked with the thief on the
    painting until the hacker HACKs the painting's alarm, valid while it holds,
    and masked again after RELEASE.

    Parameters:
        env: The baseline environment.
    """
    env.thief_position = PAINTING
    env.hacker_position = PAINTING

    _, _, _, _, info = env.step((T.STAY, H.STAY, C.SILENT))
    assert not info["action_mask"][Agent.THIEF][T.STEAL]

    _, _, _, _, info = env.step((T.STAY, H.HACK, C.SILENT))
    assert info["action_mask"][Agent.THIEF][T.STEAL]

    _, _, _, _, info = env.step((T.STAY, H.RELEASE, C.SILENT))
    assert not info["action_mask"][Agent.THIEF][T.STEAL]


def test_steal_comes_before_exit_in_the_same_step(env):
    """
    Test that stage 4 runs STEAL before EXIT: a hacker EXIT on the step the
    thief steals is a safe exit, not an early one. The hacker holds the
    painting's alarm, so the steal works and the thief inside the zone pays no
    alarm. A holding hacker's EXIT is masked, so this step sends it against
    the mask, only to check the order.

    Parameters:
        env: The baseline environment.
    """
    env.thief_position = PAINTING
    env.alarms.hack(PAINTING_ALARM)
    _, rewards, terminated, _, info = env.step((T.STEAL, H.EXIT, C.SILENT))

    assert terminated is False
    assert_rewards(rewards, -STEP_COST)
    assert env.thief_carrying_painting
    assert np.flatnonzero(info["action_mask"][Agent.HACKER]).tolist() == [H.STAY]


def test_hacker_exits_first_after_the_steal(env):
    """
    Test that the hacker's EXIT is safe once the thief has the painting.

    Parameters:
        env: The baseline environment.
    """
    env.thief_carrying_painting = True
    _, rewards, terminated, _, info = env.step((T.STAY, H.EXIT, C.SILENT))

    assert_rewards(rewards, -STEP_COST)
    assert terminated is False
    assert np.flatnonzero(info["action_mask"][Agent.HACKER]).tolist() == [H.STAY]


def test_win_when_both_exit_together(env):
    """
    Test the win: the thief has the painting and both ground agents use EXIT
    on the same step.

    Parameters:
        env: The baseline environment.
    """
    env.thief_carrying_painting = True
    _, rewards, terminated, truncated, info = env.step((T.EXIT, H.EXIT, C.SILENT))

    assert_rewards(rewards, 1 - STEP_COST)
    assert terminated is True and truncated is False
    assert info["metrics"]["outcome"] == "win"
    assert info["metrics"]["steps_to_win"] == 1


def test_win_when_both_exit_one_after_the_other(env):
    """
    Test the win when the thief exits one step before the hacker.

    Parameters:
        env: The baseline environment.
    """
    env.thief_carrying_painting = True
    _, _, terminated, _, _ = env.step((T.EXIT, H.STAY, C.SILENT))
    assert terminated is False

    _, rewards, terminated, _, info = env.step((T.STAY, H.EXIT, C.SILENT))
    assert_rewards(rewards, 1 - STEP_COST)
    assert terminated is True
    assert info["metrics"]["steps_to_win"] == 2


# The guard.


def test_caught_when_the_guard_steps_next_to_an_agent(env):
    """
    Test the catch: the hacker stands on the guard's cell, so the guard sees it
    after its one patrol step, whichever way it goes. The catch ends the
    episode with CAUGHT for all three agents.

    Parameters:
        env: The baseline environment.
    """
    env.guard.position = (2, 7)
    env.hacker_position = (2, 7)
    _, rewards, terminated, _, info = env.step(QUIET)

    assert_rewards(rewards, CAUGHT - STEP_COST)
    assert terminated is True
    assert info["metrics"]["outcome"] == "caught"
    assert info["metrics"]["caught"] is True


def find_scene(grid, goal, cells_moved, seen_from):
    """
    Find a guard start G and an agent cell A on the baseline map for a search
    step toward goal that moves cells_moved cells. Of the cells the guard
    checks its sight from (G, then each cell it moves through), A is in sight
    only from the one at index seen_from.

    Parameters:
        grid: The baseline grid.
        goal: The cell the guard searches for.
        cells_moved: 1 or 2, the cells the search step moves.
        seen_from: 0 for G, 1 for the first cell moved, 2 for the second.

    Returns:
        (G, A).
    """
    height, width = grid.shape
    cells = [
        (row, col)
        for row in range(height)
        for col in range(width)
        if is_walkable(grid[row, col])
    ]
    for start in cells:
        path = search_path(grid, start, goal) if start != goal else []
        if len(path) < cells_moved:
            continue
        sights = [guard_sight(grid, cell, 1) for cell in [start, *path[:cells_moved]]]
        for agent in cells:
            if [agent in sight for sight in sights] == [
                index == seen_from for index in range(len(sights))
            ]:
                return start, agent
    raise AssertionError("no such scene on the baseline map")


def search_scene(env, cells_moved, seen_from):
    """
    Set up a search step toward the entrance with both ground agents on a cell
    the guard sees from only one of the cells it checks (see find_scene).

    Parameters:
        env: The baseline environment.
        cells_moved: 1 or 2, the cells the search step moves.
        seen_from: The index of the only cell the agents are seen from.
    """
    start, agent = find_scene(env.grid_map.grid, ENTRANCE, cells_moved, seen_from)
    env.guard.position = start
    env.guard.queue = deque([ENTRANCE])
    env.guard.pace_index = env.guard_search_pace.index(cells_moved)
    env.hacker_position = agent
    env.thief_position = agent


@pytest.mark.parametrize(
    "cells_moved, seen_from",
    [(1, 0), (2, 1), (2, 2)],
    ids=["before-moving", "first-of-two", "second-of-two"],
)
def test_sight_is_checked_from_every_cell(env, cells_moved, seen_from):
    """
    Test that the guard checks its sight from its cell before it moves, then
    after each cell it moves: an agent in sight from only one of those cells is
    caught, with CAUGHT for all three agents.

    Parameters:
        env: The baseline environment.
        cells_moved: 1 or 2, the cells the search step moves.
        seen_from: The index of the only cell the agents are seen from.
    """
    search_scene(env, cells_moved, seen_from)

    _, rewards, terminated, _, info = env.step(QUIET)

    assert terminated is True
    assert_rewards(rewards, CAUGHT - STEP_COST)
    assert info["metrics"]["outcome"] == "caught"


def test_guard_that_does_not_move_still_sees(env):
    """
    Test that a guard that reaches its alarm without moving still checks its
    sight from its cell: an agent beside it is caught.

    Parameters:
        env: The baseline environment.
    """
    env.guard.position = (2, 7)
    freeze_guard(env)
    env.hacker_position = (2, 6)

    _, rewards, terminated, *_ = env.step(QUIET)

    assert env.guard.position == (2, 7)
    assert terminated is True
    assert_rewards(rewards, CAUGHT - STEP_COST)


def test_exited_agent_cannot_be_caught(env):
    """
    Test that an agent that has exited is off the grid: a guard next to the
    exit does not catch it.

    Parameters:
        env: The baseline environment.
    """
    env.thief_carrying_painting = True
    env.thief_position = FAR
    env.guard.position = (1, 1)
    freeze_guard(env)
    env.step((T.STAY, H.EXIT, C.SILENT))
    env.guard.position = (1, 1)

    _, rewards, terminated, *_ = env.step(QUIET)

    assert terminated is False
    assert_rewards(rewards, -STEP_COST)


# The time limit.


def test_no_timeout_before_t_max(env):
    """
    Test that the step before T_max does not end the episode.

    Parameters:
        env: The baseline environment.
    """
    env.t = env.T_max - 2
    _, _, terminated, *_ = env.step(QUIET)

    assert terminated is False


def test_timeout_at_t_max(env):
    """
    Test that the episode ends when t reaches T_max, with TIMEOUT for all
    three agents, as terminated, not truncated.

    Parameters:
        env: The baseline environment.
    """
    env.t = env.T_max - 1
    _, rewards, terminated, truncated, info = env.step(QUIET)

    assert_rewards(rewards, TIMEOUT - STEP_COST)
    assert terminated is True and truncated is False
    assert info["metrics"]["outcome"] == "timeout"
    assert info["metrics"]["timeout"] is True


def test_win_on_the_last_step_beats_the_timeout(env):
    """
    Test that a win on the step that reaches T_max counts as a win.

    Parameters:
        env: The baseline environment.
    """
    env.t = env.T_max - 1
    env.thief_carrying_painting = True
    _, rewards, _, _, info = env.step((T.EXIT, H.EXIT, C.SILENT))

    assert_rewards(rewards, 1 - STEP_COST)
    assert info["metrics"]["outcome"] == "win"


def test_catch_on_the_last_step_beats_the_timeout(env):
    """
    Test that a catch on the step that reaches T_max counts as a catch.

    Parameters:
        env: The baseline environment.
    """
    env.t = env.T_max - 1
    env.guard.position = (2, 7)
    env.hacker_position = (2, 7)
    _, rewards, _, _, info = env.step(QUIET)

    assert_rewards(rewards, CAUGHT - STEP_COST)
    assert info["metrics"]["outcome"] == "caught"


# The metrics.


def test_metrics_on_the_last_step_only(env):
    """
    Test that info carries every metric on the last step, and none before.

    Parameters:
        env: The baseline environment.
    """
    *_, info = env.step(QUIET)
    assert "metrics" not in info

    *_, info = env.step((T.EXIT, H.STAY, C.SILENT))
    assert set(info["metrics"]) >= METRIC_KEYS
    assert info["metrics"]["steps_to_win"] is None


def test_message_metrics(env):
    """
    Test the sent and dropped counts per agent, in agent order.

    Parameters:
        env: The baseline environment.
    """
    env.step((T.REPORT_DONE, H.STAY, C.WAIT_THIEF))
    env.step((T.STAY, H.REPORT_DONE, C.SILENT))
    *_, info = env.step((T.EXIT, H.STAY, C.SILENT))

    assert list(info["metrics"]["messages_sent"]) == [1, 1, 1]
    assert list(info["metrics"]["messages_dropped"]) == [1, 0, 1]


def test_message_counts_by_type(env):
    """
    Test the count of each message by its type: every message has a key, a
    sent message adds one to its own key, and a dropped one still counts.

    Parameters:
        env: The baseline environment.
    """
    # The thief's report and the communicator's WAIT collide and are dropped.
    env.step((T.REPORT_DONE, H.STAY, C.WAIT_THIEF))
    env.step((T.STAY, H.REPORT_DONE, C.SILENT))
    env.step((T.STAY, H.REPORT_DONE, C.GO_ALARM_HACKER))
    *_, info = env.step((T.EXIT, H.STAY, C.SILENT))

    counts = info["metrics"]["message_counts"]
    assert tuple(counts) == MESSAGE_COUNT_KEYS
    sent = {key: count for key, count in counts.items() if count}
    assert sent == {
        "thief_report_done": 1,
        "hacker_report_done": 2,
        "comm_wait_thief": 1,
        "comm_go_alarm_hacker": 1,
    }


def test_message_count_keys():
    """
    Test the 15 message names: 3 reports for each ground agent and the
    communicator's 9 instructions, with no name twice.
    """
    assert len(MESSAGE_COUNT_KEYS) == len(set(MESSAGE_COUNT_KEYS)) == 15
    assert MESSAGE_COUNT_KEYS[0] == "thief_report_alarm"
    assert MESSAGE_COUNT_KEYS[5] == "hacker_report_done"
    assert MESSAGE_COUNT_KEYS[6] == "comm_go_painting_thief"
    assert MESSAGE_COUNT_KEYS[-1] == "comm_go_alarm_hacker"


def catch_metrics(info):
    """
    Return the names of the catch metrics that are True in the last step's
    info.
    """
    return {key for key in CATCH_KEYS if info["metrics"][key]}


def test_catch_metrics_are_false_without_a_catch(env):
    """
    Test that an episode that ends another way has every catch metric False.

    Parameters:
        env: The baseline environment.
    """
    *_, info = env.step((T.EXIT, H.STAY, C.SILENT))

    assert all(info["metrics"][key] is False for key in CATCH_KEYS)


def test_catch_metrics_for_the_hacker_on_patrol(env):
    """
    Test a patrolling guard that catches the hacker alone: only hacker_caught
    is True.

    Parameters:
        env: The baseline environment.
    """
    env.guard.position = (2, 7)
    env.hacker_position = (2, 7)

    *_, info = env.step(QUIET)

    assert catch_metrics(info) == {"hacker_caught"}


def test_catch_metrics_for_a_holding_hacker(env):
    """
    Test a hacker caught while it holds an alarm, the HACK of this step
    included: hacker_caught_holding is True.

    Parameters:
        env: The baseline environment.
    """
    env.hacker_position = IN_ZONE
    env.guard.position = IN_ZONE

    *_, info = env.step((T.STAY, H.HACK, C.SILENT))

    assert info["metrics"]["outcome"] == "caught"
    assert catch_metrics(info) == {"hacker_caught", "hacker_caught_holding"}


def test_catch_metrics_for_a_carrying_thief(env):
    """
    Test a thief caught with the painting: thief_caught and
    thief_caught_carrying are True, and the hacker's are not.

    Parameters:
        env: The baseline environment.
    """
    env.guard.position = (2, 7)
    env.thief_position = (2, 7)
    env.thief_carrying_painting = True

    *_, info = env.step(QUIET)

    assert catch_metrics(info) == {"thief_caught", "thief_caught_carrying"}


def test_catch_metrics_for_a_searching_guard(env):
    """
    Test a searching guard that catches both agents on one cell: both are
    caught, and caught_guard_searching is True.

    Parameters:
        env: The baseline environment.
    """
    search_scene(env, cells_moved=2, seen_from=2)

    *_, info = env.step(QUIET)

    assert catch_metrics(info) == {
        "thief_caught",
        "hacker_caught",
        "caught_guard_searching",
    }


def test_alarm_and_trip_metrics(env):
    """
    Test the alarm-trip count (thief alerts) and the TRIP count.

    Parameters:
        env: The baseline environment.
    """
    env.thief_position = ABOVE_ZONE
    env.hacker_position = IN_ZONE
    env.step((T.DOWN, H.STAY, C.SILENT))
    env.guard.position = FAR
    env.guard.queue.clear()
    env.step((T.UP, H.TRIP, C.SILENT))
    env.guard.position = FAR
    env.guard.queue.clear()
    env.thief_position = ENTRANCE
    *_, info = env.step((T.EXIT, H.STAY, C.SILENT))

    assert info["metrics"]["alarm_trips"] == 1
    assert info["metrics"]["trip_count"] == 1


def test_hold_length_metrics(env):
    """
    Test the hold lengths: one closed by RELEASE, and one still open when the
    episode ends.

    Parameters:
        env: The baseline environment.
    """
    env.hacker_position = IN_ZONE
    for _ in range(3):
        env.step((T.STAY, H.HACK, C.SILENT))
    env.step((T.STAY, H.RELEASE, C.SILENT))
    env.step((T.STAY, H.HACK, C.SILENT))
    *_, info = env.step((T.EXIT, H.HACK, C.SILENT))

    assert list(info["metrics"]["hold_lengths"]) == [3, 2]


def test_no_communication_after_a_step(make_env):
    """
    Test that the no-communication switch still masks every message after a
    step.

    Parameters:
        make_env: The environment factory.
    """
    env = make_env(map="baseline", no_communication=True).unwrapped
    env.reset(seed=0)
    env.guard.position = FAR
    *_, info = env.step(QUIET)

    assert np.flatnonzero(info["action_mask"][Agent.COMMUNICATOR]).tolist() == [
        C.SILENT
    ]
    thief_mask = info["action_mask"][Agent.THIEF]
    assert not thief_mask[[T.REPORT_ALARM, T.REPORT_GUARD, T.REPORT_DONE]].any()
