import dataclasses

import numpy as np
import pytest
from limits import LIMITS
from sample_map import ENTRANCE, HALL_ALARM, MAP, PAINTING

from heist_env.actions import CommunicatorAction, HackerAction, ThiefAction
from heist_env.agents import Agent
from heist_env.comm_map import CommunicatorMap
from heist_env.grid_map import parse_map
from heist_env.radio import (
    COMMUNICATOR_MESSAGES,
    HACKER_MESSAGES,
    THIEF_MESSAGES,
    Message,
    instruction_position,
    is_visible,
    nearest,
    report_position,
    resolve_lines,
)
from heist_env.tiles import Tile


def test_message_ids_match_claude_md():
    """
    Test that every message type has the ID fixed in CLAUDE.md's Message IDs
    table, from NONE (0) to DROPPED (9).
    """
    assert {m.name: m.value for m in Message} == {
        "NONE": 0,
        "REPORT_ALARM": 1,
        "REPORT_GUARD": 2,
        "REPORT_DONE": 3,
        "GO_PAINTING": 4,
        "GO_EXIT": 5,
        "GO_ALARM": 6,
        "WAIT": 7,
        "GUARD_WARNING": 8,
        "DROPPED": 9,
    }


@pytest.mark.parametrize(
    "messages, actions",
    [(THIEF_MESSAGES, ThiefAction), (HACKER_MESSAGES, HackerAction)],
    ids=["thief", "hacker"],
)
def test_each_ground_report_sends_its_own_message(messages, actions):
    """
    Test that each ground agent's REPORT_ALARM, REPORT_GUARD and REPORT_DONE
    actions send the matching message, for both the thief and the hacker.
    """
    assert messages == {
        actions.REPORT_ALARM: Message.REPORT_ALARM,
        actions.REPORT_GUARD: Message.REPORT_GUARD,
        actions.REPORT_DONE: Message.REPORT_DONE,
    }


def test_every_communicator_action_but_silent_sends_one_message():
    """
    Test that every communicator action except SILENT sends exactly one message
    to one ground agent, and SILENT sends nothing.
    """
    assert set(COMMUNICATOR_MESSAGES) == set(CommunicatorAction) - {
        CommunicatorAction.SILENT
    }

    # Each action's name is its message and its receiver, e.g. GO_EXIT_HACKER.
    for action, (message, receiver) in COMMUNICATOR_MESSAGES.items():
        assert action.name == f"{message.name}_{receiver.name}"


def test_go_alarm_goes_to_the_hacker_only():
    """
    Test that GO_ALARM is only ever sent to the hacker, so the thief never
    receives it.
    """
    receivers = {
        receiver
        for message, receiver in COMMUNICATOR_MESSAGES.values()
        if message is Message.GO_ALARM
    }

    assert receivers == {Agent.HACKER}


def test_communicator_never_sends_ground_reports_none_or_dropped():
    """
    Test that the communicator only sends GO_PAINTING, GO_EXIT, GO_ALARM, WAIT
    and GUARD_WARNING: never a ground agent's report, NONE or DROPPED.
    """
    sent = {message for message, _ in COMMUNICATOR_MESSAGES.values()}

    assert sent == {
        Message.GO_PAINTING,
        Message.GO_EXIT,
        Message.GO_ALARM,
        Message.WAIT,
        Message.GUARD_WARNING,
    }


@pytest.mark.parametrize(
    "mapping",
    [THIEF_MESSAGES, HACKER_MESSAGES, COMMUNICATOR_MESSAGES],
    ids=["thief", "hacker", "communicator"],
)
def test_message_maps_are_read_only(mapping):
    """
    Test that the three message maps cannot be changed at runtime, like
    GRID_COLOURS and TILE_NAMES in tiles.py.
    """
    with pytest.raises(TypeError):
        mapping[next(iter(mapping))] = Message.NONE


# Line resolution

# Actions that send nothing on the radio: every action that isn't a report.
THIEF_QUIET = [a for a in ThiefAction if a not in THIEF_MESSAGES]
HACKER_QUIET = [a for a in HackerAction if a not in HACKER_MESSAGES]


@pytest.mark.parametrize("thief_action", THIEF_QUIET)
@pytest.mark.parametrize("hacker_action", HACKER_QUIET)
def test_nothing_sent_means_none_everywhere(thief_action, hacker_action):
    """
    Test that when nobody transmits (any non-report action for the ground agents
    and SILENT for the communicator), every receiver gets NONE and nobody counts
    as sent or dropped.
    """
    result = resolve_lines(
        thief_action, hacker_action, CommunicatorAction.SILENT, full_duplex=False
    )

    assert result.thief_rx == Message.NONE
    assert result.hacker_rx == Message.NONE
    assert result.communicator_rx == (Message.NONE, Message.NONE)
    assert result.sent == (False, False, False)
    assert result.dropped == (False, False, False)


@pytest.mark.parametrize("report", list(THIEF_MESSAGES))
def test_a_thief_report_reaches_the_communicator_on_the_thief_line(report):
    """
    Test that each thief report arrives in the communicator's thief-line slot,
    with NONE on the hacker line and nothing for the hacker.
    """
    result = resolve_lines(
        report, HackerAction.STAY, CommunicatorAction.SILENT, full_duplex=False
    )

    assert result.communicator_rx == (THIEF_MESSAGES[report], Message.NONE)
    assert result.hacker_rx == Message.NONE


@pytest.mark.parametrize("report", list(HACKER_MESSAGES))
def test_a_hacker_report_reaches_the_communicator_on_the_hacker_line(report):
    """
    Test that each hacker report arrives in the communicator's hacker-line slot,
    with NONE on the thief line and nothing for the thief.
    """
    result = resolve_lines(
        ThiefAction.STAY, report, CommunicatorAction.SILENT, full_duplex=False
    )

    assert result.communicator_rx == (Message.NONE, HACKER_MESSAGES[report])
    assert result.thief_rx == Message.NONE


def test_both_ground_agents_can_report_in_the_same_step():
    """
    Test that the thief and the hacker reporting in the same step are both
    delivered, one on each line (6.2).
    """
    result = resolve_lines(
        ThiefAction.REPORT_ALARM,
        HackerAction.REPORT_GUARD,
        CommunicatorAction.SILENT,
        full_duplex=False,
    )

    assert result.communicator_rx == (Message.REPORT_ALARM, Message.REPORT_GUARD)
    assert result.sent == (True, True, False)
    assert result.dropped == (False, False, False)


@pytest.mark.parametrize("action", list(COMMUNICATOR_MESSAGES))
def test_the_communicator_reaches_only_the_agent_it_picked(action):
    """
    Test that each communicator message reaches only the ground agent its action
    names; the other ground agent gets NONE (6.3, 6.6).
    """
    message, receiver = COMMUNICATOR_MESSAGES[action]
    result = resolve_lines(
        ThiefAction.STAY, HackerAction.STAY, action, full_duplex=False
    )

    received = {
        Agent.THIEF: result.thief_rx,
        Agent.HACKER: result.hacker_rx,
    }
    other = Agent.HACKER if receiver is Agent.THIEF else Agent.THIEF

    assert received[receiver] == message
    assert received[other] == Message.NONE
    assert result.communicator_rx == (Message.NONE, Message.NONE)
    assert result.sent == (False, False, True)


def test_a_collision_drops_both_messages_on_that_line():
    """
    Test that the thief and the communicator transmitting on the thief's line in
    the same step drops both, and both the thief and the communicator's
    thief-line slot get DROPPED (6.4).
    """
    result = resolve_lines(
        ThiefAction.REPORT_ALARM,
        HackerAction.STAY,
        CommunicatorAction.GO_EXIT_THIEF,
        full_duplex=False,
    )

    assert result.thief_rx == Message.DROPPED
    assert result.communicator_rx == (Message.DROPPED, Message.NONE)


def test_a_collision_leaves_the_other_line_alone():
    """
    Test that a collision on one line does not affect the other: the thief's
    report still arrives while the hacker's line collides.
    """
    result = resolve_lines(
        ThiefAction.REPORT_DONE,
        HackerAction.REPORT_ALARM,
        CommunicatorAction.WAIT_HACKER,
        full_duplex=False,
    )

    assert result.hacker_rx == Message.DROPPED
    assert result.thief_rx == Message.NONE
    assert result.communicator_rx == (Message.REPORT_DONE, Message.DROPPED)


def test_no_collision_when_the_communicator_uses_the_other_line():
    """
    Test that the thief reporting while the communicator sends to the hacker is
    not a collision: both messages are delivered.
    """
    result = resolve_lines(
        ThiefAction.REPORT_ALARM,
        HackerAction.STAY,
        CommunicatorAction.GO_ALARM_HACKER,
        full_duplex=False,
    )

    assert result.communicator_rx == (Message.REPORT_ALARM, Message.NONE)
    assert result.hacker_rx == Message.GO_ALARM
    assert result.thief_rx == Message.NONE
    assert result.dropped == (False, False, False)


def test_full_duplex_never_drops():
    """
    Test that with full_duplex on, a ground agent and the communicator
    transmitting on the same line are both delivered (6.9).
    """
    result = resolve_lines(
        ThiefAction.REPORT_ALARM,
        HackerAction.STAY,
        CommunicatorAction.GO_EXIT_THIEF,
        full_duplex=True,
    )

    assert result.thief_rx == Message.GO_EXIT
    assert result.communicator_rx == (Message.REPORT_ALARM, Message.NONE)
    assert result.dropped == (False, False, False)


@pytest.mark.parametrize(
    "thief_action, hacker_action, communicator_action, sent, dropped",
    [
        # Thief-line collision: the thief and the communicator both lose theirs.
        (
            ThiefAction.REPORT_ALARM,
            HackerAction.STAY,
            CommunicatorAction.GO_EXIT_THIEF,
            (True, False, True),
            (True, False, True),
        ),
        # Hacker-line collision while the thief's report gets through.
        (
            ThiefAction.REPORT_DONE,
            HackerAction.REPORT_ALARM,
            CommunicatorAction.WAIT_HACKER,
            (True, True, True),
            (False, True, True),
        ),
        # Everyone transmits, no collision: the communicator uses the free line.
        (
            ThiefAction.REPORT_GUARD,
            HackerAction.STAY,
            CommunicatorAction.WAIT_HACKER,
            (True, False, True),
            (False, False, False),
        ),
    ],
    ids=["thief-line-collision", "hacker-line-collision", "no-collision"],
)
def test_sent_and_dropped_flags_per_agent(
    thief_action, hacker_action, communicator_action, sent, dropped
):
    """
    Test that sent marks every agent that transmitted (dropped or not) and
    dropped marks only the messages lost in a collision, both in Agent order
    (6.8).
    """
    result = resolve_lines(
        thief_action, hacker_action, communicator_action, full_duplex=False
    )

    assert result.sent == sent
    assert result.dropped == dropped


def test_line_result_is_read_only():
    """
    Test that a LineResult cannot be changed after it is made, since the step
    function keeps it until the next step.
    """
    result = resolve_lines(
        ThiefAction.STAY, HackerAction.STAY, CommunicatorAction.SILENT, False
    )

    with pytest.raises(dataclasses.FrozenInstanceError):
        result.thief_rx = Message.DROPPED


# Coordinate fill

# The sample map's grid and alarm list (the painting's alarm first).
SAMPLE = parse_map("\n".join(MAP), **LIMITS)
GRID = SAMPLE.grid
ALARMS = SAMPLE.alarms

# The sample map with one wall at (5, 4), for line-of-sight tests.
WALLED_GRID = parse_map("\n".join(MAP[:5] + ["#...#....#"] + MAP[6:]), **LIMITS).grid

# The ground window's side, from the config.
WINDOW = 5


def open_grid(height=5, width=7):
    """
    Return an all-floor grid, for nearest tests that don't need a valid map.
    """
    return np.full((height, width), Tile.FLOOR, dtype=np.int64)


# nearest


def test_nearest_of_nothing_is_none():
    """
    Test that with no candidates there is no nearest cell.
    """
    assert nearest(open_grid(), (2, 3), []) is None


def test_nearest_picks_the_fewest_steps():
    """
    Test that the candidate the fewest BFS steps away is chosen.
    """
    assert nearest(open_grid(), (2, 3), [(0, 0), (2, 5), (4, 6)]) == (2, 5)


def test_nearest_counts_walking_steps_around_walls():
    """
    Test that walls count: a cell two columns away behind a wall is farther to
    walk than an open cell three rows away, so the open cell is nearest.
    """
    grid = open_grid(height=7, width=5)
    grid[0:6, 2] = Tile.WALL  # a wall down column 2, open only at the bottom

    assert nearest(grid, (0, 1), [(0, 3), (3, 1)]) == (3, 1)


@pytest.mark.parametrize(
    "candidates, expected",
    [
        ([(3, 3), (1, 3)], (1, 3)),
        ([(2, 5), (2, 1)], (2, 1)),
        ([(3, 2), (1, 4)], (1, 4)),
    ],
    ids=["lowest row", "then lowest column", "row before column"],
)
def test_nearest_breaks_ties_by_row_then_column(candidates, expected):
    """
    Test that between cells the same number of steps away, the lowest row
    wins, then the lowest column, whatever order they come in. In the last
    case the row and the column disagree, so the row must be checked first.
    """
    assert nearest(open_grid(), (2, 3), candidates) == expected
    assert nearest(open_grid(), (2, 3), candidates[::-1]) == expected


def test_nearest_skips_unreachable_cells():
    """
    Test that a candidate start can't walk to is ignored, even if it is
    closer, and that only unreachable candidates give None.
    """
    grid = open_grid()
    grid[:, 4] = Tile.WALL  # cuts off columns 5 and 6

    assert nearest(grid, (2, 3), [(2, 5), (0, 0)]) == (0, 0)
    assert nearest(grid, (2, 3), [(2, 5), (4, 6)]) is None


def test_nearest_can_be_the_start_itself():
    """
    Test that a candidate on the start cell is 0 steps away.
    """
    assert nearest(open_grid(), (2, 3), [(0, 0), (2, 3)]) == (2, 3)


def test_nearest_takes_a_set():
    """
    Test that a set works as the candidates, since known_alarms is a set.
    """
    assert nearest(open_grid(), (2, 3), {(0, 0), (2, 4)}) == (2, 4)


# is_visible


@pytest.mark.parametrize("target", [(5, 5), (3, 3), (7, 7), (3, 7), (7, 3), (5, 7)])
def test_cells_in_the_window_are_visible(target):
    """
    Test that the agent's own cell and every corner and edge of its 5x5
    window are visible on open floor.
    """
    assert is_visible(GRID, (5, 5), target, WINDOW)


@pytest.mark.parametrize("target", [(2, 5), (8, 5), (5, 8), (5, 2), (8, 8)])
def test_cells_outside_the_window_are_not_visible(target):
    """
    Test that a cell three steps away in either direction is outside the 5x5
    window, even with nothing in between.
    """
    assert not is_visible(GRID, (5, 5), target, WINDOW)


def test_window_size_sets_how_far_is_visible():
    """
    Test that a 3x3 window only reaches one cell, so the window size from the
    config is used.
    """
    assert is_visible(GRID, (5, 5), (6, 6), 3)
    assert not is_visible(GRID, (5, 5), (5, 7), 3)


def test_a_wall_hides_what_is_behind_it():
    """
    Test that inside the window a cell behind a wall is not visible, but the
    wall cell itself is.
    """
    assert is_visible(WALLED_GRID, (5, 3), (5, 4), WINDOW)
    assert not is_visible(WALLED_GRID, (5, 3), (5, 5), WINDOW)


# report_position


def report(message, sender, alarms=ALARMS, guard=None, grid=GRID):
    """
    Return report_position on the sample map with its alarm list.
    """
    return report_position(message, grid, sender, alarms, guard, WINDOW)


@pytest.mark.parametrize(
    "sender, expected",
    [((4, 4), HALL_ALARM), ((7, 7), PAINTING), ((1, 8), None)],
    ids=["hall alarm", "painting's alarm", "none visible"],
)
def test_report_alarm_carries_the_visible_alarm(sender, expected):
    """
    Test that REPORT_ALARM carries the alarm the sender can see, the
    painting's alarm included, or no position when none is visible.
    """
    assert report(Message.REPORT_ALARM, sender) == expected


def test_report_alarm_picks_the_nearest_of_two_visible():
    """
    Test that with two alarms in view, REPORT_ALARM carries the one fewer
    steps away.
    """
    alarms = [PAINTING, (3, 3), (3, 6)]

    assert report(Message.REPORT_ALARM, (3, 5), alarms=alarms) == (3, 6)


def test_report_alarm_ignores_an_alarm_behind_a_wall():
    """
    Test that an alarm inside the window but behind a wall is not reported.
    """
    alarms = [PAINTING, (5, 5)]

    assert report(Message.REPORT_ALARM, (5, 3), alarms=alarms, grid=WALLED_GRID) is None


def test_report_alarm_reads_the_alarm_list_not_the_grid():
    """
    Test that REPORT_ALARM only knows the alarms it is given: standing next to
    the ALARM tile with an empty list reports nothing.
    """
    assert report(Message.REPORT_ALARM, (4, 4), alarms=[]) is None


@pytest.mark.parametrize(
    "guard, expected",
    [((6, 7), (6, 7)), ((8, 2), None), (None, None)],
    ids=["visible", "out of view", "no guard"],
)
def test_report_guard_carries_the_guard_only_if_seen(guard, expected):
    """
    Test that REPORT_GUARD carries the guard's position only when the sender
    can see it.
    """
    assert report(Message.REPORT_GUARD, (5, 5), guard=guard) == expected


def test_report_guard_behind_a_wall_carries_nothing():
    """
    Test that a guard inside the window but behind a wall is not reported.
    """
    assert report(Message.REPORT_GUARD, (5, 3), guard=(5, 5), grid=WALLED_GRID) is None


def test_report_done_carries_nothing():
    """
    Test that REPORT_DONE has no position, even with an alarm and the guard in
    view.
    """
    assert report(Message.REPORT_DONE, (4, 4), guard=(4, 5)) is None


@pytest.mark.parametrize(
    "message", [Message.REPORT_ALARM, Message.REPORT_GUARD, Message.REPORT_DONE]
)
def test_an_exited_sender_reports_nothing(message):
    """
    Test that a sender that has exited (None) carries no position.
    """
    assert report(message, None, guard=(5, 5)) is None


# instruction_position


def instruct(message, receiver=(5, 5), known=(), guard_last_reported=None):
    """
    Return instruction_position on the sample map.
    """
    return instruction_position(
        message, GRID, receiver, PAINTING, ENTRANCE, set(known), guard_last_reported
    )


@pytest.mark.parametrize("receiver", [(5, 5), None])
def test_go_painting_and_go_exit_carry_fixed_cells(receiver):
    """
    Test that GO_PAINTING carries the painting and GO_EXIT the exit, wherever
    the receiver is.
    """
    assert instruct(Message.GO_PAINTING, receiver=receiver) == PAINTING
    assert instruct(Message.GO_EXIT, receiver=receiver) == ENTRANCE


def test_go_alarm_carries_the_known_alarm_nearest_the_hacker():
    """
    Test that GO_ALARM carries the known alarm the fewest steps from the
    hacker.
    """
    known = [PAINTING, HALL_ALARM]

    assert instruct(Message.GO_ALARM, receiver=(2, 2), known=known) == HALL_ALARM
    assert instruct(Message.GO_ALARM, receiver=(7, 7), known=known) == PAINTING


def test_go_alarm_only_uses_known_alarms():
    """
    Test that GO_ALARM ignores an alarm the communicator hasn't been told
    about, even if it is nearer, and carries nothing when none is known.
    """
    assert instruct(Message.GO_ALARM, receiver=(3, 4), known=[PAINTING]) == PAINTING
    assert instruct(Message.GO_ALARM, receiver=(3, 4), known=[]) is None


def test_go_alarm_to_an_exited_hacker_carries_nothing():
    """
    Test that GO_ALARM with no receiver position (exited) carries nothing.
    """
    assert instruct(Message.GO_ALARM, receiver=None, known=[PAINTING]) is None


@pytest.mark.parametrize("last", [(6, 6), None], ids=["reported", "never"])
def test_guard_warning_carries_the_last_reported_position(last):
    """
    Test that GUARD_WARNING carries where the guard was last reported, or
    nothing if it never was.
    """
    assert instruct(Message.GUARD_WARNING, guard_last_reported=last) == last


def test_wait_carries_nothing():
    """
    Test that WAIT has no position.
    """
    assert instruct(Message.WAIT, known=[PAINTING], guard_last_reported=(6, 6)) is None


def test_a_reported_alarm_becomes_the_go_alarm_target():
    """
    Test the round trip: the thief reports the hall alarm, the step function
    writes it to the communicator's map, and GO_ALARM then sends the hacker
    there.
    """
    comm_map = CommunicatorMap.from_grid_map(SAMPLE, max_map_size=(16, 12))

    reported = report(Message.REPORT_ALARM, (4, 4))
    comm_map.write_alarm(reported)
    target = instruction_position(
        Message.GO_ALARM,
        GRID,
        (2, 6),
        PAINTING,
        ENTRANCE,
        comm_map.known_alarms,
        comm_map.guard_last_reported,
    )

    assert target == HALL_ALARM
