import dataclasses

import pytest

from heist_env.actions import CommunicatorAction, HackerAction, ThiefAction
from heist_env.agents import Agent
from heist_env.radio import (
    COMMUNICATOR_MESSAGES,
    HACKER_MESSAGES,
    THIEF_MESSAGES,
    Message,
    resolve_lines,
)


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

    assert result.thief_receives == Message.NONE
    assert result.hacker_receives == Message.NONE
    assert result.communicator_receives == (Message.NONE, Message.NONE)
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

    assert result.communicator_receives == (THIEF_MESSAGES[report], Message.NONE)
    assert result.hacker_receives == Message.NONE


@pytest.mark.parametrize("report", list(HACKER_MESSAGES))
def test_a_hacker_report_reaches_the_communicator_on_the_hacker_line(report):
    """
    Test that each hacker report arrives in the communicator's hacker-line slot,
    with NONE on the thief line and nothing for the thief.
    """
    result = resolve_lines(
        ThiefAction.STAY, report, CommunicatorAction.SILENT, full_duplex=False
    )

    assert result.communicator_receives == (Message.NONE, HACKER_MESSAGES[report])
    assert result.thief_receives == Message.NONE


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

    assert result.communicator_receives == (Message.REPORT_ALARM, Message.REPORT_GUARD)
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
        Agent.THIEF: result.thief_receives,
        Agent.HACKER: result.hacker_receives,
    }
    other = Agent.HACKER if receiver is Agent.THIEF else Agent.THIEF

    assert received[receiver] == message
    assert received[other] == Message.NONE
    assert result.communicator_receives == (Message.NONE, Message.NONE)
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

    assert result.thief_receives == Message.DROPPED
    assert result.communicator_receives == (Message.DROPPED, Message.NONE)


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

    assert result.hacker_receives == Message.DROPPED
    assert result.thief_receives == Message.NONE
    assert result.communicator_receives == (Message.REPORT_DONE, Message.DROPPED)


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

    assert result.communicator_receives == (Message.REPORT_ALARM, Message.NONE)
    assert result.hacker_receives == Message.GO_ALARM
    assert result.thief_receives == Message.NONE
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

    assert result.thief_receives == Message.GO_EXIT
    assert result.communicator_receives == (Message.REPORT_ALARM, Message.NONE)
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
        result.thief_receives = Message.DROPPED
