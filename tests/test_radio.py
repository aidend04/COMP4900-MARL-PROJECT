import pytest

from heist_env.actions import CommunicatorAction, HackerAction, ThiefAction
from heist_env.agents import Agent
from heist_env.radio import (
    COMMUNICATOR_MESSAGES,
    HACKER_MESSAGES,
    THIEF_MESSAGES,
    Message,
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
