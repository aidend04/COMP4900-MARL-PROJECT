import pytest

from heist_env.actions import (
    MOVES,
    CommunicatorAction,
    GroundAgentAction,
    HackerAction,
    ThiefAction,
)

# The expected IDs are copied from the Action IDs table in CLAUDE.md.


def test_thief_action_ids_match_claude_md():
    """
    Test that every thief action has the ID fixed in CLAUDE.md's Action IDs
    table, and that there are no extra actions.
    """
    assert {a.name: a.value for a in ThiefAction} == {
        "UP": 0,
        "DOWN": 1,
        "LEFT": 2,
        "RIGHT": 3,
        "STAY": 4,
        "STEAL": 5,
        "EXIT": 6,
        "REPORT_ALARM": 7,
        "REPORT_GUARD": 8,
        "REPORT_DONE": 9,
    }


def test_hacker_action_ids_match_claude_md():
    """
    Test that every hacker action has the ID fixed in CLAUDE.md's Action IDs
    table, and that there are no extra actions.
    """
    assert {a.name: a.value for a in HackerAction} == {
        "UP": 0,
        "DOWN": 1,
        "LEFT": 2,
        "RIGHT": 3,
        "STAY": 4,
        "HACK": 5,
        "RELEASE": 6,
        "TRIP": 7,
        "EXIT": 8,
        "REPORT_ALARM": 9,
        "REPORT_GUARD": 10,
        "REPORT_DONE": 11,
    }


def test_communicator_action_ids_match_claude_md():
    """
    Test that every communicator action has the ID fixed in CLAUDE.md's Action
    IDs table, with the receiver in each name, and that there are no extra
    actions.
    """
    assert {a.name: a.value for a in CommunicatorAction} == {
        "SILENT": 0,
        "GO_PAINTING_THIEF": 1,
        "GO_EXIT_THIEF": 2,
        "WAIT_THIEF": 3,
        "GUARD_WARNING_THIEF": 4,
        "GO_PAINTING_HACKER": 5,
        "GO_EXIT_HACKER": 6,
        "WAIT_HACKER": 7,
        "GUARD_WARNING_HACKER": 8,
        "GO_ALARM_HACKER": 9,
    }


def test_action_counts_match_the_spec():
    """
    Test that the thief has 10 actions, the hacker 12 and the communicator 10,
    as the agent table in CLAUDE.md says.
    """
    assert len(ThiefAction) == 10
    assert len(HackerAction) == 12
    assert len(CommunicatorAction) == 10


def test_ground_agent_actions_are_the_shared_moves():
    """
    Test that GroundAgentAction is exactly the actions the thief and the hacker
    share with the same name and ID: the five moves. EXIT and the REPORT_*
    actions share a name but not an ID, so they are left out.
    """
    thief = {(a.name, a.value) for a in ThiefAction}
    hacker = {(a.name, a.value) for a in HackerAction}
    shared = thief & hacker

    assert {(a.name, a.value) for a in GroundAgentAction} == shared
    assert shared == {("UP", 0), ("DOWN", 1), ("LEFT", 2), ("RIGHT", 3), ("STAY", 4)}


@pytest.mark.parametrize(
    "name, step",
    [("UP", (-1, 0)), ("DOWN", (1, 0)), ("LEFT", (0, -1)), ("RIGHT", (0, 1))]
    + [("STAY", (0, 0))],
)
def test_moves_step_one_cell_or_stay(name, step):
    """
    Test that UP, DOWN, LEFT and RIGHT each step exactly one cell as (row, col),
    STAY does not move, and the thief's and hacker's move IDs are the same.
    """
    assert MOVES[GroundAgentAction[name]] == step
    assert MOVES[ThiefAction[name]] == step
    assert MOVES[HackerAction[name]] == step
    assert ThiefAction[name] == HackerAction[name]


def test_only_move_actions_are_in_moves():
    """
    Test that MOVES holds exactly the five move actions, so `action in MOVES`
    tells a move apart from every other action.
    """
    assert set(MOVES) == set(GroundAgentAction)
    assert HackerAction.HACK not in MOVES
    assert ThiefAction.STEAL not in MOVES


def test_moves_is_read_only():
    """
    Test that MOVES cannot be changed at runtime, like GRID_COLOURS in tiles.py.
    """
    with pytest.raises(TypeError):
        MOVES[ThiefAction.UP] = (0, 0)
