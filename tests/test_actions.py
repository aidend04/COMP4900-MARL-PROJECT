import pytest

from heist_env.actions import (
    MOVES,
    CommunicatorAction,
    ExitOutcome,
    GroundAgentAction,
    HackerAction,
    ThiefAction,
    exit_outcome,
    move,
    steal,
)
from heist_env.grid_map import parse_map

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


# A valid 10x10 map: the entrance on the left border at (1, 0), a hall alarm at
# (3, 3) and the painting at (8, 8).
MAP = [
    "##########",
    "E........#",
    "#........#",
    "#..A.....#",
    "#........#",
    "#........#",
    "#........#",
    "#........#",
    "#.......P#",
    "##########",
]
ENTRANCE, HALL_ALARM, PAINTING = (1, 0), (3, 3), (8, 8)

GRID = parse_map(
    "\n".join(MAP),
    painting_min_distance=10,
    min_map_size=(10, 10),
    max_map_size=(16, 12),
    n_max_hall_alarms=2,
).grid


# Moving


@pytest.mark.parametrize(
    "action, expected",
    [
        (GroundAgentAction.UP, (3, 4)),
        (GroundAgentAction.DOWN, (5, 4)),
        (GroundAgentAction.LEFT, (4, 3)),
        (GroundAgentAction.RIGHT, (4, 5)),
        (GroundAgentAction.STAY, (4, 4)),
    ],
)
def test_each_move_goes_one_cell(action, expected):
    """
    Test that UP, DOWN, LEFT and RIGHT each move a ground agent one cell on open
    floor, and STAY leaves it where it is.
    """
    assert move(GRID, (4, 4), action) == expected


@pytest.mark.parametrize(
    "position, action",
    [
        ((1, 1), GroundAgentAction.UP),
        ((2, 1), GroundAgentAction.LEFT),
        ((8, 8), GroundAgentAction.RIGHT),
        ((8, 8), GroundAgentAction.DOWN),
    ],
)
def test_moving_into_a_wall_stays_put(position, action):
    """
    Test that moving into a wall cell leaves the agent where it is.
    """
    assert move(GRID, position, action) == position


def test_moving_off_the_grid_stays_put():
    """
    Test that stepping out of the entrance, off the edge of the grid, leaves the
    agent where it is.
    """
    assert move(GRID, ENTRANCE, GroundAgentAction.LEFT) == ENTRANCE


@pytest.mark.parametrize(
    "start, action, target",
    [
        ((4, 4), GroundAgentAction.UP, (3, 4)),
        ((3, 4), GroundAgentAction.LEFT, HALL_ALARM),
        ((8, 7), GroundAgentAction.RIGHT, PAINTING),
        ((1, 1), GroundAgentAction.LEFT, ENTRANCE),
    ],
    ids=["floor", "hall-alarm", "painting", "entrance"],
)
def test_agents_can_walk_onto_every_walkable_tile(start, action, target):
    """
    Test that an agent can step onto floor, a hall alarm, the painting and the
    entrance/exit, since all four are walkable.
    """
    assert move(GRID, start, action) == target


@pytest.mark.parametrize("name", ["UP", "DOWN", "LEFT", "RIGHT", "STAY"])
def test_thief_and_hacker_move_the_same_way(name):
    """
    Test that a ThiefAction and the HackerAction with the same ID give the same
    result, since both use GroundAgentAction's IDs.
    """
    assert move(GRID, (4, 4), ThiefAction[name]) == move(
        GRID, (4, 4), HackerAction[name]
    )


# Stealing


def test_steal_on_the_painting_picks_it_up():
    """
    Test that STEAL on the painting cell makes the thief carry the painting.
    """
    assert steal(PAINTING, PAINTING, carrying=False) is True


def test_steal_off_the_painting_does_nothing():
    """
    Test that STEAL anywhere else leaves the thief not carrying.
    """
    assert steal((8, 7), PAINTING, carrying=False) is False


@pytest.mark.parametrize("position", [PAINTING, (4, 4)], ids=["on", "off"])
def test_carrying_stays_true(position):
    """
    Test that a thief already carrying the painting keeps carrying it, on or off
    the painting cell: steal() can only turn carrying on, never off.
    """
    assert steal(position, PAINTING, carrying=True) is True


# EXIT


@pytest.mark.parametrize("painting_stolen", [False, True])
def test_exit_off_the_exit_cell_does_nothing(painting_stolen):
    """
    Test that EXIT anywhere but the entrance/exit cell has no outcome (None),
    before or after the steal.
    """
    assert exit_outcome((1, 1), ENTRANCE, painting_stolen) is None


def test_exit_before_the_steal_is_early():
    """
    Test that EXIT on the exit cell before the painting is stolen is EARLY: the
    episode ends at once with -2.
    """
    assert exit_outcome(ENTRANCE, ENTRANCE, painting_stolen=False) is (
        ExitOutcome.EARLY
    )


def test_exit_after_the_steal_is_safe_for_either_agent():
    """
    Test that EXIT on the exit cell after the steal is SAFE, for the thief and
    for the hacker alike: exit_outcome() takes only the position, so the hacker
    (who never carries) gets SAFE once the thief has the painting.
    """
    assert exit_outcome(ENTRANCE, ENTRANCE, painting_stolen=True) is (ExitOutcome.SAFE)


def test_exit_outcomes_are_safe_and_early():
    """
    Test that ExitOutcome has exactly two outcomes, SAFE and EARLY.
    """
    assert {o.name for o in ExitOutcome} == {"SAFE", "EARLY"}
