import pytest
from limits import LIMITS
from sample_map import ENTRANCE, HALL_ALARM, MAP, PAINTING

from heist_env.actions import (
    MOVES,
    CommunicatorAction,
    ExitOutcome,
    GroundAgentAction,
    HackerAction,
    ThiefAction,
    exit_outcome,
    hacker_alarm_action,
    move,
    steal,
)
from heist_env.agents import Agent
from heist_env.alarms import PAINTING_ALARM, Alarms, AlarmState
from heist_env.grid_map import parse_map
from heist_env.masks import action_masks

GRID = parse_map("\n".join(MAP), **LIMITS).grid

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
    Test that STEAL on the painting cell, with the painting's alarm held,
    makes the thief carry the painting.
    """
    assert steal(PAINTING, PAINTING, carrying=False, painting_alarm_held=True) is True


def test_steal_without_the_hold_does_nothing():
    """
    Test that STEAL on the painting cell does nothing while the hacker does not
    hold the painting's alarm (an action sent against the mask).
    """
    assert steal(PAINTING, PAINTING, carrying=False, painting_alarm_held=False) is False


def test_steal_off_the_painting_does_nothing():
    """
    Test that STEAL anywhere else leaves the thief not carrying.
    """
    assert steal((8, 7), PAINTING, carrying=False, painting_alarm_held=True) is False


@pytest.mark.parametrize("held", [True, False], ids=["held", "not-held"])
@pytest.mark.parametrize("position", [PAINTING, (4, 4)], ids=["on", "off"])
def test_carrying_stays_true(position, held):
    """
    Test that a thief already carrying the painting keeps carrying it, on or off
    the painting cell and with or without the hold: steal() can only turn
    carrying on, never off.
    """
    assert steal(position, PAINTING, carrying=True, painting_alarm_held=held) is True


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


# HACK, RELEASE and TRIP

# Hacker positions on the sample map with r = 1: inside the hall alarm's zone
# (index 1, the 3x3 square around HALL_ALARM), inside the painting's zone (index
# 0, cut to 4 cells by the walls), and outside every zone.
IN_HALL_ZONE, IN_PAINTING_ZONE, OUTSIDE = (4, 4), (7, 7), (5, 5)
HALL_INDEX, PAINTING_INDEX = 1, 0

ALARM_ACTIONS = (HackerAction.HACK, HackerAction.RELEASE, HackerAction.TRIP)


@pytest.fixture
def alarms():
    """
    Fixture for fresh Alarms on the sample map with r = 1: the painting's alarm
    (index 0) and the hall alarm (index 1), both ARMED.
    """
    return Alarms(parse_map("\n".join(MAP), **LIMITS), radius=1)


def all_armed(alarms):
    """
    Return whether every alarm is ARMED and nothing has gone off this step.
    """
    return (
        all(state == AlarmState.ARMED for state in alarms.states) and not alarms.alerts
    )


@pytest.mark.parametrize(
    "position, index",
    [
        (IN_HALL_ZONE, HALL_INDEX),
        (HALL_ALARM, HALL_INDEX),
        (IN_PAINTING_ZONE, PAINTING_INDEX),
        (PAINTING, PAINTING_INDEX),
    ],
)
def test_hack_inside_a_zone_disables_that_alarm(alarms, position, index):
    """
    Test that HACK anywhere inside a zone disables that alarm only, makes it the
    held alarm, and notifies nobody.
    """
    assert hacker_alarm_action(alarms, position, HackerAction.HACK) == index

    assert alarms.held == index
    assert alarms.states[index] == AlarmState.DISABLED
    assert alarms.states[1 - index] == AlarmState.ARMED
    assert alarms.alerts == []


def test_hack_again_keeps_holding(alarms):
    """
    Test that choosing HACK again on later steps keeps the alarm disabled: the
    hold lasts as long as the hacker keeps choosing HACK.
    """
    for _ in range(5):
        alarms.begin_step()
        assert (
            hacker_alarm_action(alarms, IN_HALL_ZONE, HackerAction.HACK) == HALL_INDEX
        )

    assert alarms.held == HALL_INDEX
    assert alarms.states[HALL_INDEX] == AlarmState.DISABLED


@pytest.mark.parametrize("action", [HackerAction.HACK, HackerAction.TRIP])
def test_hack_and_trip_outside_every_zone_do_nothing(alarms, action):
    """
    Test that HACK and TRIP outside every zone do nothing and do not raise.
    """
    assert hacker_alarm_action(alarms, OUTSIDE, action) is None
    assert all_armed(alarms)


def test_release_re_arms_the_held_alarm(alarms):
    """
    Test that RELEASE re-arms the held alarm and returns its index, so the
    hacker is no longer holding.
    """
    hacker_alarm_action(alarms, IN_HALL_ZONE, HackerAction.HACK)
    alarms.begin_step()

    assert hacker_alarm_action(alarms, IN_HALL_ZONE, HackerAction.RELEASE) == HALL_INDEX
    assert alarms.held is None
    assert all_armed(alarms)


@pytest.mark.parametrize("position", [IN_HALL_ZONE, OUTSIDE])
def test_release_while_not_holding_does_nothing(alarms, position):
    """
    Test that RELEASE while not holding does nothing and does not raise, inside
    a zone or not.
    """
    assert hacker_alarm_action(alarms, position, HackerAction.RELEASE) is None
    assert all_armed(alarms)


def test_trip_inside_a_zone_sets_that_alarm_off(alarms):
    """
    Test that TRIP inside a zone puts that alarm in ALERT and queues it for the
    guard, without counting as a thief alert.
    """
    assert hacker_alarm_action(alarms, IN_HALL_ZONE, HackerAction.TRIP) == HALL_INDEX

    assert alarms.states[HALL_INDEX] == AlarmState.ALERT
    assert alarms.states[PAINTING_INDEX] == AlarmState.ARMED
    assert alarms.alerts == [HALL_ALARM]
    assert alarms.check_thief(OUTSIDE) == 0


def test_trip_while_holding_does_nothing(alarms):
    """
    Test that TRIP while holding does nothing: the alarm stays disabled and the
    guard is not notified.
    """
    hacker_alarm_action(alarms, IN_HALL_ZONE, HackerAction.HACK)
    alarms.begin_step()

    assert hacker_alarm_action(alarms, IN_HALL_ZONE, HackerAction.TRIP) is None
    assert alarms.held == HALL_INDEX
    assert alarms.alerts == []


def test_hack_the_step_after_a_trip(alarms):
    """
    Test that the hacker can HACK an alarm the step after tripping it, since
    begin_step puts an ALERT back to ARMED before stage 4.
    """
    hacker_alarm_action(alarms, IN_HALL_ZONE, HackerAction.TRIP)
    alarms.begin_step()

    assert hacker_alarm_action(alarms, IN_HALL_ZONE, HackerAction.HACK) == HALL_INDEX
    assert alarms.states[HALL_INDEX] == AlarmState.DISABLED


@pytest.mark.parametrize(
    "action", [a for a in HackerAction if a not in ALARM_ACTIONS], ids=str
)
def test_other_actions_do_nothing(alarms, action):
    """
    Test that every action other than HACK, RELEASE and TRIP returns None and
    leaves the alarms alone, even inside a zone.
    """
    assert hacker_alarm_action(alarms, IN_HALL_ZONE, action) is None
    assert all_armed(alarms)


@pytest.mark.parametrize("action", ALARM_ACTIONS, ids=str)
def test_an_exited_hacker_does_nothing(alarms, action):
    """
    Test that an exited hacker (position None) can't act on any alarm.
    """
    assert hacker_alarm_action(alarms, None, action) is None
    assert all_armed(alarms)


def hacker_mask(alarms, hacker_position):
    """
    Return the set of hacker actions action_masks allows, with holding read
    from alarms.held as the step function will.
    """
    masks = action_masks(
        thief_position=OUTSIDE,
        hacker_position=hacker_position,
        carrying=False,
        holding=alarms.held is not None,
        painting_alarm_held=alarms.held == PAINTING_ALARM,
        thief_exited=False,
        hacker_exited=False,
        painting_position=PAINTING,
        entrance_exit_cell=ENTRANCE,
        alarm_zones=alarms.zones,
        no_communication=False,
    )
    return {HackerAction(i) for i, ok in enumerate(masks[Agent.HACKER]) if ok}


def test_hack_freezes_the_hacker_until_release(alarms):
    """
    Test that the masks and Alarms agree on the freeze: after HACK the hacker's
    only actions are HACK and RELEASE, and after RELEASE it can move, TRIP and
    HACK again, but not RELEASE.
    """
    hacker_alarm_action(alarms, IN_HALL_ZONE, HackerAction.HACK)
    assert hacker_mask(alarms, IN_HALL_ZONE) == {
        HackerAction.HACK,
        HackerAction.RELEASE,
    }

    alarms.begin_step()
    hacker_alarm_action(alarms, IN_HALL_ZONE, HackerAction.RELEASE)
    allowed = hacker_mask(alarms, IN_HALL_ZONE)

    assert set(GroundAgentAction) <= allowed
    assert {HackerAction.HACK, HackerAction.TRIP} <= allowed
    assert HackerAction.RELEASE not in allowed
