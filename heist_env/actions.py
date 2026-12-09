"""
The three agents' action IDs and the action rules that act on the grid:
moves, STEAL, EXIT and the hacker's HACK, RELEASE and TRIP.
"""

from enum import Enum, IntEnum
from types import MappingProxyType
from typing import Optional

import numpy as np

from heist_env.alarms import Alarms
from heist_env.tiles import is_walkable


class ThiefAction(IntEnum):
    """
    The thief's 10 actions. The values are the action IDs fixed in CLAUDE.md
    and must never change; trained models and tests depend on them.
    """

    UP = 0
    DOWN = 1
    LEFT = 2
    RIGHT = 3
    STAY = 4
    STEAL = 5
    EXIT = 6
    REPORT_ALARM = 7
    REPORT_GUARD = 8
    REPORT_DONE = 9


class HackerAction(IntEnum):
    """
    The hacker's 12 actions. The values are the action IDs fixed in CLAUDE.md
    and must never change.
    """

    UP = 0
    DOWN = 1
    LEFT = 2
    RIGHT = 3
    STAY = 4
    HACK = 5
    RELEASE = 6
    TRIP = 7
    EXIT = 8
    REPORT_ALARM = 9
    REPORT_GUARD = 10
    REPORT_DONE = 11


class CommunicatorAction(IntEnum):
    """
    The communicator's 10 actions. Each one other than SILENT sends one message
    to one ground agent (see COMMUNICATOR_MESSAGES in radio.py). The values are
    the action IDs fixed in CLAUDE.md and must never change.
    """

    SILENT = 0
    GO_PAINTING_THIEF = 1
    GO_EXIT_THIEF = 2
    WAIT_THIEF = 3
    GUARD_WARNING_THIEF = 4
    GO_PAINTING_HACKER = 5
    GO_EXIT_HACKER = 6
    WAIT_HACKER = 7
    GUARD_WARNING_HACKER = 8
    GO_ALARM_HACKER = 9


class GroundAgentAction(IntEnum):
    """
    The actions the thief and the hacker share with the same ID: the five moves
    (IDs 0 to 4). An IntEnum compares by its value, so GroundAgentAction.UP ==
    ThiefAction.UP == HackerAction.UP.

    EXIT and the REPORT_* actions are also on both agents, but with different
    IDs (EXIT is 6 for the thief and 8 for the hacker), so they are not here.
    """

    UP = 0
    DOWN = 1
    LEFT = 2
    RIGHT = 3
    STAY = 4


# The (row, col) step for each move action. Because an IntEnum looks up by its
# value, MOVES[ThiefAction.UP] and MOVES[HackerAction.UP] work as well.
MOVES = MappingProxyType(
    {
        GroundAgentAction.UP: (-1, 0),
        GroundAgentAction.DOWN: (1, 0),
        GroundAgentAction.LEFT: (0, -1),
        GroundAgentAction.RIGHT: (0, 1),
        GroundAgentAction.STAY: (0, 0),
    }
)

# The functions below run in steps 3 (moves) and 4 (STEAL, EXIT, HACK, RELEASE
# and TRIP) of the step order in CLAUDE.md. Each takes plain values, not a shared
# state object, so it can be tested without step(); the one exception is
# hacker_alarm_action, which acts on the episode's Alarms. The action masks
# already stop invalid actions, but each function still checks its own rule so
# it is safe on its own.


def move(
    grid: np.ndarray,
    position: tuple[int, int],
    action: GroundAgentAction,
) -> tuple[int, int]:
    """
    Return a ground agent's position after a move action.

    A move goes one cell. Moving into a wall, padding or off the grid leaves the
    agent where it is; this is not masked. Both ground agents may stand on the
    same cell, so the other agent's position does not matter.

    Parameters:
        grid: The episode's map grid, as Tile values.
        position: The agent's (row, col) before the move.
        action: UP, DOWN, LEFT, RIGHT or STAY (a ThiefAction or HackerAction
            with the same ID works too).

    Returns:
        The agent's (row, col) after the move.
    """
    d_row, d_col = MOVES[action]
    row, col = position[0] + d_row, position[1] + d_col
    height, width = grid.shape

    # Off the grid (e.g. stepping out of the entrance on the border) or into a
    # cell that is not walkable: stay put.
    if not (0 <= row < height and 0 <= col < width) or not is_walkable(grid[row, col]):
        return position

    return row, col


def steal(
    thief_position: tuple[int, int],
    painting_position: tuple[int, int],
    carrying: bool,
    painting_alarm_held: bool,
) -> bool:
    """
    Return whether the thief carries the painting after STEAL.

    STEAL works only for the thief, only on the painting cell, only while it
    is not already carrying, and only while the hacker holds the painting's
    alarm disabled. The hacker has no STEAL action. A STEAL that breaks a rule
    (sent against the mask) does nothing.

    Call this only when the thief chose STEAL this step; the caller stores the
    result as the thief's carrying flag.

    Parameters:
        thief_position: (row, col) of the thief.
        painting_position: (row, col) of the painting.
        carrying: Whether the thief already carries the painting.
        painting_alarm_held: Whether the hacker holds the painting's alarm
            disabled at the start of stage 4 (Alarms.held == PAINTING_ALARM).

    Returns:
        True if the thief carries the painting after this step.
    """
    return carrying or (thief_position == painting_position and painting_alarm_held)


class ExitOutcome(Enum):
    """
    What an EXIT does (see "Episode end" in CLAUDE.md).

    SAFE: after the steal. The agent leaves the grid for good: it is safe,
    cannot come back, and can no longer move or use the radio. The episode goes
    on until both ground agents are out (reward 0).

    EARLY: before the steal. The episode ends at once with -2.
    """

    # A plain Enum, not an IntEnum, since these are never used as IDs.
    SAFE = "safe"
    EARLY = "early"


def exit_outcome(
    position: tuple[int, int],
    entrance_exit_cell: tuple[int, int],
    painting_stolen: bool,
) -> Optional[ExitOutcome]:
    """
    Return what a ground agent's EXIT does this step.

    EXIT works only on the entrance/exit cell. Whether it is safe depends on
    whether the painting has been stolen yet, for either ground agent: the
    hacker's EXIT is safe once the thief has the painting.

    The step function uses the outcome: it marks a SAFE agent as exited (its
    mask then keeps only STAY), ends the episode on EARLY (reward -2), and
    checks for a win in step 8 (the thief has the painting and both have
    exited).

    Parameters:
        position: (row, col) of the agent using EXIT.
        entrance_exit_cell: (row, col) of the entrance/exit.
        painting_stolen: Whether the thief has stolen the painting.

    Returns:
        SAFE or EARLY, or None if the agent is not on the exit cell.
    """
    if position != entrance_exit_cell:
        return None
    return ExitOutcome.SAFE if painting_stolen else ExitOutcome.EARLY


def hacker_alarm_action(
    alarms: Alarms,
    hacker_position: Optional[tuple[int, int]],
    action: int,
) -> Optional[int]:
    """
    Apply the hacker's HACK, RELEASE or TRIP to the alarms (cards "Hacking: HACK
    and RELEASE" and "Hacking: TRIP").

    Rules (see "Alarms, painting and line of sight" in CLAUDE.md):
        - HACK: only inside an alarm zone. It disables that alarm; choosing HACK
          again while holding keeps it disabled.
        - RELEASE: only while holding. It re-arms the held alarm.
        - TRIP: only inside an alarm zone and only while not holding. It sets
          that alarm off on purpose and notifies the guard. It costs the hacker
          its action for the step and no -0.125.
        - Any other action does nothing here.

    The freeze is not handled here: while holding, the masks leave only HACK
    and RELEASE, using holding = alarms.held is not None. Alarms does the state
    changes and the alerts; this function only picks which alarm to act on.

    Call this in stage 4, after alarms.begin_step(), with the hacker's action
    for the step. An invalid action (HACK or TRIP outside every zone, RELEASE
    while not holding, TRIP while holding) does nothing, like a move into a
    wall, so Alarms never raises.

    Parameters:
        alarms: The episode's Alarms. Changed in place.
        hacker_position: (row, col) of the hacker, or None once it has exited.
        action: The hacker's action ID this step.

    Returns:
        The index of the alarm the action acted on, or None if it did nothing.
    """

    # Only HACK, RELEASE and TRIP act on alarms, and an exited hacker can't act.
    if (
        action not in (HackerAction.HACK, HackerAction.RELEASE, HackerAction.TRIP)
        or hacker_position is None
    ):
        return None

    # RELEASE acts on the held alarm, wherever the hacker is. Save its index
    # first: held reads None once the alarm is re-armed.
    if action == HackerAction.RELEASE:
        held = alarms.held
        if held is None:
            return None
        alarms.release(held)
        return held

    # HACK and TRIP act on the zone the hacker is standing in.
    zone_index = alarms.zone_at(hacker_position)
    if zone_index is None:
        return None

    # A holding hacker can only keep holding (HACK) or RELEASE, not TRIP.
    if action == HackerAction.TRIP and alarms.held is not None:
        return None

    # Otherwise HACK disables the alarm (or keeps holding it) and TRIP sets it off.
    if action == HackerAction.HACK:
        alarms.hack(zone_index)
        return zone_index
    if action == HackerAction.TRIP:
        alarms.trip(zone_index)
        return zone_index
