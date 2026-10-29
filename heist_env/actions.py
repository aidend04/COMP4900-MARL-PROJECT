from enum import IntEnum
from types import MappingProxyType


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


# The (row, col) step for each move action. The thief and the hacker share the
# IDs 0 to 4 for these, and an IntEnum looks up by its value, so
# MOVES[HackerAction.UP] works as well as MOVES[ThiefAction.UP].
MOVES = MappingProxyType(
    {
        ThiefAction.UP: (-1, 0),
        ThiefAction.DOWN: (1, 0),
        ThiefAction.LEFT: (0, -1),
        ThiefAction.RIGHT: (0, 1),
        ThiefAction.STAY: (0, 0),
    }
)

# Later in this file (one card each; each takes plain values, not a shared
# state object, so it can be tested without step()):
#   - Moving: one cell per move; a wall or padding cell leaves the agent where
#     it is (not masked); both ground agents may share a cell.
#   - Stealing: thief only, on the painting cell, while not carrying.
#   - EXIT: on the exit cell only. After the steal the agent leaves the grid for
#     good; before the steal it is an early exit (-2, episode ends).
#   - HACK, RELEASE, TRIP: take the alarm zones as input (one set of cells per
#     alarm) until Ethan's alarm code exists.
