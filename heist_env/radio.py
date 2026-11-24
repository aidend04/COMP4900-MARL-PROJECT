from dataclasses import dataclass
from enum import IntEnum
from types import MappingProxyType
from typing import Iterable, Optional, Sequence

import numpy as np

from heist_env.actions import CommunicatorAction, HackerAction, ThiefAction
from heist_env.agents import Agent
from heist_env.grid_map import bfs_distances
from heist_env.line_of_sight import has_line_of_sight

# Imports go one way: agents <- actions <- radio <- masks. radio also reads
# grid_map and line_of_sight, which import neither.

# Naming: tx is a message an agent transmits, rx is one it receives.


class Message(IntEnum):
    """
    Message types for the message slot in every observation. The values are the
    message IDs fixed in CLAUDE.md and must never change.

    NONE means nothing arrived on the line this step. DROPPED means the ground
    agent and the communicator transmitted on the same line in the same step,
    so both messages were lost.
    """

    NONE = 0
    REPORT_ALARM = 1
    REPORT_GUARD = 2
    REPORT_DONE = 3
    GO_PAINTING = 4
    GO_EXIT = 5
    GO_ALARM = 6
    WAIT = 7
    GUARD_WARNING = 8
    DROPPED = 9


# The message each thief report action sends to the communicator.
THIEF_MESSAGES = MappingProxyType(
    {
        ThiefAction.REPORT_ALARM: Message.REPORT_ALARM,
        ThiefAction.REPORT_GUARD: Message.REPORT_GUARD,
        ThiefAction.REPORT_DONE: Message.REPORT_DONE,
    }
)

# The same for the hacker. Its report IDs (9 to 11) differ from the thief's
# (7 to 9), which is why each agent has its own map.
HACKER_MESSAGES = MappingProxyType(
    {
        HackerAction.REPORT_ALARM: Message.REPORT_ALARM,
        HackerAction.REPORT_GUARD: Message.REPORT_GUARD,
        HackerAction.REPORT_DONE: Message.REPORT_DONE,
    }
)

# The message and the receiving ground agent for each communicator action
# except SILENT. The line resolution uses the receiver to know which line the
# message goes on.
COMMUNICATOR_MESSAGES = MappingProxyType(
    {
        CommunicatorAction.GO_PAINTING_THIEF: (
            Message.GO_PAINTING,
            Agent.THIEF,
        ),
        CommunicatorAction.GO_EXIT_THIEF: (
            Message.GO_EXIT,
            Agent.THIEF,
        ),
        CommunicatorAction.WAIT_THIEF: (
            Message.WAIT,
            Agent.THIEF,
        ),
        CommunicatorAction.GUARD_WARNING_THIEF: (
            Message.GUARD_WARNING,
            Agent.THIEF,
        ),
        CommunicatorAction.GO_PAINTING_HACKER: (
            Message.GO_PAINTING,
            Agent.HACKER,
        ),
        CommunicatorAction.GO_EXIT_HACKER: (
            Message.GO_EXIT,
            Agent.HACKER,
        ),
        CommunicatorAction.WAIT_HACKER: (
            Message.WAIT,
            Agent.HACKER,
        ),
        CommunicatorAction.GUARD_WARNING_HACKER: (
            Message.GUARD_WARNING,
            Agent.HACKER,
        ),
        CommunicatorAction.GO_ALARM_HACKER: (
            Message.GO_ALARM,
            Agent.HACKER,
        ),
    }
)


# The metric name of each message an agent can send, by its action: the
# sender, then the action's name in lower case (the communicator's names end
# with the receiver). The episode metrics count each one (HeistEnv._metrics).
MESSAGE_KEYS = MappingProxyType(
    {
        Agent.THIEF: MappingProxyType(
            {action: f"thief_{action.name.lower()}" for action in THIEF_MESSAGES}
        ),
        Agent.HACKER: MappingProxyType(
            {action: f"hacker_{action.name.lower()}" for action in HACKER_MESSAGES}
        ),
        Agent.COMMUNICATOR: MappingProxyType(
            {action: f"comm_{action.name.lower()}" for action in COMMUNICATOR_MESSAGES}
        ),
    }
)

# Every message metric name, in a fixed order: the thief's 3 reports, the
# hacker's 3, then the communicator's 9 instructions.
MESSAGE_COUNT_KEYS = tuple(
    key for agent in Agent for key in MESSAGE_KEYS[agent].values()
)


def message_key(agent: Agent, action: int) -> Optional[str]:
    """
    Return the metric name of the message an agent's action sends, or None if
    the action sends none.

    Parameters:
        agent: The agent that acts.
        action: That agent's action ID this step.

    Returns:
        A name from MESSAGE_COUNT_KEYS, or None.
    """
    return MESSAGE_KEYS[agent].get(action)


@dataclass(frozen=True)
class LineResult:
    """
    What the radio delivers in one step (card "Line resolution"): the message
    type each receiver gets on each line, and who sent or lost a message.

    Each receiver gets NONE when nothing arrived on that line, and DROPPED after
    a collision on it. The positions that go with a message are filled in
    separately (card "Message types and coordinate fill"), so only the message
    types are here.

    Requirement 6.5 says a message sent at step t arrives at step t+1, so the
    step function keeps this result until then.

    Attributes:
        thief_rx: What arrives on the thief's line for the thief.
        hacker_rx: What arrives on the hacker's line for the hacker.
        communicator_rx: What arrives for the communicator, one per line:
            (thief line, hacker line).
        sent: Whether each agent transmitted this step, in Agent order.
        dropped: Whether each agent's message was lost in a collision, in Agent
            order.
    """

    thief_rx: Message
    hacker_rx: Message
    communicator_rx: tuple[Message, Message]
    sent: tuple[bool, bool, bool]
    dropped: tuple[bool, bool, bool]


def _ground_message(
    action: int,
    messages: MappingProxyType,
) -> Optional[Message]:
    """
    Return the message a ground agent's action sends, or None if it sends none.

    Parameters:
        action: The agent's action ID this step.
        messages: That agent's report map (THIEF_MESSAGES or HACKER_MESSAGES).

    Returns:
        The Message, or None if the action is not a report.
    """
    return messages.get(action)


def _resolve_line(
    ground_tx: Optional[Message],
    communicator_tx: Optional[Message],
    full_duplex: bool,
) -> tuple[Message, Message, bool]:
    """
    Resolve one line's transmissions (requirements 6.4 and 6.9).

    Parameters:
        ground_tx: The message the ground agent sent this step, or None.
        communicator_tx: The message the communicator sent on this line
            this step, or None.
        full_duplex: The full-duplex ablation switch (6.9).

    Returns:
        (what the ground agent receives, what the communicator receives on this
        line, whether the line collided).
    """
    collided = ground_tx is not None and communicator_tx is not None and not full_duplex
    if collided:
        return Message.DROPPED, Message.DROPPED, True

    # Compare with None: Message.NONE is 0, so `or` would treat it as missing.
    ground_rx = communicator_tx if communicator_tx is not None else Message.NONE
    communicator_rx = ground_tx if ground_tx is not None else Message.NONE
    return ground_rx, communicator_rx, False


def resolve_lines(
    thief_action: int,
    hacker_action: int,
    communicator_action: int,
    full_duplex: bool,
) -> LineResult:
    """
    Resolve this step's transmissions on both lines (step 2 of the step order;
    requirements 6.1 to 6.6 and 6.9).

    Rules:
        - Each ground agent has its own line to the communicator.
        - Both ground agents can transmit in the same step; both are delivered.
        - The communicator transmits to one agent per step (its action picks the
          line, see COMMUNICATOR_MESSAGES); SILENT sends nothing.
        - If a ground agent and the communicator transmit on the same line in
          the same step, both messages on that line are dropped, and both sides
          see DROPPED. With full_duplex on, nothing is ever dropped.
        - Ground agents never hear each other or the other agent's line.

    The action masks already stop a holding hacker or an exited agent from
    transmitting, so this function does not check for them.

    Parameters:
        thief_action: The thief's action ID this step.
        hacker_action: The hacker's action ID this step.
        communicator_action: The communicator's action ID this step.
        full_duplex: The full-duplex ablation switch (6.9).

    Returns:
        A LineResult with what each receiver gets and the sent and dropped flags.
    """
    # Each is a Message, or None if that agent didn't report.
    thief_tx = _ground_message(thief_action, THIEF_MESSAGES)
    hacker_tx = _ground_message(hacker_action, HACKER_MESSAGES)

    # The communicator's message and whose line it goes on. SILENT isn't in the
    # map, so it gives (None, None).
    communicator_tx, communication_line = COMMUNICATOR_MESSAGES.get(
        communicator_action, (None, None)
    )

    thief_rx, communicator_rx_thief, thief_collision = _resolve_line(
        thief_tx,
        communicator_tx if communication_line == Agent.THIEF else None,
        full_duplex,
    )
    hacker_rx, communicator_rx_hacker, hacker_collision = _resolve_line(
        hacker_tx,
        communicator_tx if communication_line == Agent.HACKER else None,
        full_duplex,
    )

    # The communicator transmits on one line only, so at most one collision can
    # involve it: if either line collided, its message was the one lost there.
    return LineResult(
        thief_rx=thief_rx,
        hacker_rx=hacker_rx,
        communicator_rx=(communicator_rx_thief, communicator_rx_hacker),
        sent=(
            thief_tx is not None,
            hacker_tx is not None,
            communicator_tx is not None,
        ),
        dropped=(
            thief_collision,
            hacker_collision,
            thief_collision or hacker_collision,
        ),
    )


# Coordinate fill (card "Message types and coordinate fill"): the environment
# fills in the position each message carries (see the Communication protocol
# table in CLAUDE.md). Every position here is (row, col) in map coordinates;
# message_slot in heist_env.observations shifts it into the frame.
#
# Call these in stage 2, with the positions at the start of the step, for each
# message that was sent. A message that is dropped carries nothing, so only
# delivered messages need a position.


def nearest(
    grid: np.ndarray,
    start: tuple[int, int],
    candidates: Iterable[tuple[int, int]],
) -> Optional[tuple[int, int]]:
    """
    Return the candidate nearest to start, by BFS steps (bfs_distances), or
    None if there is none.

    Ties go to the lowest row, then the lowest column, so the same state always
    gives the same answer. A candidate that start cannot reach is skipped.

    Parameters:
        grid: The episode's map grid, as Tile values.
        start: (row, col) to measure from.
        candidates: The (row, col) cells to choose from.

    Returns:
        The nearest candidate, or None if there are none or none is reachable.
    """
    # Walking steps from start to every cell, the same BFS the map checks use,
    # so walls count. Unreachable cells read -1.
    distances = bfs_distances(grid, start)

    # Drop any candidate start can't walk to.
    reachable = [cell for cell in candidates if distances[cell] != -1]
    if not reachable:
        return None

    # Fewest steps wins; ties go to the lowest row, then the lowest column.
    return min(reachable, key=lambda cell: (distances[cell], cell[0], cell[1]))


def is_visible(
    grid: np.ndarray,
    position: tuple[int, int],
    target: tuple[int, int],
    window_size: int,
) -> bool:
    """
    Return whether a ground agent at position can see target: target is inside
    its window_size x window_size window and passes the line-of-sight check, the
    same rule ground_window uses.

    Parameters:
        grid: The episode's map grid, as Tile values.
        position: (row, col) of the ground agent.
        target: (row, col) of the cell to check.
        window_size: The window's side, ground_observation_window (5).

    Returns:
        True if target is in the window and in sight.
    """
    # Outside the window: too far to see, whatever is in between.
    half = window_size // 2
    row_diff = abs(target[0] - position[0])
    col_diff = abs(target[1] - position[1])
    if row_diff > half or col_diff > half:
        return False

    # Inside the window, a wall in between still hides it.
    return has_line_of_sight(grid, position, target)


def report_position(
    message: Message,
    grid: np.ndarray,
    sender_position: Optional[tuple[int, int]],
    alarm_positions: Sequence[tuple[int, int]],
    guard_position: Optional[tuple[int, int]],
    window_size: int,
) -> Optional[tuple[int, int]]:
    """
    Return the position a ground agent's report carries to the communicator.

    Rules (the Communication protocol table in CLAUDE.md):
        - REPORT_ALARM: the visible alarm nearest to the sender, by BFS steps.
          None if no alarm is visible.
        - REPORT_GUARD: the guard's position if the sender can see it,
          otherwise None.
        - REPORT_DONE: None.

    Parameters:
        message: REPORT_ALARM, REPORT_GUARD or REPORT_DONE.
        grid: The episode's map grid, as Tile values.
        sender_position: (row, col) of the ground agent that sent it. None
            (exited) carries no position; the masks stop it sending anyway.
        alarm_positions: Every alarm's position, alarms.positions (the
            painting's alarm included; never search the grid for ALARM tiles).
        guard_position: (row, col) of the guard.
        window_size: The window's side, ground_observation_window (5).

    Returns:
        (row, col) the message carries, or None.
    """
    # An agent that has exited has nothing to report from.
    if sender_position is None:
        return None

    # The nearest alarm the sender can see right now. Alarm positions come from
    # the alarm list, so the painting's alarm can be reported too.
    if message == Message.REPORT_ALARM:
        visible_alarms = [
            alarm
            for alarm in alarm_positions
            if is_visible(grid, sender_position, alarm, window_size)
        ]
        return nearest(grid, sender_position, visible_alarms)

    # The guard's position, only if the sender can see it.
    if message == Message.REPORT_GUARD:
        if guard_position is not None and is_visible(
            grid, sender_position, guard_position, window_size
        ):
            return guard_position
        return None

    # REPORT_DONE carries no position.
    return None


def instruction_position(
    message: Message,
    grid: np.ndarray,
    receiver_position: Optional[tuple[int, int]],
    painting_position: tuple[int, int],
    entrance_exit_cell: tuple[int, int],
    known_alarms: Iterable[tuple[int, int]],
    guard_last_reported: Optional[tuple[int, int]],
) -> Optional[tuple[int, int]]:
    """
    Return the position the communicator's message carries to a ground agent.

    The communicator fills these from what it knows, not the true state:
    GO_ALARM picks from the alarms it has been told about, and GUARD_WARNING
    sends the guard's last reported position.

    Rules (the Communication protocol table in CLAUDE.md):
        - GO_PAINTING: the painting's position.
        - GO_EXIT: the exit's position.
        - GO_ALARM: the known alarm nearest to the receiver (the hacker), by
          BFS steps. None if no alarm is known.
        - GUARD_WARNING: the guard's last reported position, or None if the
          guard has never been reported.
        - WAIT: None.

    Parameters:
        message: GO_PAINTING, GO_EXIT, GO_ALARM, GUARD_WARNING or WAIT.
        grid: The episode's map grid, as Tile values.
        receiver_position: (row, col) of the ground agent it is sent to, or
            None once it has exited. Only GO_ALARM uses it.
        painting_position: (row, col) of the painting.
        entrance_exit_cell: (row, col) of the entrance/exit.
        known_alarms: CommunicatorMap.known_alarms.
        guard_last_reported: CommunicatorMap.guard_last_reported.

    Returns:
        (row, col) the message carries, or None.
    """
    # The painting and the exit never move, so these are fixed.
    if message == Message.GO_PAINTING:
        return painting_position
    if message == Message.GO_EXIT:
        return entrance_exit_cell

    # The known alarm nearest to the hacker. Only alarms the communicator has
    # been told about count, not every alarm on the map.
    if message == Message.GO_ALARM:
        if receiver_position is None:
            return None
        return nearest(grid, receiver_position, known_alarms)

    # Where the guard was last reported, which may be out of date. None if the
    # guard has never been reported.
    if message == Message.GUARD_WARNING:
        return guard_last_reported

    # WAIT carries no position.
    return None
