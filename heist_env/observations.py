from typing import Optional, Sequence

import numpy as np

from heist_env.alarms import Alarms, AlarmState
from heist_env.comm_map import CommunicatorMap
from heist_env.frame import to_frame
from heist_env.line_of_sight import has_line_of_sight
from heist_env.radio import Message
from heist_env.tiles import Tile, is_walkable

# Imports go one way: alarms, comm_map, frame, line_of_sight, radio, tiles <-
# observations.

# What arrived on one line this step: the Message type, and the (row, col) it
# carries in map coordinates, or None.
LineMessage = tuple[Message, Optional[tuple[int, int]]]

# The payload that follows the one-hot in every message slot. x is the column
# and y is the row, as in CLAUDE.md.
PAYLOAD = ("x", "y", "has_position")

# Length of one message slot: a one-hot over the 10 message IDs, then the
# payload. The ground agents have one slot; the communicator has two.
MESSAGE_SLOT_SIZE = len(Message) + len(PAYLOAD)


def scale_position(
    position: tuple[int, int],
    offset: Sequence[int],
    max_map_size: Sequence[int],
) -> tuple[float, float]:
    """
    Turn a (row, col) map position into (x, y) in the padded frame, each scaled
    to 0..1, so it points at the same cell as the communicator's grid.

    The position is shifted into the frame by the centring offset first, then
    x = col / (frame width - 1) and y = row / (frame height - 1), so the
    frame's top-left cell is (0, 0) and its bottom-right cell is (1, 1). The
    ground agents' own (x, y) uses this too (card "Observations").

    Parameters:
        position: (row, col) of the cell, in map coordinates.
        offset: (row offset, col offset) of the map in the frame, from
            frame_offset (CommunicatorMap.offset holds it too).
        max_map_size: The padded frame as (width, height), from the config.

    Returns:
        (x, y), each from 0 to 1.
    """
    frame_width, frame_height = max_map_size
    row, col = to_frame(position, offset)
    x = col / (frame_width - 1)
    y = row / (frame_height - 1)
    return x, y


def message_slot(
    message: Message,
    position: Optional[tuple[int, int]],
    offset: Sequence[int],
    max_map_size: Sequence[int],
) -> np.ndarray:
    """
    Encode what arrived on one line this step as a message slot (see "What the
    receiver sees" in CLAUDE.md).

    The slot is a one-hot over the 10 message IDs, then the payload (x, y,
    has_position). A message with no position has an all-zero payload. NONE and
    DROPPED never carry a position.

    The message type comes from LineResult, and the position from the
    coordinate fill (card "Message types and coordinate fill").

    Parameters:
        message: The Message that arrived on this line (NONE if nothing did).
        position: (row, col) the message carries, in map coordinates, or None.
        offset: (row offset, col offset) of the map in the frame, from
            frame_offset.
        max_map_size: The padded frame as (width, height), from the config.

    Returns:
        A float32 array of length MESSAGE_SLOT_SIZE.

    Raises:
        ValueError: If NONE or DROPPED comes with a position.
    """
    if message in (Message.NONE, Message.DROPPED) and position is not None:
        raise ValueError("NONE or DROPPED message cannot have a position.")

    slot = np.zeros(MESSAGE_SLOT_SIZE, dtype=np.float32)
    slot[message] = 1.0

    if position is not None:
        slot[-3], slot[-2] = scale_position(position, offset, max_map_size)
        slot[-1] = 1.0
    return slot


def communicator_observation(
    comm_map: CommunicatorMap,
    thief_position: Optional[tuple[int, int]],
    hacker_position: Optional[tuple[int, int]],
    thief_line: LineMessage,
    hacker_line: LineMessage,
    tau: float,
    max_map_size: Sequence[int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Build the communicator's observation (see "Observation layout" in CLAUDE.md).

    It is a tuple of three arrays, in the same order as the ground agents':
        1. The 16x12 grid with 7 channels, from comm_map.to_channels.
        2. The scalar vector: just tau.
        3. The two message slots stacked as one (2, MESSAGE_SLOT_SIZE) array,
           thief line then hacker line, each from message_slot.

    Every position here is in map coordinates. to_channels and message_slot
    shift them into the frame with comm_map.offset, so the slots point at the
    same cells as the grid.

    The step function writes delivered reports into comm_map first (a
    REPORT_ALARM position marks the alarm, a REPORT_GUARD position becomes the
    guard's last reported position), so the grid already shows them.

    Parameters:
        comm_map: The communicator's map for this episode.
        thief_position: (row, col) of the thief, or None once it has exited.
        hacker_position: (row, col) of the hacker, or None once it has exited.
        thief_line: What arrived on the thief's line this step.
        hacker_line: What arrived on the hacker's line this step.
        tau: t / T_max, from 0 to 1.
        max_map_size: The padded frame as (width, height), from the config.

    Returns:
        (grid of shape (7, 12, 16), scalars of shape (1,), slots of shape
        (2, 13)), all float32.
    """
    # The map channels, with every position shifted into the frame.
    grid = comm_map.to_channels(thief_position, hacker_position)

    # The communicator's only scalar is tau.
    scalars = np.array([tau], dtype=np.float32)

    # One slot per line: (message, position). The offset makes each payload
    # point at the same frame cell as the grid.
    thief_slot = message_slot(
        thief_line[0], thief_line[1], comm_map.offset, max_map_size
    )
    hacker_slot = message_slot(
        hacker_line[0], hacker_line[1], comm_map.offset, max_map_size
    )

    # Thief line first, then hacker line, as CLAUDE.md fixes the order.
    slots = np.stack([thief_slot, hacker_slot])
    return grid, scalars, slots


# The ground agent's window channels, in the order CLAUDE.md fixes.
GROUND_CHANNELS = (
    "wall",
    "floor",
    "exit",
    "painting",
    "alarm_zone",
    "alarm_disabled",
    "other_ground_agent",
    "guard",
)

# The ground agent's scalar vector, in order.
GROUND_SCALARS = ("x", "y", "carrying", "holding", "tau")


def ground_window(
    grid: np.ndarray,
    alarms: Alarms,
    position: Optional[tuple[int, int]],
    other_position: Optional[tuple[int, int]],
    guard_position: Optional[tuple[int, int]],
    window_size: int,
) -> np.ndarray:
    """
    Build a ground agent's window: the window_size x window_size square centred
    on the agent, one 0/1 grid per name in GROUND_CHANNELS.

    Window cell [i, j] is map cell (row + i - half, col + j - half), where
    half = window_size // 2, so the agent is always at the centre.

    Rules for each cell (see "Observation layout" in CLAUDE.md):
        - A cell that fails the line-of-sight check from the agent is unseen:
          every channel reads 0.
        - A seen cell outside the map reads as wall.
        - wall: a WALL or PADDING cell, or outside the map.
        - floor: any walkable cell (floor, a hall alarm, the exit or the
          painting), so it means "seen, and you can stand here".
        - exit, painting: that tile.
        - alarm_zone: the cell is in an alarm's zone. alarm_disabled: that
          alarm is DISABLED.
        - other_ground_agent, guard: that one is on the cell.

    Parameters:
        grid: The episode's map grid, as Tile values (unpadded).
        alarms: The episode's Alarms, for the zones and their states.
        position: (row, col) of this agent, or None once it has exited.
        other_position: (row, col) of the other ground agent, or None once it
            has exited.
        guard_position: (row, col) of the guard, or None.
        window_size: The window's side, ground_observation_window in the
            config (5).

    Returns:
        A float32 array of shape (8, window_size, window_size). All zero once
        the agent has exited.
    """
    # Start all zero, so an exited agent and every unseen cell read as zero.
    window = np.zeros(
        (len(GROUND_CHANNELS), window_size, window_size), dtype=np.float32
    )
    if position is None:
        return window

    # Each channel's index, looked up once instead of on every cell.
    wall = GROUND_CHANNELS.index("wall")
    floor = GROUND_CHANNELS.index("floor")
    exit_cell = GROUND_CHANNELS.index("exit")
    painting = GROUND_CHANNELS.index("painting")
    alarm_zone = GROUND_CHANNELS.index("alarm_zone")
    alarm_disabled = GROUND_CHANNELS.index("alarm_disabled")
    other_agent = GROUND_CHANNELS.index("other_ground_agent")
    guard = GROUND_CHANNELS.index("guard")

    height, width = grid.shape
    half = window_size // 2

    # Walk the square around the agent. (d_row, d_col) is the step from the
    # agent, so the map cell is position + step and the window cell is
    # step + half, which puts the agent at the centre.
    for d_row in range(-half, half + 1):
        for d_col in range(-half, half + 1):
            cell = (position[0] + d_row, position[1] + d_col)
            window_row = d_row + half
            window_col = d_col + half

            # A cell hidden by a wall stays all zero (unseen). This runs before
            # the off-grid check because line of sight treats off-grid cells as
            # wall too, so an off-grid cell behind a wall stays unseen.
            if not has_line_of_sight(grid, position, cell):
                continue

            # A seen cell off the map reads as wall. Nothing else can be there,
            # and grid and zone_at must not be read with it.
            if not (0 <= cell[0] < height and 0 <= cell[1] < width):
                window[wall, window_row, window_col] = 1.0
                continue

            # The tile channels. floor means any cell an agent can stand on, so
            # the exit, the painting and a hall alarm also read as floor.
            tile = grid[cell]
            if tile in (Tile.WALL, Tile.PADDING):
                window[wall, window_row, window_col] = 1.0
            if is_walkable(tile):
                window[floor, window_row, window_col] = 1.0
            if tile == Tile.ENTRANCE_EXIT:
                window[exit_cell, window_row, window_col] = 1.0
            if tile == Tile.PAINTING:
                window[painting, window_row, window_col] = 1.0

            # The alarm channels: the cell is in a zone, and whether that
            # alarm is held disabled. Zones never overlap, so there is at
            # most one.
            alarm_index = alarms.zone_at(cell)
            if alarm_index is not None:
                window[alarm_zone, window_row, window_col] = 1.0
                if alarms.states[alarm_index] == AlarmState.DISABLED:
                    window[alarm_disabled, window_row, window_col] = 1.0

            # The other ground agent and the guard. A None position (exited,
            # or no guard) never equals a cell, so it is never drawn.
            if other_position == cell:
                window[other_agent, window_row, window_col] = 1.0
            if guard_position == cell:
                window[guard, window_row, window_col] = 1.0

    return window


def ground_observation(
    grid: np.ndarray,
    alarms: Alarms,
    position: Optional[tuple[int, int]],
    other_position: Optional[tuple[int, int]],
    guard_position: Optional[tuple[int, int]],
    carrying: bool,
    holding: bool,
    line: LineMessage,
    tau: float,
    offset: Sequence[int],
    max_map_size: Sequence[int],
    window_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Build a ground agent's observation (see "Observation layout" in
    CLAUDE.md). The thief and the hacker use the same function.

    It is a tuple of three arrays, like the communicator's:
        1. The window from ground_window, shape (8, 5, 5).
        2. The scalar vector, GROUND_SCALARS: own x and y from scale_position,
           carrying, holding and tau.
        3. The message slot for this agent's line, from message_slot.

    Pass carrying=False for the hacker and holding=False for the thief, so each
    is always 0 for the other agent. Once the agent has exited (position None),
    the window and its x and y are all zero.

    Parameters:
        grid: The episode's map grid, as Tile values (unpadded).
        alarms: The episode's Alarms.
        position: (row, col) of this agent, or None once it has exited.
        other_position: (row, col) of the other ground agent, or None.
        guard_position: (row, col) of the guard, or None.
        carrying: Whether the thief carries the painting (False for the hacker).
        holding: Whether the hacker is holding an alarm (False for the thief).
        line: What arrived on this agent's line this step.
        tau: t / T_max, from 0 to 1.
        offset: (row offset, col offset) of the map in the frame, from
            frame_offset.
        max_map_size: The padded frame as (width, height), from the config.
        window_size: The window's side, ground_observation_window (5).

    Returns:
        (window of shape (8, 5, 5), scalars of shape (5,), slot of shape (13,)),
        all float32.
    """
    # The 5x5 window around the agent, all zero once it has exited.
    window = ground_window(
        grid, alarms, position, other_position, guard_position, window_size
    )

    # Own (x, y) in the frame, the same scale as every message payload. An
    # exited agent has no position, so it reads (0, 0) like its window.
    if position is not None:
        x, y = scale_position(position, offset, max_map_size)
    else:
        x, y = 0.0, 0.0

    # In GROUND_SCALARS order. The caller passes False for the flag that
    # doesn't belong to this agent, so it always reads 0.
    scalars = np.array([x, y, float(carrying), float(holding), tau], dtype=np.float32)

    # What arrived on this agent's line: (message, position).
    slot = message_slot(line[0], line[1], offset, max_map_size)

    # Same order as the communicator's: grid, scalars, message.
    return window, scalars, slot


# Later in this file (card "Observations"):
#   - The true state for the critics, for info["state"].
