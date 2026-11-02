from typing import Optional, Sequence

import numpy as np

from heist_env.comm_map import CommunicatorMap
from heist_env.frame import to_frame
from heist_env.radio import Message

# Imports go one way: comm_map, frame, radio <- observations.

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


# Later in this file (card "Observations"):
#   - The ground agent's observation: the 5x5 window with 8 channels, the
#     scalar vector (x, y, carrying, holding, tau), and one message slot.
