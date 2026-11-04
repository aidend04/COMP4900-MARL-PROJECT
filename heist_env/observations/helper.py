"""
Shared helpers for every observation: scaling a position into the frame, and
encoding what arrived on one line as a message slot.
"""

from typing import Optional, Sequence

import numpy as np

from heist_env.frame import to_frame
from heist_env.radio import Message

# Imports go one way: frame, radio <- helper <- actor_obs, critic_obs.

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
