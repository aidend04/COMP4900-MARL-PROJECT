import numpy as np
import pytest
from limits import LIMITS
from sample_map import ENTRANCE, MAP, PAINTING

from heist_env.comm_map import CHANNELS, CommunicatorMap
from heist_env.frame import frame_offset
from heist_env.grid_map import parse_map
from heist_env.observations import (
    MESSAGE_SLOT_SIZE,
    PAYLOAD,
    message_slot,
    scale_position,
)
from heist_env.radio import Message

# The padded frame from configs/env/heist.yaml, as (width, height).
FRAME = (16, 12)

# Where a map's (0, 0) lands in the frame: a 16x12 map fills it, and a 10x10
# map is centred at (1, 3).
FULL = frame_offset((12, 16), FRAME)
SMALL = frame_offset((10, 10), FRAME)

# Messages the environment can fill a position into (see the Communication
# protocol table in CLAUDE.md). NONE, DROPPED, REPORT_DONE and WAIT never carry
# one.
WITH_POSITION = [
    Message.REPORT_ALARM,
    Message.REPORT_GUARD,
    Message.GO_PAINTING,
    Message.GO_EXIT,
    Message.GO_ALARM,
    Message.GUARD_WARNING,
]


# Scaling positions


@pytest.mark.parametrize(
    "position, expected",
    [
        ((0, 0), (0.0, 0.0)),
        ((11, 15), (1.0, 1.0)),
        ((0, 15), (1.0, 0.0)),
        ((11, 0), (0.0, 1.0)),
    ],
    ids=["top-left", "bottom-right", "top-right", "bottom-left"],
)
def test_frame_corners_scale_to_0_and_1(position, expected):
    """
    Test that the frame's corners give 0 and 1 on a map that fills the frame,
    and that x comes from the column and y from the row.
    """
    assert scale_position(position, FULL, FRAME) == pytest.approx(expected)


def test_a_cell_inside_the_frame_scales_by_the_frame_size():
    """
    Test that a cell in the middle scales by (width - 1) and (height - 1).
    """
    assert scale_position((3, 5), FULL, FRAME) == pytest.approx((5 / 15, 3 / 11))


@pytest.mark.parametrize(
    "position, frame_cell",
    [((0, 0), (1, 3)), ((9, 9), (10, 12)), ((3, 5), (4, 8))],
)
def test_a_small_map_is_shifted_into_the_frame_first(position, frame_cell):
    """
    Test that a 10x10 map's positions are shifted by its centring offset (1, 3)
    before scaling, so they scale as the frame cell they land on.
    """
    row, col = frame_cell
    assert SMALL == (1, 3)
    assert scale_position(position, SMALL, FRAME) == pytest.approx((col / 15, row / 11))


# Message slots


def test_slot_size_and_payload_order():
    """
    Test that a slot is the 10 message IDs then (x, y, has_position), 13 long.
    """
    assert PAYLOAD == ("x", "y", "has_position")
    assert MESSAGE_SLOT_SIZE == len(Message) + 3 == 13


@pytest.mark.parametrize("message", list(Message), ids=str)
def test_one_hot_for_every_message(message):
    """
    Test that every message, sent with no position, sets exactly its own
    one-hot entry and leaves the payload all zero.
    """
    slot = message_slot(message, None, FULL, FRAME)

    assert slot.shape == (MESSAGE_SLOT_SIZE,)
    assert slot.dtype == np.float32
    assert np.flatnonzero(slot).tolist() == [message]
    assert not slot[len(Message) :].any()


@pytest.mark.parametrize("message", WITH_POSITION, ids=str)
def test_a_position_fills_the_payload(message):
    """
    Test that a message with a position keeps its one-hot and fills the payload
    with the scaled (x, y) and has_position = 1.
    """
    slot = message_slot(message, (3, 5), FULL, FRAME)

    assert slot[message] == 1
    assert slot[: len(Message)].sum() == 1
    assert slot[len(Message) :] == pytest.approx([5 / 15, 3 / 11, 1.0])


def test_top_left_is_not_the_same_as_no_position():
    """
    Test that the top-left cell, whose (x, y) is (0, 0), still sets
    has_position, so it can be told apart from a message with no position.
    """
    top_left = message_slot(Message.GO_EXIT, (0, 0), FULL, FRAME)
    no_position = message_slot(Message.GO_EXIT, None, FULL, FRAME)

    assert top_left[len(Message) :].tolist() == [0.0, 0.0, 1.0]
    assert not np.array_equal(top_left, no_position)


@pytest.mark.parametrize("message", [Message.NONE, Message.DROPPED], ids=str)
def test_none_and_dropped_with_a_position_are_rejected(message):
    """
    Test that NONE and DROPPED never carry a position: passing one is a bug in
    the caller, so it raises.
    """
    with pytest.raises(ValueError):
        message_slot(message, (3, 5), FULL, FRAME)


def test_a_plain_int_message_id_works():
    """
    Test that a plain int message ID gives the same slot as the Message, since
    the environment passes IDs around as ints in places.
    """
    assert np.array_equal(
        message_slot(int(Message.GO_ALARM), (3, 5), FULL, FRAME),
        message_slot(Message.GO_ALARM, (3, 5), FULL, FRAME),
    )


@pytest.mark.parametrize("position", [ENTRANCE, PAINTING, (4, 4)])
def test_payload_points_at_the_cell_the_communicator_sees(position):
    """
    Test that on a centred 10x10 map, a payload's (x, y) is the same frame cell
    that the communicator's grid marks for that position, so the two agree.
    """
    comm_map = CommunicatorMap.from_grid_map(
        parse_map("\n".join(MAP), **LIMITS), max_map_size=FRAME
    )
    comm_map.write_guard(position)
    guard = comm_map.to_channels(None, None)[CHANNELS.index("guard_last_reported")]
    (row,), (col,) = np.nonzero(guard)

    slot = message_slot(Message.REPORT_GUARD, position, comm_map.offset, FRAME)

    assert slot[len(Message) :] == pytest.approx([col / 15, row / 11, 1.0])
