import numpy as np
import pytest
from limits import GEN_KWARGS, LIMITS
from sample_map import ENTRANCE, HALL_ALARM, MAP, PAINTING

from heist_env.alarms import Alarms
from heist_env.comm_map import CHANNELS, CommunicatorMap
from heist_env.frame import frame_offset, pad_to_frame, to_frame
from heist_env.grid_map import parse_map
from heist_env.map_generator import generate_map
from heist_env.observations import (
    GROUND_CHANNELS,
    GROUND_SCALARS,
    MESSAGE_SLOT_SIZE,
    PAYLOAD,
    QUEUE_SLOT,
    STATE_CHANNELS,
    STATE_MESSAGE_SLOTS,
    STATE_SCALARS,
    communicator_observation,
    ground_observation,
    ground_window,
    message_slot,
    scale_position,
    true_state,
    true_state_size,
)
from heist_env.radio import Message
from heist_env.tiles import Tile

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


# The communicator's observation

# Nothing arrived on a line this step.
SILENCE = (Message.NONE, None)


@pytest.fixture
def comm_map():
    """
    Fixture for the communicator's starting map of the sample 10x10 map, centred
    in the frame at offset (1, 3).
    """
    return CommunicatorMap.from_grid_map(
        parse_map("\n".join(MAP), **LIMITS), max_map_size=FRAME
    )


def observe(
    comm_map,
    thief=(4, 4),
    hacker=(5, 5),
    thief_line=SILENCE,
    hacker_line=SILENCE,
    tau=0.5,
):
    """
    Return communicator_observation with defaults for anything a test doesn't
    set: both agents on the grid, nothing on either line, tau 0.5.
    """
    return communicator_observation(
        comm_map, thief, hacker, thief_line, hacker_line, tau, FRAME
    )


def test_communicator_observation_shapes_and_dtypes(comm_map):
    """
    Test that the observation is a tuple of the (7, 12, 16) grid, the (1,)
    scalars and the (2, 13) slots, all float32.
    """
    grid, scalars, slots = observe(comm_map)

    assert grid.shape == (len(CHANNELS), 12, 16)
    assert scalars.shape == (1,)
    assert slots.shape == (2, MESSAGE_SLOT_SIZE)
    assert {grid.dtype, scalars.dtype, slots.dtype} == {np.dtype(np.float32)}


@pytest.mark.parametrize("seed", range(5))
def test_size_is_the_same_on_every_map(seed):
    """
    Test that random maps of different sizes all give the same observation
    shapes, so the network's input size never changes.
    """
    grid_map = generate_map(seed, **GEN_KWARGS)
    comm_map = CommunicatorMap.from_grid_map(grid_map, max_map_size=FRAME)

    grid, scalars, slots = observe(comm_map, thief=None, hacker=None)

    assert (grid.shape, scalars.shape, slots.shape) == (
        (len(CHANNELS), 12, 16),
        (1,),
        (2, MESSAGE_SLOT_SIZE),
    )


def test_grid_is_the_communicators_map(comm_map):
    """
    Test that the grid is exactly comm_map.to_channels for the same positions,
    including a reported alarm and guard.
    """
    comm_map.write_alarm(HALL_ALARM)
    comm_map.write_guard((6, 6))

    grid, _, _ = observe(comm_map, thief=(4, 4), hacker=None)

    assert np.array_equal(grid, comm_map.to_channels((4, 4), None))


@pytest.mark.parametrize("tau", [0.0, 0.25, 1.0])
def test_scalars_hold_only_tau(comm_map, tau):
    """
    Test that the scalar vector is just tau.
    """
    _, scalars, _ = observe(comm_map, tau=tau)

    assert scalars.tolist() == [tau]


def test_slots_are_thief_line_then_hacker_line(comm_map):
    """
    Test that slot 0 is the thief's line and slot 1 is the hacker's, each the
    message_slot for what arrived on that line.
    """
    thief_line = (Message.REPORT_ALARM, HALL_ALARM)
    hacker_line = (Message.REPORT_DONE, None)

    _, _, slots = observe(comm_map, thief_line=thief_line, hacker_line=hacker_line)

    assert np.array_equal(slots[0], message_slot(*thief_line, SMALL, FRAME))
    assert np.array_equal(slots[1], message_slot(*hacker_line, SMALL, FRAME))


def test_nothing_arrived_reads_none_on_both_lines(comm_map):
    """
    Test that with nothing on either line both slots read NONE with an all-zero
    payload.
    """
    _, _, slots = observe(comm_map)

    for slot in slots:
        assert np.flatnonzero(slot).tolist() == [Message.NONE]


def test_a_drop_shows_on_its_line_only(comm_map):
    """
    Test that DROPPED on the hacker's line shows in slot 1 and leaves the
    thief's slot alone.
    """
    _, _, slots = observe(
        comm_map,
        thief_line=(Message.REPORT_GUARD, None),
        hacker_line=(Message.DROPPED, None),
    )

    assert np.flatnonzero(slots[0]).tolist() == [Message.REPORT_GUARD]
    assert np.flatnonzero(slots[1]).tolist() == [Message.DROPPED]


@pytest.mark.parametrize("position", [ENTRANCE, PAINTING, (6, 6)])
def test_a_reported_guard_lines_up_with_the_grid(comm_map, position):
    """
    Test that when a REPORT_GUARD is delivered and written to the map, its
    payload points at the cell the grid marks as the guard's last position.
    """
    comm_map.write_guard(position)

    grid, _, slots = observe(comm_map, thief_line=(Message.REPORT_GUARD, position))
    guard = grid[CHANNELS.index("guard_last_reported")]
    (row,), (col,) = np.nonzero(guard)

    assert slots[0][len(Message) :] == pytest.approx([col / 15, row / 11, 1.0])


# The ground agent's window

# The sample map with one wall at (5, 4), for line-of-sight tests.
WALLED_MAP = MAP[:5] + ["#...#....#"] + MAP[6:]
WALL_CELL = (5, 4)

# Each window channel's index, by name.
CH = {name: index for index, name in enumerate(GROUND_CHANNELS)}

# Every channel set for the tile under each window cell, ignoring alarms and
# agents.
TILE_CHANNELS = [CH["wall"], CH["floor"], CH["exit"], CH["painting"]]


def load(rows):
    """
    Return (grid_map, alarms) for a map given as a list of rows, with the
    10x10 alarm radius r = 1.
    """
    grid_map = parse_map("\n".join(rows), **LIMITS)
    return grid_map, Alarms(grid_map, radius=1)


@pytest.fixture
def sample():
    """
    Fixture for the sample 10x10 map and its alarms, all ARMED. Alarm 0 is the
    painting's, alarm 1 the hall alarm at (3, 3).
    """
    return load(MAP)


def window(sample, position, other=None, guard=None, size=5):
    """
    Return ground_window on the sample map, with no other agent or guard
    unless a test sets them.
    """
    grid_map, alarms = sample
    return ground_window(grid_map.grid, alarms, position, other, guard, size)


def at(position, cell, size=5):
    """
    Return the window index [i, j] of a map cell, for an agent at position.
    """
    half = size // 2
    return cell[0] - position[0] + half, cell[1] - position[1] + half


def test_ground_channel_and_scalar_order():
    """
    Test that the window channels and the scalars are in the order CLAUDE.md
    fixes.
    """
    assert GROUND_CHANNELS == (
        "wall",
        "floor",
        "exit",
        "painting",
        "alarm_zone",
        "alarm_disabled",
        "other_ground_agent",
        "guard",
    )
    assert GROUND_SCALARS == ("x", "y", "carrying", "holding", "tau")


@pytest.mark.parametrize("size", [3, 5, 7])
def test_window_shape_follows_the_config(sample, size):
    """
    Test that the window is (8, size, size) float32, so ground_observation_window
    sets its side.
    """
    result = window(sample, (5, 5), size=size)

    assert result.shape == (len(GROUND_CHANNELS), size, size)
    assert result.dtype == np.float32


def test_open_floor_is_seen_floor_everywhere(sample):
    """
    Test that in the middle of the open sample map every cell is seen floor,
    with no wall, exit or painting. (Every 5x5 window here overlaps an alarm
    zone, so the zone channels are tested on their own below.)
    """
    result = window(sample, (5, 5))

    assert result[CH["floor"]].all()
    assert not result[[CH["wall"], CH["exit"], CH["painting"]]].any()


@pytest.mark.parametrize("step", [(-2, -2), (-1, 2), (0, 1), (2, 0), (1, -1)])
def test_cells_land_at_their_offset_from_the_centre(sample, step):
    """
    Test that a cell (d_row, d_col) away from the agent lands at window
    [d_row + 2, d_col + 2], using the guard as a marker, so the agent is
    always at the centre and rows and columns are not swapped.
    """
    position = (5, 5)
    guard = (position[0] + step[0], position[1] + step[1])

    result = window(sample, position, guard=guard)

    assert np.flatnonzero(result[CH["guard"]]).tolist() == [
        np.ravel_multi_index(at(position, guard), (5, 5))
    ]


def test_the_agents_own_cell_is_the_centre(sample):
    """
    Test that standing on the same cell as the other ground agent marks the
    centre, since both may share a cell.
    """
    result = window(sample, (4, 6), other=(4, 6))

    assert np.flatnonzero(result[CH["other_ground_agent"]]).tolist() == [12]


def test_window_at_the_entrance(sample):
    """
    Test the window at the entrance (1, 0), on the left border: the seen border
    walls and the seen cell off the map read as wall, and every cell behind
    them is unseen (all zero). Worked out by hand from the line-of-sight rules.
    """
    result = window(sample, ENTRANCE)

    assert result[CH["wall"]].astype(int).tolist() == [
        [0, 0, 0, 0, 0],  # row -1, off the map behind the top wall: unseen
        # row 0, the top wall; (0, -1) is cut at a corner, and the line to (0, 2)
        # ties between the wall (0, 1) and the floor (1, 1), so the wall hides it
        [0, 0, 1, 1, 0],
        [0, 1, 0, 0, 0],  # row 1: (1, -1) off the map but next to the agent
        [0, 0, 1, 0, 0],  # row 2: (2, 0) is wall, (2, -1) cut at a corner
        [0, 0, 0, 0, 0],  # row 3: (3, 0) is behind (2, 0)
    ]
    assert result[CH["exit"]][2, 2] == 1
    assert result[CH["floor"]][2, 2] == 1


def test_a_seen_cell_off_the_map_is_only_wall(sample):
    """
    Test that a seen cell off the map reads as wall and nothing else.
    """
    result = window(sample, ENTRANCE)

    assert result[:, 2, 1].tolist() == [1, 0, 0, 0, 0, 0, 0, 0]


def test_a_wall_hides_the_cell_behind_it():
    """
    Test that the wall at (5, 4) is seen as wall, and the cell behind it reads
    all zero (unseen), not floor.
    """
    grid_map, alarms = load(WALLED_MAP)
    position = (5, 3)

    result = ground_window(grid_map.grid, alarms, position, None, None, 5)

    assert result[:, 2, 3].tolist() == [1, 0, 0, 0, 0, 0, 0, 0]
    assert not result[:, 2, 4].any()


@pytest.mark.parametrize("marker", ["other", "guard"])
def test_an_agent_or_guard_behind_a_wall_is_not_seen(marker):
    """
    Test that the other ground agent or the guard standing behind a wall does
    not show in the window, so the window never leaks a hidden position.
    """
    grid_map, alarms = load(WALLED_MAP)
    hidden = (5, 5)
    other, guard = (hidden, None) if marker == "other" else (None, hidden)

    result = ground_window(grid_map.grid, alarms, (5, 3), other, guard, 5)

    assert not result[CH["other_ground_agent"]].any()
    assert not result[CH["guard"]].any()


@pytest.mark.parametrize(
    "position, cell, channels",
    [
        ((7, 7), PAINTING, ["floor", "painting"]),
        ((1, 2), ENTRANCE, ["floor", "exit"]),
        ((4, 5), HALL_ALARM, ["floor"]),
        ((4, 5), (2, 5), ["floor"]),
        ((1, 2), (0, 2), ["wall"]),
    ],
    ids=["painting", "exit", "hall alarm", "floor", "wall"],
)
def test_each_tile_sets_its_channels(sample, position, cell, channels):
    """
    Test the tile channels of one seen cell. floor means any walkable cell, so
    the painting, the exit and a hall alarm's cell are also floor.
    """
    result = window(sample, position)

    seen = result[TILE_CHANNELS][(slice(None), *at(position, cell))]
    expected = [float(name in channels) for name in GROUND_CHANNELS[:4]]
    assert seen.tolist() == expected


def zone_in_window(alarms, index, position, size=5):
    """
    Return a 0/1 grid of the window cells that are in alarm index's zone.
    """
    expected = np.zeros((size, size))
    for cell in alarms.zones[index]:
        i, j = at(position, cell, size)
        if 0 <= i < size and 0 <= j < size:
            expected[i, j] = 1
    return expected


@pytest.mark.parametrize(
    "position, index", [((3, 3), 1), ((7, 7), 0)], ids=["hall", "painting"]
)
def test_an_armed_zone_shows_and_is_not_disabled(sample, position, index):
    """
    Test that every cell of an armed alarm's zone is marked, the painting's
    alarm included, and alarm_disabled stays clear.
    """
    _, alarms = sample

    result = window(sample, position)

    assert np.array_equal(
        result[CH["alarm_zone"]], zone_in_window(alarms, index, position)
    )
    assert not result[CH["alarm_disabled"]].any()


def test_a_held_alarm_reads_disabled_across_its_zone(sample):
    """
    Test that while the hacker holds the hall alarm, alarm_disabled is set on
    exactly the cells of its zone.
    """
    _, alarms = sample
    alarms.hack(1)

    result = window(sample, (3, 3))

    assert np.array_equal(result[CH["alarm_disabled"]], result[CH["alarm_zone"]])
    assert result[CH["alarm_disabled"]].sum() == 9


def test_only_the_held_alarm_reads_disabled(sample):
    """
    Test that holding the painting's alarm does not mark the hall alarm's zone
    as disabled.
    """
    _, alarms = sample
    alarms.hack(0)

    result = window(sample, (3, 3))

    assert result[CH["alarm_zone"]].any()
    assert not result[CH["alarm_disabled"]].any()


def test_an_alert_alarm_is_not_disabled(sample):
    """
    Test that an alarm in ALERT (just tripped) shows its zone but not
    alarm_disabled: only DISABLED sets it.
    """
    _, alarms = sample
    alarms.trip(1)

    result = window(sample, (3, 3))

    assert result[CH["alarm_zone"]].any()
    assert not result[CH["alarm_disabled"]].any()


def test_no_other_agent_or_guard_draws_nothing(sample):
    """
    Test that an exited other agent and no guard (None) leave both channels
    clear.
    """
    result = window(sample, (5, 5), other=None, guard=None)

    assert not result[CH["other_ground_agent"]].any()
    assert not result[CH["guard"]].any()


def test_an_agent_or_guard_outside_the_window_is_not_drawn(sample):
    """
    Test that the other agent and the guard more than two cells away do not
    show.
    """
    result = window(sample, (2, 2), other=(2, 5), guard=(8, 8))

    assert not result[CH["other_ground_agent"]].any()
    assert not result[CH["guard"]].any()


def test_an_exited_agent_sees_nothing(sample):
    """
    Test that once the agent has exited (position None) the window is all
    zero, even with the other agent and the guard on the grid.
    """
    result = window(sample, None, other=(5, 5), guard=(6, 6))

    assert result.shape == (len(GROUND_CHANNELS), 5, 5)
    assert not result.any()


@pytest.mark.parametrize("seed", range(5))
def test_window_holds_on_random_maps(seed):
    """
    Test on random maps of every size that, from every cell an agent can stand
    on, the centre reads floor and no cell is both wall and floor.
    """
    grid_map = generate_map(seed, **GEN_KWARGS)
    alarms = Alarms(grid_map, radius=1 if max(grid_map.grid.shape) <= 12 else 2)

    for position in zip(*np.nonzero(grid_map.grid != 1)):
        position = tuple(map(int, position))
        result = ground_window(grid_map.grid, alarms, position, None, None, 5)

        assert result[CH["floor"], 2, 2] == 1
        assert not (result[CH["wall"]] * result[CH["floor"]]).any()


# The ground agent's observation


def observe_ground(
    sample,
    position=(2, 2),
    carrying=False,
    holding=False,
    line=SILENCE,
    tau=0.5,
):
    """
    Return ground_observation on the sample map (offset (1, 3)) with defaults
    for anything a test doesn't set.
    """
    grid_map, alarms = sample
    return ground_observation(
        grid_map.grid,
        alarms,
        position,
        (4, 4),
        (3, 1),
        carrying,
        holding,
        line,
        tau,
        SMALL,
        FRAME,
        5,
    )


def test_ground_observation_shapes_and_dtypes(sample):
    """
    Test that the observation is a tuple of the (8, 5, 5) window, the (5,)
    scalars and the (13,) slot, all float32.
    """
    result = observe_ground(sample)

    assert [part.shape for part in result] == [
        (len(GROUND_CHANNELS), 5, 5),
        (len(GROUND_SCALARS),),
        (MESSAGE_SLOT_SIZE,),
    ]
    assert {part.dtype for part in result} == {np.dtype(np.float32)}


def test_ground_observation_window_is_ground_window(sample):
    """
    Test that the window part is ground_window with the same positions.
    """
    grid_map, alarms = sample

    result, _, _ = observe_ground(sample)

    expected = ground_window(grid_map.grid, alarms, (2, 2), (4, 4), (3, 1), 5)
    assert np.array_equal(result, expected)


@pytest.mark.parametrize(
    "carrying, holding", [(False, False), (True, False), (False, True)]
)
def test_scalars_are_position_flags_then_tau(sample, carrying, holding):
    """
    Test the scalars: own (x, y) shifted into the frame and scaled, then
    carrying, holding and tau. (2, 2) on the 10x10 map is frame cell (3, 5).
    """
    _, scalars, _ = observe_ground(sample, carrying=carrying, holding=holding, tau=0.25)

    assert scalars.tolist() == pytest.approx(
        [5 / 15, 3 / 11, float(carrying), float(holding), 0.25]
    )


def test_own_position_and_a_payload_on_the_same_cell_agree(sample):
    """
    Test that own (x, y) and a message payload for the same cell are equal, so
    an agent standing on the exit sees the same numbers as GO_EXIT carries.
    """
    _, scalars, slot = observe_ground(
        sample, position=ENTRANCE, line=(Message.GO_EXIT, ENTRANCE)
    )

    assert scalars[:2].tolist() == pytest.approx(slot[len(Message) : -1].tolist())


@pytest.mark.parametrize(
    "line", [SILENCE, (Message.DROPPED, None), (Message.GUARD_WARNING, (6, 6))]
)
def test_slot_is_this_agents_line(sample, line):
    """
    Test that the slot is message_slot for what arrived on this agent's line.
    """
    _, _, slot = observe_ground(sample, line=line)

    assert np.array_equal(slot, message_slot(*line, SMALL, FRAME))


def test_an_exited_agent_has_no_position_or_window(sample):
    """
    Test that once the agent has exited the window and its x and y are zero,
    while the flags, tau and the slot are still filled in.
    """
    window_part, scalars, slot = observe_ground(
        sample, position=None, carrying=True, line=(Message.WAIT, None)
    )

    assert not window_part.any()
    assert scalars.tolist() == pytest.approx([0.0, 0.0, 1.0, 0.0, 0.5])
    assert np.flatnonzero(slot).tolist() == [Message.WAIT]


# The true state

# The default config's N_max, so the queue has 3 slots.
N_MAX = 2

# Where the grids, the queue and the message slots end in the vector. The
# scalars follow the slots.
GRIDS_END = len(STATE_CHANNELS) * FRAME[0] * FRAME[1]
QUEUE_END = GRIDS_END + (N_MAX + 1) * len(QUEUE_SLOT)
SLOTS_END = QUEUE_END + STATE_MESSAGE_SLOTS * MESSAGE_SLOT_SIZE


def state(
    sample,
    guard=(5, 5),
    queue=(),
    thief=(2, 2),
    hacker=(6, 2),
    carrying=False,
    tau=0.5,
    n_max=N_MAX,
    **extra,
):
    """
    Return true_state on the sample map with defaults for anything a test
    doesn't set. extra passes known_alarms, guard_last_reported, guard_pace
    and lines through; left out, each keeps true_state's own default.
    """
    grid_map, alarms = sample
    return true_state(
        grid_map.grid,
        alarms,
        guard,
        queue,
        thief,
        hacker,
        carrying,
        tau,
        FRAME,
        n_max,
        **extra,
    )


def grids_of(vector):
    """
    Return the true state's grids as (channels, frame height, frame width).
    """
    return vector[:GRIDS_END].reshape(len(STATE_CHANNELS), FRAME[1], FRAME[0])


def cells(grid):
    """
    Return the set of (row, col) cells a 0/1 grid marks.
    """
    return {(int(row), int(col)) for row, col in zip(*np.nonzero(grid))}


def framed(positions):
    """
    Return the frame cells of map positions on the sample map (offset (1, 3)).
    """
    return {to_frame(position, SMALL) for position in positions}


def test_true_state_layout_order():
    """
    Test the order of the grid channels, the queue slot and the scalars, and
    the number of message slots (thief, hacker, and the communicator's two
    lines).
    """
    assert STATE_CHANNELS == (
        "wall",
        "exit",
        "painting",
        "alarm",
        "alarm_zone_armed",
        "alarm_zone_alert",
        "alarm_zone_disabled",
        "guard",
        "thief",
        "hacker",
        "known_alarm",
        "guard_last_reported",
    )
    assert QUEUE_SLOT == ("x", "y", "present")
    assert STATE_MESSAGE_SLOTS == 4
    assert STATE_SCALARS == ("carrying", "holding", "tau", "guard_pace", "hold_used")


@pytest.mark.parametrize(
    "n_max, size", [(2, 2370), (0, 2304 + 3 + 52 + 5), (3, 2304 + 12 + 52 + 5)]
)
def test_true_state_size_follows_the_config(n_max, size):
    """
    Test the vector length: 12 frame grids, one queue slot per possible alarm
    (N_max + 1), 4 message slots of 13, and 5 scalars. 2,370 with the default
    config.
    """
    assert true_state_size(FRAME, n_max) == size


def test_true_state_is_a_flat_float32_vector_of_that_size(sample):
    """
    Test that the true state is one flat float32 vector of true_state_size,
    with every value between 0 and 1.
    """
    vector = state(sample)

    assert vector.shape == (true_state_size(FRAME, N_MAX),)
    assert vector.dtype == np.float32
    assert vector.min() >= 0 and vector.max() <= 1


@pytest.mark.parametrize("seed", range(5))
def test_true_state_size_is_the_same_on_every_map(seed):
    """
    Test that random maps of different sizes all give a vector of the same
    length, so the critic's input size never changes.
    """
    grid_map = generate_map(seed, **GEN_KWARGS)
    alarms = Alarms(grid_map, radius=1 if max(grid_map.grid.shape) <= 12 else 2)

    vector = true_state(
        grid_map.grid,
        alarms,
        grid_map.painting,
        (),
        grid_map.entrance,
        grid_map.entrance,
        False,
        0.0,
        FRAME,
        N_MAX,
    )

    assert vector.shape == (true_state_size(FRAME, N_MAX),)


def test_layout_is_the_padded_frame(sample):
    """
    Test that wall is every wall or padding cell of the padded frame, and exit
    and painting are their one frame cell each.
    """
    grid_map, _ = sample
    frame = pad_to_frame(grid_map.grid, FRAME)

    grids = grids_of(state(sample))

    expected_wall = (frame == Tile.WALL) | (frame == Tile.PADDING)
    assert np.array_equal(grids[STATE_CHANNELS.index("wall")], expected_wall)
    assert cells(grids[STATE_CHANNELS.index("exit")]) == framed([ENTRANCE])
    assert cells(grids[STATE_CHANNELS.index("painting")]) == framed([PAINTING])


def test_layout_and_agents_match_the_communicators_grid(sample):
    """
    Test that the shared channels (wall, exit, painting, thief, hacker) are
    the same cells as in the communicator's grid, so both use the same frame.
    """
    grid_map, _ = sample
    comm_map = CommunicatorMap.from_grid_map(grid_map, max_map_size=FRAME)
    comm = comm_map.to_channels((2, 2), (6, 2))

    grids = grids_of(state(sample, thief=(2, 2), hacker=(6, 2)))

    for name in ("wall", "exit", "painting", "thief", "hacker"):
        assert np.array_equal(
            grids[STATE_CHANNELS.index(name)], comm[CHANNELS.index(name)]
        ), name


def test_every_alarm_is_marked_the_paintings_included(sample):
    """
    Test that the alarm channel marks both alarms, read from alarms.positions,
    so the painting's alarm (on a PAINTING tile, not ALARM) is not missed.
    """
    grids = grids_of(state(sample))

    assert cells(grids[STATE_CHANNELS.index("alarm")]) == framed([PAINTING, HALL_ALARM])


def zone_cells(alarms, index):
    """
    Return the frame cells of alarm index's zone on the sample map.
    """
    return framed(alarms.zones[index])


def test_every_zone_starts_armed(sample):
    """
    Test that at the start every zone is in the armed channel and the alert
    and disabled channels are empty.
    """
    _, alarms = sample

    grids = grids_of(state(sample))

    assert cells(grids[STATE_CHANNELS.index("alarm_zone_armed")]) == (
        zone_cells(alarms, 0) | zone_cells(alarms, 1)
    )
    assert not grids[STATE_CHANNELS.index("alarm_zone_alert")].any()
    assert not grids[STATE_CHANNELS.index("alarm_zone_disabled")].any()


@pytest.mark.parametrize(
    "act, channel",
    [("hack", "alarm_zone_disabled"), ("trip", "alarm_zone_alert")],
)
def test_each_zone_is_in_the_channel_for_its_state(sample, act, channel):
    """
    Test that a held alarm's zone moves to disabled and a tripped one's to
    alert, while the other alarm's zone stays armed.
    """
    _, alarms = sample
    getattr(alarms, act)(1)

    grids = grids_of(state(sample))

    assert cells(grids[STATE_CHANNELS.index(channel)]) == zone_cells(alarms, 1)
    assert cells(grids[STATE_CHANNELS.index("alarm_zone_armed")]) == zone_cells(
        alarms, 0
    )


def test_guard_and_agents_are_marked_in_the_frame(sample):
    """
    Test that the guard, the thief and the hacker each mark exactly their own
    frame cell.
    """
    grids = grids_of(state(sample, guard=(5, 5), thief=(2, 2), hacker=(6, 2)))

    assert cells(grids[STATE_CHANNELS.index("guard")]) == framed([(5, 5)])
    assert cells(grids[STATE_CHANNELS.index("thief")]) == framed([(2, 2)])
    assert cells(grids[STATE_CHANNELS.index("hacker")]) == framed([(6, 2)])


@pytest.mark.parametrize("exited", ["thief", "hacker"])
def test_an_exited_agent_is_not_drawn(sample, exited):
    """
    Test that an agent that has exited (None) leaves its channel empty and
    the other agent is still drawn.
    """
    positions = {"thief": (2, 2), "hacker": (6, 2), exited: None}

    grids = grids_of(state(sample, **positions))

    assert not grids[STATE_CHANNELS.index(exited)].any()
    other = "hacker" if exited == "thief" else "thief"
    assert grids[STATE_CHANNELS.index(other)].sum() == 1


def test_an_empty_queue_is_all_zero(sample):
    """
    Test that with nothing queued every queue slot is zero.
    """
    vector = state(sample, queue=())

    assert not vector[GRIDS_END:QUEUE_END].any()


def test_queue_is_oldest_first_then_zeros(sample):
    """
    Test that each queued alarm fills a slot in order with its scaled frame
    (x, y) and present = 1, and the unused slot stays zero.
    """
    queue = [PAINTING, HALL_ALARM]

    vector = state(sample, queue=queue)

    slots = vector[GRIDS_END:QUEUE_END].reshape(N_MAX + 1, len(QUEUE_SLOT))
    for slot, position in zip(slots, queue):
        assert slot.tolist() == pytest.approx(
            [*scale_position(position, SMALL, FRAME), 1.0]
        )
    assert not slots[2].any()


def test_a_queue_longer_than_its_slots_is_rejected(sample):
    """
    Test that more queued alarms than alarms the map can have raises, since
    the vector has no room for them.
    """
    with pytest.raises(ValueError):
        state(sample, queue=[PAINTING, HALL_ALARM], n_max=0)


def test_n_max_sets_the_number_of_queue_slots(sample):
    """
    Test that the vector grows by one queue slot per extra hall alarm allowed.
    """
    assert state(sample, n_max=0).shape == (true_state_size(FRAME, 0),)
    assert state(sample, n_max=3).shape == (true_state_size(FRAME, 3),)


@pytest.mark.parametrize("carrying", [False, True])
@pytest.mark.parametrize("held", [False, True])
@pytest.mark.parametrize("hold_used", [False, True])
def test_scalars_are_carrying_holding_tau_pace_hold_used(
    sample, carrying, held, hold_used
):
    """
    Test the scalars: carrying, then holding read from the alarms (1 while
    the hacker holds one), then tau, then the guard's pace, then hold_used.
    """
    _, alarms = sample
    if held:
        alarms.hack(1)

    vector = state(
        sample, carrying=carrying, tau=0.25, guard_pace=0.5, hold_used=hold_used
    )

    assert vector[SLOTS_END:].tolist() == [
        float(carrying),
        float(held),
        0.25,
        0.5,
        float(hold_used),
    ]


def test_guard_pace_defaults_to_a_patrolling_guard(sample):
    """
    Test that with no guard_pace given the scalar is 0, the value for a guard
    that patrols (or no guard).
    """
    vector = state(sample)

    assert vector[SLOTS_END:][STATE_SCALARS.index("guard_pace")] == 0


# The true state: what the communicator's map holds


def test_known_alarms_are_marked_at_their_frame_cells(sample):
    """
    Test that the known_alarm grid marks exactly the alarms the communicator
    has been told about, not every alarm on the map.
    """
    grids = grids_of(state(sample, known_alarms={HALL_ALARM}))

    assert cells(grids[STATE_CHANNELS.index("known_alarm")]) == framed([HALL_ALARM])
    assert cells(grids[STATE_CHANNELS.index("alarm")]) == framed([PAINTING, HALL_ALARM])


def test_guard_last_reported_is_marked_apart_from_the_guard(sample):
    """
    Test that the guard_last_reported grid marks the reported cell, while the
    guard grid still marks where the guard really is.
    """
    grids = grids_of(state(sample, guard=(5, 5), guard_last_reported=(7, 3)))

    reported = grids[STATE_CHANNELS.index("guard_last_reported")]
    assert cells(reported) == framed([(7, 3)])
    assert cells(grids[STATE_CHANNELS.index("guard")]) == framed([(5, 5)])


def test_an_empty_communicator_map_leaves_its_grids_zero(sample):
    """
    Test that with no known alarms and no guard report (the defaults, and the
    start of every episode) both grids are all zero.
    """
    grids = grids_of(state(sample))

    assert not grids[STATE_CHANNELS.index("known_alarm")].any()
    assert not grids[STATE_CHANNELS.index("guard_last_reported")].any()


def test_communicator_map_grids_match_the_communicators_observation(sample):
    """
    Test that the critic's two grids are the same as the communicator's own
    known_alarm and guard_last_reported channels for the same map.
    """
    grid_map, _ = sample
    comm_map = CommunicatorMap.from_grid_map(grid_map, FRAME)
    comm_map.write_alarm(PAINTING)
    comm_map.write_guard((7, 3))

    grids = grids_of(
        state(
            sample,
            known_alarms=comm_map.known_alarms,
            guard_last_reported=comm_map.guard_last_reported,
        )
    )

    comm = comm_map.to_channels((2, 2), (6, 2))
    for name in ("known_alarm", "guard_last_reported"):
        assert np.array_equal(
            grids[STATE_CHANNELS.index(name)], comm[CHANNELS.index(name)]
        ), name


# The true state: the message slots


def slots_of(vector):
    """
    Return the true state's message slots as (4, MESSAGE_SLOT_SIZE): thief,
    hacker, then the communicator's thief line and hacker line.
    """
    return vector[QUEUE_END:SLOTS_END].reshape(STATE_MESSAGE_SLOTS, MESSAGE_SLOT_SIZE)


def test_message_slots_default_to_none_on_every_line(sample):
    """
    Test that with no lines given every slot holds NONE with no position.
    """
    for slot in slots_of(state(sample)):
        assert np.array_equal(slot, message_slot(Message.NONE, None, SMALL, FRAME))


def test_message_slots_follow_the_line_order(sample):
    """
    Test that the four slots are the thief's line, the hacker's line, then the
    communicator's thief line and hacker line, each encoded by message_slot
    like the actors' slots, positions included.
    """
    lines = (
        (Message.GO_PAINTING, PAINTING),
        (Message.DROPPED, None),
        (Message.REPORT_ALARM, HALL_ALARM),
        (Message.REPORT_DONE, None),
    )

    slots = slots_of(state(sample, lines=lines))

    for slot, line in zip(slots, lines):
        assert np.array_equal(slot, message_slot(*line, SMALL, FRAME)), line


@pytest.mark.parametrize("count", [0, 3, 5])
def test_the_wrong_number_of_lines_is_rejected(sample, count):
    """
    Test that anything but four lines raises ValueError, so a missing line
    can't shift the scalars.
    """
    with pytest.raises(ValueError):
        state(sample, lines=((Message.NONE, None),) * count)


def test_every_value_stays_between_0_and_1(sample):
    """
    Test that a full true state (queue, communicator's map, messages with
    positions, pace) stays inside the 0 to 1 box the codebase builds for it.
    """
    vector = state(
        sample,
        queue=[PAINTING, HALL_ALARM],
        carrying=True,
        tau=1.0,
        known_alarms={PAINTING, HALL_ALARM},
        guard_last_reported=(8, 8),
        guard_pace=1.0,
        lines=((Message.GO_EXIT, ENTRANCE),) * 2
        + ((Message.REPORT_GUARD, (8, 8)),) * 2,
    )

    assert vector.min() >= 0 and vector.max() <= 1
