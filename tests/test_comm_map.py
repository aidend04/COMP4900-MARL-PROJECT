import numpy as np
import pytest
from limits import LIMITS
from sample_map import ENTRANCE, HALL_ALARM, MAP, PAINTING

from heist_env.comm_map import CHANNELS, CommunicatorMap
from heist_env.frame import to_frame
from heist_env.grid_map import parse_map
from heist_env.radio import Message
from heist_env.tiles import Tile

# Where the 10x10 sample map's (0, 0) sits in the 16x12 frame: centred, with 1
# row of padding above and below and 3 columns on each side.
OFFSET = (1, 3)


@pytest.fixture
def grid_map():
    """
    Fixture for the parsed 10x10 map.
    """
    return parse_map("\n".join(MAP), **LIMITS)


@pytest.fixture
def comm_map(grid_map):
    """
    Fixture for the communicator's starting map, centred in the 16x12 frame.
    """
    return CommunicatorMap.from_grid_map(grid_map, max_map_size=(16, 12))


def framed(position):
    """
    Return a sample-map position shifted into the frame.

    Parameters:
        position: (row, col) on the sample map.

    Returns:
        tuple: (row, col) of the same cell in the frame.
    """
    return to_frame(position, OFFSET)


def channel(channels, name):
    """
    Return one channel of a to_channels result by its name.

    Parameters:
        channels: The array from to_channels.
        name: A name from CHANNELS.

    Returns:
        np.ndarray: That channel's grid.
    """
    return channels[CHANNELS.index(name)]


# Empty Map Generator


def test_starting_map_is_the_padded_frame(comm_map):
    """
    Test that the starting map's layout is the full padded frame, 12 rows by 16
    columns, with the 10x10 map centred and padding around it.
    """
    assert comm_map.layout.shape == (12, 16)
    assert comm_map.offset == OFFSET
    assert (comm_map.layout[[0, 11], :] == Tile.PADDING).all()
    assert (comm_map.layout[:, [0, 1, 2, 13, 14, 15]] == Tile.PADDING).all()


def test_starting_map_keeps_walls_exit_and_painting(comm_map, grid_map):
    """
    Test that the starting map shows the map's walls, exit and painting in the
    same (row, col) cells as the map.
    """
    layout = comm_map.layout[1:11, 3:13]

    assert np.array_equal(layout == Tile.WALL, grid_map.grid == Tile.WALL)
    assert layout[ENTRANCE] == Tile.ENTRANCE_EXIT
    assert layout[PAINTING] == Tile.PAINTING


def test_starting_map_hides_alarms_and_the_guard(comm_map):
    """
    Test that the starting map shows no alarms (the hall alarm's cell reads as
    floor) and no guard position (requirement 7.1).
    """
    assert comm_map.known_alarms == set()
    assert comm_map.guard_last_reported is None
    assert not (comm_map.layout == Tile.ALARM).any()
    assert comm_map.layout[framed(HALL_ALARM)] == Tile.FLOOR


def test_layout_is_read_only(comm_map):
    """
    Test that the layout cannot be changed, like GridMap's grid.
    """
    with pytest.raises(ValueError):
        comm_map.layout[1, 1] = Tile.WALL


# Write


def test_a_reported_alarm_is_marked(comm_map):
    """
    Test that a delivered REPORT_ALARM marks that alarm (requirement 7.2).
    """
    comm_map.write_alarm(HALL_ALARM)

    assert comm_map.known_alarms == {HALL_ALARM}


def test_an_alarm_report_with_no_position_changes_nothing(comm_map):
    """
    Test that a REPORT_ALARM with no position (nothing was visible) marks
    nothing.
    """
    comm_map.write_alarm(None)

    assert comm_map.known_alarms == set()


def test_reporting_the_same_alarm_twice_keeps_one_mark(comm_map):
    """
    Test that reporting the same alarm again does not add a second mark.
    """
    comm_map.write_alarm(HALL_ALARM)
    comm_map.write_alarm(HALL_ALARM)

    assert comm_map.known_alarms == {HALL_ALARM}


def test_a_reported_guard_is_stored_and_replaced(comm_map):
    """
    Test that a delivered REPORT_GUARD stores the guard's position, and a later
    report replaces it (requirement 7.3).
    """
    comm_map.write_guard((4, 4))
    assert comm_map.guard_last_reported == (4, 4)

    comm_map.write_guard((5, 6))
    assert comm_map.guard_last_reported == (5, 6)


def test_a_guard_report_with_no_position_keeps_the_last_one(comm_map):
    """
    Test that a REPORT_GUARD with no position keeps the last reported position.
    """
    comm_map.write_guard((4, 4))
    comm_map.write_guard(None)

    assert comm_map.guard_last_reported == (4, 4)


def test_marks_never_fade(comm_map):
    """
    Test that marks stay on the map however many other reports follow: there
    are no staleness levels (requirement 7.4).
    """
    comm_map.write_alarm(HALL_ALARM)

    for step in range(100):
        comm_map.write_guard((2, 1 + step % 8))
        comm_map.write_alarm(None)

    assert comm_map.known_alarms == {HALL_ALARM}
    known = channel(comm_map.to_channels(None, None), "known_alarm")
    assert known[framed(HALL_ALARM)] == 1


# Update from one step's reports

NOTHING = (Message.NONE, None)


def test_update_writes_both_lines(comm_map):
    """
    Test that update_from_reports reads both lines: an alarm report on the
    thief line and a guard report on the hacker line in the same step.
    """
    comm_map.update_from_reports(
        ((Message.REPORT_ALARM, HALL_ALARM), (Message.REPORT_GUARD, (4, 4)))
    )

    assert comm_map.known_alarms == {HALL_ALARM}
    assert comm_map.guard_last_reported == (4, 4)


def test_update_reads_the_hacker_line_for_alarms(comm_map):
    """
    Test that an alarm report on the hacker line marks the alarm too, and a
    guard report on the thief line sets the guard.
    """
    comm_map.update_from_reports(
        ((Message.REPORT_GUARD, (5, 6)), (Message.REPORT_ALARM, PAINTING))
    )

    assert comm_map.known_alarms == {PAINTING}
    assert comm_map.guard_last_reported == (5, 6)


def test_update_with_no_positions_changes_nothing(comm_map):
    """
    Test that reports with no position (nothing was visible) leave the map as
    it was: no alarm marked, and the last guard position kept.
    """
    comm_map.write_guard((4, 4))
    comm_map.update_from_reports(
        ((Message.REPORT_ALARM, None), (Message.REPORT_GUARD, None))
    )

    assert comm_map.known_alarms == set()
    assert comm_map.guard_last_reported == (4, 4)


@pytest.mark.parametrize(
    "message",
    [Message.NONE, Message.DROPPED, Message.REPORT_DONE],
    ids=lambda message: message.name,
)
def test_update_ignores_other_messages(comm_map, message):
    """
    Test that a line holding anything but REPORT_ALARM or REPORT_GUARD changes
    nothing, even with a position beside it.

    Parameters:
        comm_map: The communicator's starting map.
        message: A message that is not an alarm or guard report.
    """
    comm_map.update_from_reports(((message, HALL_ALARM), (message, (4, 4))))

    assert comm_map.known_alarms == set()
    assert comm_map.guard_last_reported is None


def test_update_with_nothing_received(comm_map):
    """
    Test that a step with nothing on either line changes nothing.
    """
    comm_map.update_from_reports((NOTHING, NOTHING))

    assert comm_map.known_alarms == set()
    assert comm_map.guard_last_reported is None


# Read


def test_channels_have_the_claude_md_order_and_shape(comm_map):
    """
    Test that CHANNELS lists the 7 channels in the order CLAUDE.md fixes, and
    to_channels returns a float32 array of shape (7, 12, 16).
    """
    assert CHANNELS == (
        "wall",
        "exit",
        "painting",
        "known_alarm",
        "guard_last_reported",
        "thief",
        "hacker",
    )

    channels = comm_map.to_channels((1, 1), (2, 2))

    assert channels.shape == (7, 12, 16)
    assert channels.dtype == np.float32


def test_layout_channels(comm_map):
    """
    Test that the wall, exit and painting channels are 1 exactly on those
    cells. Padding reads as wall, like the ground window and line of sight.
    """
    channels = comm_map.to_channels(None, None)

    blocked = (comm_map.layout == Tile.WALL) | (comm_map.layout == Tile.PADDING)
    assert np.array_equal(channel(channels, "wall"), blocked)
    assert list(zip(*np.nonzero(channel(channels, "exit")))) == [framed(ENTRANCE)]
    assert list(zip(*np.nonzero(channel(channels, "painting")))) == [framed(PAINTING)]


def test_known_alarm_and_guard_channels(comm_map):
    """
    Test that the known_alarm channel shows every reported alarm and the
    guard_last_reported channel shows the last guard report, and both are empty
    before any report.
    """
    before = comm_map.to_channels(None, None)
    assert not channel(before, "known_alarm").any()
    assert not channel(before, "guard_last_reported").any()

    # The painting's alarm sits on the painting cell, so it can be reported too.
    comm_map.write_alarm(HALL_ALARM)
    comm_map.write_alarm(PAINTING)
    comm_map.write_guard((4, 4))
    comm_map.write_guard((5, 6))
    after = comm_map.to_channels(None, None)

    assert set(zip(*np.nonzero(channel(after, "known_alarm")))) == {
        framed(HALL_ALARM),
        framed(PAINTING),
    }
    assert list(zip(*np.nonzero(channel(after, "guard_last_reported")))) == [
        framed((5, 6))
    ]


def test_agent_channels_show_each_agent_until_it_exits(comm_map):
    """
    Test that the thief and hacker channels each mark that agent's cell, and
    are empty once the agent has exited (position None).
    """
    both = comm_map.to_channels((1, 1), (2, 2))
    assert list(zip(*np.nonzero(channel(both, "thief")))) == [framed((1, 1))]
    assert list(zip(*np.nonzero(channel(both, "hacker")))) == [framed((2, 2))]

    # Both ground agents may stand on the same cell.
    shared = comm_map.to_channels((4, 4), (4, 4))
    cell = framed((4, 4))
    assert channel(shared, "thief")[cell] == channel(shared, "hacker")[cell] == 1

    thief_exited = comm_map.to_channels(None, (2, 2))
    assert not channel(thief_exited, "thief").any()
    assert channel(thief_exited, "hacker")[framed((2, 2))] == 1
