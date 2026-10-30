import numpy as np
import pytest

from heist_env.comm_map import CHANNELS, CommunicatorMap
from heist_env.grid_map import parse_map
from heist_env.tiles import Tile

# The same limits as configs/env/heist.yaml.
LIMITS = dict(
    painting_min_distance=10,
    min_map_size=(10, 10),
    max_map_size=(16, 12),
    n_max_hall_alarms=2,
)

# A valid 10x10 map with one hall alarm at (3, 3).
MAP = [
    "##########",
    "E........#",
    "#........#",
    "#..A.....#",
    "#........#",
    "#........#",
    "#........#",
    "#........#",
    "#.......P#",
    "##########",
]
ENTRANCE, PAINTING, HALL_ALARM = (1, 0), (8, 8), (3, 3)


@pytest.fixture
def grid_map():
    """
    Fixture for the parsed 10x10 map.
    """
    return parse_map("\n".join(MAP), **LIMITS)


@pytest.fixture
def comm_map(grid_map):
    """
    Fixture for the communicator's starting map, in the 16x12 frame.
    """
    return CommunicatorMap.from_grid_map(grid_map, max_map_size=(16, 12))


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
    columns, with padding outside the 10x10 map.
    """
    assert comm_map.layout.shape == (12, 16)
    assert (comm_map.layout[:, 10:] == Tile.PADDING).all()
    assert (comm_map.layout[10:, :] == Tile.PADDING).all()


def test_starting_map_keeps_walls_exit_and_painting(comm_map, grid_map):
    """
    Test that the starting map shows the map's walls, exit and painting in the
    same (row, col) cells as the map.
    """
    layout = comm_map.layout[:10, :10]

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
    assert comm_map.layout[HALL_ALARM] == Tile.FLOOR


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
    assert channel(comm_map.to_channels(None, None), "known_alarm")[HALL_ALARM] == 1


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
    cells.
    """
    channels = comm_map.to_channels(None, None)

    # Padding reads as 0 in the wall channel for now: whether it should read as
    # wall is still to confirm with Ethan.
    assert np.array_equal(channel(channels, "wall"), comm_map.layout == Tile.WALL)
    assert list(zip(*np.nonzero(channel(channels, "exit")))) == [ENTRANCE]
    assert list(zip(*np.nonzero(channel(channels, "painting")))) == [PAINTING]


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
        HALL_ALARM,
        PAINTING,
    }
    assert list(zip(*np.nonzero(channel(after, "guard_last_reported")))) == [(5, 6)]


def test_agent_channels_show_each_agent_until_it_exits(comm_map):
    """
    Test that the thief and hacker channels each mark that agent's cell, and
    are empty once the agent has exited (position None).
    """
    both = comm_map.to_channels((1, 1), (2, 2))
    assert list(zip(*np.nonzero(channel(both, "thief")))) == [(1, 1)]
    assert list(zip(*np.nonzero(channel(both, "hacker")))) == [(2, 2)]

    # Both ground agents may stand on the same cell.
    shared = comm_map.to_channels((4, 4), (4, 4))
    assert channel(shared, "thief")[4, 4] == channel(shared, "hacker")[4, 4] == 1

    thief_exited = comm_map.to_channels(None, (2, 2))
    assert not channel(thief_exited, "thief").any()
    assert channel(thief_exited, "hacker")[2, 2] == 1
