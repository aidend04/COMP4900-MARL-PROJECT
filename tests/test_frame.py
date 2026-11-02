from itertools import product

import numpy as np
import pytest
from limits import GEN_KWARGS, LIMITS
from sample_map import ENTRANCE, HALL_ALARM, MAP, PAINTING

from heist_env.alarms import alarm_radius, alarm_zone
from heist_env.comm_map import CHANNELS, CommunicatorMap
from heist_env.frame import frame_offset, pad_to_frame, to_frame
from heist_env.grid_map import bfs_distances, parse_map
from heist_env.line_of_sight import has_line_of_sight
from heist_env.map_generator import generate_map
from heist_env.tiles import Tile

FRAME = LIMITS["max_map_size"]
FRAME_WIDTH, FRAME_HEIGHT = FRAME
MIN_WIDTH, MIN_HEIGHT = LIMITS["min_map_size"]

# Every allowed map size as (width, height): 7 widths by 3 heights.
SIZES = list(
    product(range(MIN_WIDTH, FRAME_WIDTH + 1), range(MIN_HEIGHT, FRAME_HEIGHT + 1))
)


@pytest.fixture(scope="module")
def maps_by_size():
    """
    Fixture with one generated map of every allowed size, keyed by (width,
    height): the first seed that gives each size.
    """
    found = {}

    for seed in range(1000):
        grid_map = generate_map(seed, **GEN_KWARGS)
        found.setdefault((grid_map.width, grid_map.height), grid_map)

        if len(found) == len(SIZES):
            return found

    raise AssertionError(f"seeds 0-999 missed sizes {set(SIZES) - set(found)}")


def padding_sides(grid_shape):
    """
    Return the padding rows above and below a map, and columns left and right.

    Parameters:
        grid_shape: The map grid's shape, (height, width).

    Returns:
        (top, bottom, left, right) padding counts.
    """
    height, width = grid_shape
    top, left = frame_offset(grid_shape, FRAME)
    return top, FRAME_HEIGHT - height - top, left, FRAME_WIDTH - width - left


# frame_offset


def test_the_baseline_size_is_centred():
    """
    Test that a 10x10 map gets 1 row of padding above and below and 3 columns on
    each side of the 16x12 frame.
    """
    assert frame_offset((10, 10), FRAME) == (1, 3)


def test_the_largest_map_has_no_offset():
    """
    Test that a 16x12 map fills the frame exactly.
    """
    assert frame_offset((12, 16), FRAME) == (0, 0)


def test_an_odd_leftover_goes_to_the_bottom_and_right():
    """
    Test that an 11 high, 13 wide map (1 leftover row, 3 leftover columns) puts
    the extra row below and the extra column on the right.
    """
    assert frame_offset((11, 13), FRAME) == (0, 1)


@pytest.mark.parametrize("width, height", SIZES)
def test_every_size_is_centred(width, height):
    """
    Test that for every allowed size, the padding on opposite sides differs by at
    most one, and any extra is on the bottom or right.
    """
    top, bottom, left, right = padding_sides((height, width))

    assert min(top, bottom, left, right) >= 0
    assert bottom - top in (0, 1)
    assert right - left in (0, 1)


@pytest.mark.parametrize("shape", [(13, 10), (10, 17), (13, 17)])
def test_a_map_bigger_than_the_frame_raises(shape):
    """
    Test that a map taller or wider than the frame raises ValueError instead of
    giving a negative offset.
    """
    with pytest.raises(ValueError):
        frame_offset(shape, FRAME)


def test_frame_offset_reads_the_frame_as_width_then_height():
    """
    Test that max_map_size is read as (width, height) and map_shape as (height,
    width): a 12 high, 10 wide map fits a 10 wide, 12 high frame exactly.
    """
    assert frame_offset((12, 10), (10, 12)) == (0, 0)

    with pytest.raises(ValueError):
        frame_offset((10, 12), (10, 12))


# pad_to_frame


@pytest.mark.parametrize("width, height", SIZES)
def test_padded_frame_holds_the_map_at_the_offset(maps_by_size, width, height):
    """
    Test that for every size, the padded grid is 12 by 16, holds the map
    unchanged at the offset, and is PADDING everywhere else.
    """
    grid = maps_by_size[(width, height)].grid
    padded = pad_to_frame(grid, FRAME)
    row, col = frame_offset(grid.shape, FRAME)

    assert padded.shape == (FRAME_HEIGHT, FRAME_WIDTH)
    assert np.array_equal(padded[row : row + height, col : col + width], grid)

    outside = np.ones(padded.shape, dtype=bool)
    outside[row : row + height, col : col + width] = False
    assert (padded[outside] == Tile.PADDING).all()
    assert (padded == Tile.PADDING).sum() == FRAME_WIDTH * FRAME_HEIGHT - grid.size


def test_the_largest_map_gets_no_padding(maps_by_size):
    """
    Test that a 16x12 map comes back unchanged, with no padding cells.
    """
    grid = maps_by_size[(FRAME_WIDTH, FRAME_HEIGHT)].grid
    padded = pad_to_frame(grid, FRAME)

    assert np.array_equal(padded, grid)
    assert not (padded == Tile.PADDING).any()


def test_padded_frame_is_read_only_and_keeps_the_dtype(baseline):
    """
    Test that the padded grid is read-only, like GridMap's grid, and has the
    grid's dtype.
    """
    padded = pad_to_frame(baseline.grid, FRAME)

    assert padded.dtype == baseline.grid.dtype
    with pytest.raises(ValueError):
        padded[0, 0] = Tile.FLOOR


def test_pad_to_frame_does_not_change_the_grid():
    """
    Test that padding a writeable grid leaves it as it was, and the padded grid
    is a separate array.
    """
    grid = parse_map("\n".join(MAP), **LIMITS).grid.copy()
    before = grid.copy()

    padded = pad_to_frame(grid, FRAME)

    assert np.array_equal(grid, before)
    assert not np.shares_memory(grid, padded)


def test_pad_to_frame_rejects_a_map_bigger_than_the_frame():
    """
    Test that a grid larger than the frame raises ValueError.
    """
    with pytest.raises(ValueError):
        pad_to_frame(np.zeros((13, 17), dtype=np.int8), FRAME)


# to_frame


def test_to_frame_adds_the_offset():
    """
    Test that to_frame shifts a position by the offset and returns plain ints.
    """
    position = to_frame((np.int64(2), np.int64(5)), (1, 3))

    assert position == (3, 8)
    assert all(type(value) is int for value in position)


@pytest.mark.parametrize("width, height", SIZES)
def test_positions_land_on_their_cells_in_the_frame(maps_by_size, width, height):
    """
    Test that for every size, the entrance, the painting and every hall alarm,
    shifted with to_frame, land on the same cell type in the padded grid.
    """
    grid_map = maps_by_size[(width, height)]
    padded = pad_to_frame(grid_map.grid, FRAME)
    offset = frame_offset(grid_map.grid.shape, FRAME)

    assert padded[to_frame(grid_map.entrance, offset)] == Tile.ENTRANCE_EXIT
    assert padded[to_frame(grid_map.painting, offset)] == Tile.PAINTING
    for alarm in grid_map.alarms[1:]:
        assert padded[to_frame(alarm, offset)] == Tile.ALARM


# Multi-size: the rules give the same answers on the padded frame


def shift_all(cells, offset):
    """
    Shift a set of map positions into the frame.

    Parameters:
        cells: An iterable of (row, col) map positions.
        offset: (row offset, col offset) from frame_offset.

    Returns:
        The set of shifted positions.
    """
    return {to_frame(cell, offset) for cell in cells}


@pytest.mark.parametrize("width, height", SIZES)
def test_padding_is_never_walked_on(maps_by_size, width, height):
    """
    Test that BFS from the entrance reaches the same cells, at the same
    distances, on the padded grid as on the map: padding is never walkable.
    """
    grid_map = maps_by_size[(width, height)]
    padded = pad_to_frame(grid_map.grid, FRAME)
    row, col = offset = frame_offset(grid_map.grid.shape, FRAME)

    on_map = bfs_distances(grid_map.grid, grid_map.entrance)
    on_frame = bfs_distances(padded, to_frame(grid_map.entrance, offset))

    assert np.array_equal(on_frame[row : row + height, col : col + width], on_map)
    assert (on_frame[padded == Tile.PADDING] == -1).all()


@pytest.mark.parametrize("width, height", SIZES)
def test_alarm_zones_are_the_same_on_the_padded_frame(maps_by_size, width, height):
    """
    Test that every alarm zone on the padded grid is the map's zone shifted by
    the offset, so padding cuts zones like a wall.
    """
    grid_map = maps_by_size[(width, height)]
    padded = pad_to_frame(grid_map.grid, FRAME)
    offset = frame_offset(grid_map.grid.shape, FRAME)
    radius = alarm_radius(
        width,
        height,
        small=GEN_KWARGS["alarm_radius_small"],
        large=GEN_KWARGS["alarm_radius_large"],
        max_side=GEN_KWARGS["alarm_radius_max_side"],
    )

    for alarm in grid_map.alarms:
        on_map = alarm_zone(grid_map.grid, alarm, radius)
        on_frame = alarm_zone(padded, to_frame(alarm, offset), radius)
        assert on_frame == shift_all(on_map, offset)


def test_line_of_sight_is_the_same_on_the_padded_frame(baseline):
    """
    Test that line of sight between every pair of baseline cells gives the same
    answer on the padded grid as on the map.
    """
    padded = pad_to_frame(baseline.grid, FRAME)
    offset = frame_offset(baseline.grid.shape, FRAME)
    cells = [tuple(cell) for cell in np.argwhere(np.ones(baseline.grid.shape))]

    for a, b in product(cells, cells):
        assert has_line_of_sight(baseline.grid, a, b) == has_line_of_sight(
            padded, to_frame(a, offset), to_frame(b, offset)
        )


@pytest.mark.parametrize("width, height", SIZES)
def test_alarm_radius_follows_the_unpadded_size(width, height):
    """
    Test that the zone radius comes from the map's own size, not the frame's:
    1 when both sides are 12 or less, 2 when the map is wider.
    """
    radius = alarm_radius(
        width,
        height,
        small=GEN_KWARGS["alarm_radius_small"],
        large=GEN_KWARGS["alarm_radius_large"],
        max_side=GEN_KWARGS["alarm_radius_max_side"],
    )

    assert radius == (2 if width > 12 else 1)


# Multi-size: the communicator's observation


@pytest.mark.parametrize("width, height", SIZES)
def test_communicator_observation_is_the_same_size_on_every_map(
    maps_by_size, width, height
):
    """
    Test that the communicator's channels are (7, 12, 16) on every map size, so
    network input size never changes (the card's done-when).
    """
    comm_map = CommunicatorMap.from_grid_map(maps_by_size[(width, height)], FRAME)

    channels = comm_map.to_channels((1, 1), (1, 1))

    assert channels.shape == (len(CHANNELS), FRAME_HEIGHT, FRAME_WIDTH)


@pytest.mark.parametrize("width, height", SIZES)
def test_communicator_layout_is_the_padded_map(maps_by_size, width, height):
    """
    Test that for every size, the communicator's layout is the padded grid with
    hall alarms hidden as floor, and its offset is frame_offset's.
    """
    grid_map = maps_by_size[(width, height)]
    comm_map = CommunicatorMap.from_grid_map(grid_map, FRAME)

    expected = pad_to_frame(grid_map.grid, FRAME).copy()
    expected[expected == Tile.ALARM] = Tile.FLOOR

    assert np.array_equal(comm_map.layout, expected)
    assert comm_map.offset == frame_offset(grid_map.grid.shape, FRAME)


@pytest.mark.parametrize("width, height", SIZES)
def test_communicator_wall_channel_covers_padding(maps_by_size, width, height):
    """
    Test that the wall channel is 1 on every wall and every padding cell, and 0
    on every walkable cell.
    """
    comm_map = CommunicatorMap.from_grid_map(maps_by_size[(width, height)], FRAME)

    wall = comm_map.to_channels(None, None)[CHANNELS.index("wall")]

    blocked = (comm_map.layout == Tile.WALL) | (comm_map.layout == Tile.PADDING)
    assert np.array_equal(wall == 1, blocked)


def test_communicator_channels_shift_every_position():
    """
    Test that on the 10x10 sample map (offset (1, 3)), the exit, painting, known
    alarm, guard and agent channels each mark the shifted cell.
    """
    comm_map = CommunicatorMap.from_grid_map(parse_map("\n".join(MAP), **LIMITS), FRAME)
    comm_map.write_alarm(HALL_ALARM)
    comm_map.write_guard((4, 4))
    channels = comm_map.to_channels((1, 1), (2, 2))

    def marked(name):
        cells = np.argwhere(channels[CHANNELS.index(name)]).tolist()
        return {tuple(cell) for cell in cells}

    assert marked("exit") == {to_frame(ENTRANCE, (1, 3))}
    assert marked("painting") == {to_frame(PAINTING, (1, 3))}
    assert marked("known_alarm") == {to_frame(HALL_ALARM, (1, 3))}
    assert marked("guard_last_reported") == {(5, 7)}
    assert marked("thief") == {(2, 4)}
    assert marked("hacker") == {(3, 5)}
