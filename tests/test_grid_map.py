from dataclasses import replace

import numpy as np
import pytest
from limits import LIMITS
from sample_map import NO_SPAWN_MAP

from heist_env.grid_map import (
    GridMap,
    all_walkable_reachable,
    bfs_distances,
    load_baseline_map,
    load_map,
    parse_map,
)
from heist_env.tiles import WALKABLE_TILES, Tile

MIN_DISTANCE = LIMITS["painting_min_distance"]


# Baseline Tests


def test_baseline_is_10x10(baseline):
    """
    Test that the baseline map is 10x10.

    Parameters:
        baseline: The baseline GridMap object.
    """
    assert baseline.grid.shape == (10, 10)


def test_baseline_has_one_entrance_on_the_edge(baseline):
    """
    Test that the baseline map has exactly one entrance and that it is located
    on the edge of the grid.

    Parameters:
        baseline: The baseline GridMap object.
    """
    row, col = baseline.entrance
    assert np.count_nonzero(baseline.grid == Tile.ENTRANCE_EXIT) == 1
    assert row in (0, 9) or col in (0, 9)


def test_baseline_painting_is_far_enough_and_reachable(baseline):
    """
    Test that the painting in the baseline map is reachable from the entrance
    and meets the minimum distance requirement.

    Parameters:
        baseline: The baseline GridMap object.
    """
    distance = bfs_distances(baseline.grid, baseline.entrance)[baseline.painting]
    assert distance >= MIN_DISTANCE


def test_baseline_has_no_hall_alarms(baseline):
    """
    Test that the baseline map has no hall alarms and that the alarms tuple only
    contains the painting.

    Parameters:
        baseline: The baseline GridMap object.
    """
    assert not np.any(baseline.grid == Tile.ALARM)
    assert baseline.alarms == (baseline.painting,)


def test_baseline_guard_start(baseline):
    """
    Test that the guard's starting position in the baseline map is on a floor tile
    and is the floor cell furthest from both the entrance and the painting.

    Parameters:
        baseline: The baseline GridMap object.
    """
    assert baseline.grid[baseline.guard_start] == Tile.FLOOR
    # (1, 8) and (8, 1) tie on both distances (8 from the entrance, 7 from the
    # painting), so the tie-break picks the lower row.
    assert baseline.guard_start == (1, 8)


# Grid object tests
def test_grid_is_read_only(baseline):
    """
    Test that the grid in the baseline map is read-only and cannot be modified.

    Parameters:
        baseline: The baseline GridMap object.
    """
    with pytest.raises(ValueError):
        baseline.grid[1, 1] = Tile.WALL


def test_loading_twice_gives_the_same_map():
    """
    Test that loading the baseline map twice results in identical grid maps.
    """
    a, b = load_baseline_map(**LIMITS), load_baseline_map(**LIMITS)
    assert a == b
    assert hash(a) == hash(b)


def test_maps_with_different_grids_are_not_equal(baseline):
    """
    Test that two maps with the same positions but different grids are not equal.
    """
    grid = baseline.grid.copy()
    grid[2, 2] = Tile.WALL
    changed = GridMap(
        grid,
        baseline.entrance,
        baseline.painting,
        baseline.alarms,
        baseline.guard_start,
    )
    assert changed != baseline


# A valid 10x10 map, so each bad-map test changes one thing.
GOOD = [
    "##########",
    "E........#",
    "#........#",
    "#........#",
    "#........#",
    "#........#",
    "#........#",
    "#........#",
    "#.......P#",
    "##########",
]


def with_cell(row: int, col: int, char: str):
    """
    Replace the character at the specified position in the grid with a new character.

    Parameters:
        row (int): The row index of the cell to replace.
        col (int): The column index of the cell to replace.
        char (str): The new character to place in the cell.

    Returns:
        str: The modified grid as a string with the specified cell replaced.
    """
    lines = list(GOOD)
    lines[row] = lines[row][:col] + char + lines[row][col + 1 :]

    return "\n".join(lines)


def test_good_map_parses():
    """
    Test that a good map can be parsed without errors.
    """
    parse_map("\n".join(GOOD), **LIMITS)


def test_only_the_baseline_has_a_guard_start(tmp_path):
    """
    Test that a parsed or loaded map has no fixed guard start, since the guard
    spawns at random on every map except the baseline.
    """
    path = tmp_path / "map.txt"
    path.write_text("\n".join(GOOD))

    assert parse_map("\n".join(GOOD), **LIMITS).guard_start is None
    assert load_map(path, **LIMITS).guard_start is None


# Bad map variants, each with a single error, and the expected error message substring.
@pytest.mark.parametrize(
    "text, message",
    [
        (with_cell(0, 5, "E"), "exactly one entrance"),
        (with_cell(8, 8, "."), "exactly one painting"),
        (with_cell(1, 5, "?"), "unknown character"),
        (with_cell(1, 0, "#"), "exactly one entrance"),
        (with_cell(1, 5, "P"), "exactly one painting"),
        ("\n".join(GOOD[:5]), "10x10 to 16x12"),
        ("\n".join(GOOD[:5] + ["#......#"] + GOOD[6:]), "not all the same length"),
        ("\n".join(GOOD[:5] + [""] + GOOD[5:]), "not all the same length"),
        ("", "the map is empty"),
        ("\n  \n", "the map is empty"),
    ],
)
def test_bad_maps_are_rejected(text: str, message: str):
    """
    Test that invalid maps raise a ValueError with the expected message.

    Parameters:
        text (str): The map text to parse.
        message (str): The expected substring in the ValueError message.
    """
    with pytest.raises(ValueError, match=message):
        parse_map(text, **LIMITS)


def test_entrance_not_on_edge_is_rejected():
    """
    Test that a map with an entrance not on the edge raises a ValueError.
    """
    text = with_cell(1, 0, "#")
    text = text.replace("#........#", "#...E....#", 1)

    with pytest.raises(ValueError, match="not on the edge"):
        parse_map(text, **LIMITS)


def test_unreachable_painting_is_rejected():
    """
    Test that a map with a painting that cannot be reached from the entrance
    raises a ValueError.
    """
    lines = list(GOOD)
    lines[7] = "##########"
    lines[8] = "#######.P#"

    with pytest.raises(ValueError, match="cannot be reached"):
        parse_map("\n".join(lines), **LIMITS)


# GOOD with walls around the cell at (3, 7), cutting it off from the rest of
# the map. {} is the cell's character.
POCKET = [
    "##########",
    "E........#",
    "#......#.#",
    "#.....#{}##",
    "#......#.#",
    "#........#",
    "#........#",
    "#........#",
    "#.......P#",
    "##########",
]


@pytest.mark.parametrize("char", [".", "A"], ids=["floor", "hall-alarm"])
def test_a_cut_off_walkable_cell_is_rejected(char):
    """
    Test that a map with a walkable cell walled off from the entrance raises a
    ValueError: a floor cell, and a hall alarm, which the old floor-only check
    let through.
    """
    text = "\n".join(POCKET).format(char)

    with pytest.raises(ValueError, match="walkable cell cannot be reached"):
        parse_map(text, **LIMITS)


def test_a_cut_off_wall_is_allowed():
    """
    Test that walls can enclose a cell that is itself wall: only walkable
    cells have to be reachable.
    """
    grid_map = parse_map("\n".join(POCKET).format("#"), **LIMITS)

    assert grid_map.grid[3, 7] == Tile.WALL


@pytest.mark.parametrize("tile", sorted(WALKABLE_TILES), ids=lambda t: t.name)
def test_all_walkable_reachable_flags_each_walkable_tile(tile):
    """
    Test that all_walkable_reachable is False when a cell of any walkable type
    has a distance of -1, and True when that cell is wall or padding.
    """
    grid = np.full((2, 2), Tile.FLOOR, dtype=np.int8)
    distances = np.array([[0, 1], [1, -1]])

    grid[1, 1] = tile
    assert not all_walkable_reachable(grid, distances)

    for blocked in (Tile.WALL, Tile.PADDING):
        grid[1, 1] = blocked
        assert all_walkable_reachable(grid, distances)


def test_painting_too_close_is_rejected():
    """
    Test that a map with a painting that is too close to the entrance raises a
    ValueError.
    """
    with pytest.raises(ValueError, match="at least"):
        parse_map(with_cell(8, 8, ".").replace("E........#", "E..P.....#"), **LIMITS)


def test_load_map_reads_a_file(tmp_path):
    """
    Test that load_map reads a map file from disk.
    """
    path = tmp_path / "map.txt"
    path.write_text("\n".join(GOOD))

    assert load_map(path, **LIMITS).entrance == (1, 0)


def test_load_map_skips_a_byte_order_mark(tmp_path):
    """
    Test that a map file saved with a UTF-8 byte order mark still loads.
    """
    path = tmp_path / "map.txt"
    path.write_text("\n".join(GOOD), encoding="utf-8-sig")

    assert load_map(path, **LIMITS).entrance == (1, 0)


def test_blank_lines_around_the_map_are_ignored():
    """
    Test that blank lines before and after the map rows are ignored.
    """
    assert parse_map("\n\n" + "\n".join(GOOD) + "\n\n", **LIMITS).entrance == (
        1,
        0,
    )


# Hall alarm tests


def with_hall_alarms(*cells: tuple[int, int]) -> str:
    """
    Return the GOOD map with a hall alarm ("A") on each given cell.

    Parameters:
        cells: (row, col) of each hall alarm.

    Returns:
        str: The map text.
    """
    lines = list(GOOD)

    for row, col in cells:
        lines[row] = lines[row][:col] + "A" + lines[row][col + 1 :]

    return "\n".join(lines)


def test_hall_alarms_up_to_n_max_are_allowed():
    """
    Test that a map with exactly N_max hall alarms parses, and that the alarm
    list puts the painting's alarm first, then the hall alarms. The two hall
    alarms are three columns apart, so their zones don't overlap.
    """
    grid_map = parse_map(with_hall_alarms((3, 3), (3, 6)), **LIMITS)

    assert grid_map.alarms == ((8, 8), (3, 3), (3, 6))


def test_too_many_hall_alarms_are_rejected():
    """
    Test that a map with more than N_max hall alarms raises a ValueError.
    """
    with pytest.raises(ValueError, match="3 hall alarms, it must have at most 2"):
        parse_map(with_hall_alarms((3, 3), (3, 5), (3, 7)), **LIMITS)


def test_painting_alarm_is_not_counted():
    """
    Test that the painting's alarm does not count towards N_max: with N_max = 0,
    a map with no hall alarms parses, and one hall alarm is too many.
    """
    limits = {**LIMITS, "n_max_hall_alarms": 0}

    assert parse_map("\n".join(GOOD), **limits).alarms == ((8, 8),)

    with pytest.raises(ValueError, match="at most 0"):
        parse_map(with_hall_alarms((3, 3)), **limits)


def test_load_map_checks_hall_alarms(tmp_path):
    """
    Test that load_map passes N_max on to the check, so a map file with too
    many hall alarms is rejected.
    """
    path = tmp_path / "map.txt"
    path.write_text(with_hall_alarms((3, 3), (3, 5), (3, 7)))

    with pytest.raises(ValueError, match="at most 2"):
        load_map(path, **LIMITS)


# Painting alarm tests

# The painting in GOOD is at (8, 8); (3, 3) is a hall alarm.
BAD_ALARM_LISTS = {
    "no alarms": (),
    "hall alarm only": ((3, 3),),
    "painting not first": ((3, 3), (8, 8)),
    "painting twice": ((8, 8), (3, 3), (8, 8)),
}


@pytest.mark.parametrize("alarms", BAD_ALARM_LISTS.values(), ids=BAD_ALARM_LISTS)
def test_map_without_one_painting_alarm_first_is_rejected(alarms):
    """
    Test that a GridMap built without the loader is rejected unless its alarm
    list holds the painting's alarm exactly once, first.

    Parameters:
        alarms: An alarm list that breaks the rule.
    """
    grid_map = parse_map(with_hall_alarms((3, 3)), **LIMITS)

    with pytest.raises(ValueError, match="painting's alarm"):
        replace(grid_map, alarms=alarms)


def test_map_with_the_painting_alarm_first_is_accepted():
    """
    Test that a GridMap built without the loader is accepted when the painting's
    alarm comes first, with or without hall alarms after it.
    """
    grid_map = parse_map(with_hall_alarms((3, 3)), **LIMITS)

    assert replace(grid_map, alarms=((8, 8),)).alarms == ((8, 8),)
    assert replace(grid_map, alarms=((8, 8), (3, 3))).alarms == ((8, 8), (3, 3))


# Alarm zones may not overlap


def test_a_hall_alarm_zone_overlapping_the_paintings_is_rejected():
    """
    Test that parse_map rejects a hall alarm two rows above the painting: with
    r = 1 on a 10x10 map, the two 3x3 zones share a row of cells.
    """
    with pytest.raises(ValueError, match="overlap"):
        parse_map(with_hall_alarms((6, 8)), **LIMITS)


def test_two_hall_alarm_zones_overlapping_are_rejected():
    """
    Test that two hall alarms whose zones share a cell are rejected too, not
    only a hall alarm next to the painting.
    """
    with pytest.raises(ValueError, match="overlap"):
        parse_map(with_hall_alarms((3, 3), (3, 5)), **LIMITS)


def test_zones_that_only_touch_are_allowed():
    """
    Test that zones side by side, sharing no cell, are allowed: a hall alarm
    three rows above the painting, and two hall alarms three columns apart.
    """
    above = parse_map(with_hall_alarms((5, 8)), **LIMITS)
    apart = parse_map(with_hall_alarms((3, 2), (3, 5)), **LIMITS)

    assert above.alarms == ((8, 8), (5, 8))
    assert apart.alarms == ((8, 8), (3, 2), (3, 5))


def wide_map_with_alarms(width: int) -> str:
    """
    Return a 10-high map of the given width, entrance top left and painting
    bottom right, with hall alarms at (3, 3) and (3, 7): four columns apart, so
    their zones overlap with r = 2 but not with r = 1.
    """
    lines = ["#" * width]
    lines.append("E" + "." * (width - 2) + "#")
    for row in range(2, 8):
        line = "#" + "." * (width - 2) + "#"
        if row == 3:
            line = line[:3] + "A" + line[4:7] + "A" + line[8:]
        lines.append(line)
    lines.append("#" + "." * (width - 3) + "P#")
    lines.append("#" * width)
    return "\n".join(lines)


def test_the_zone_check_uses_the_maps_radius():
    """
    Test that the zone check follows alarm_radius: on a 10-wide map (r = 1)
    alarms four columns apart are fine, and on a 13-wide map (r = 2, wider than
    alarm_radius_max_side) the same alarms' zones overlap.
    """
    assert len(parse_map(wide_map_with_alarms(10), **LIMITS).alarms) == 3

    with pytest.raises(ValueError, match="overlap"):
        parse_map(wide_map_with_alarms(13), **LIMITS)


def test_load_map_rejects_overlapping_zones(tmp_path):
    """
    Test Ethan's request: load_map itself rejects a map file whose zones
    overlap, instead of the file loading and failing later at reset.
    """
    path = tmp_path / "map.txt"
    path.write_text(with_hall_alarms((6, 8)))

    with pytest.raises(ValueError, match="overlap"):
        load_map(path, **LIMITS)


# The guard needs a spawn cell

# NO_SPAWN_MAP's painting is 8 steps from its entrance, so it needs this lower
# painting distance to load at all.
NO_SPAWN_LIMITS = dict(LIMITS, painting_min_distance=8)


def test_a_map_with_no_guard_spawn_cell_is_rejected():
    """
    Test that parse_map rejects the review's example map when no floor cell is
    guard_spawn_min_distance (8) steps from the entrance, and that the message
    names the config key to change.
    """
    limits = dict(NO_SPAWN_LIMITS, guard_spawn_min_distance=8)

    with pytest.raises(ValueError, match="guard_spawn_min_distance = 8"):
        parse_map("\n".join(NO_SPAWN_MAP), **limits)


@pytest.mark.parametrize("distance", [6, 7], ids=["two-cells", "one-cell"])
def test_a_map_with_a_guard_spawn_cell_loads(distance):
    """
    Test that the same map loads when D_min leaves it two spawn cells (6) or
    exactly one (7): any spawn cell is enough.
    """
    limits = dict(NO_SPAWN_LIMITS, guard_spawn_min_distance=distance)

    assert parse_map("\n".join(NO_SPAWN_MAP), **limits).painting == (1, 8)


def test_load_map_rejects_a_map_with_no_guard_spawn_cell(tmp_path):
    """
    Test Ethan's request: load_map itself rejects such a file, instead of the
    file loading and failing later when the guard spawns at reset.
    """
    path = tmp_path / "map.txt"
    path.write_text("\n".join(NO_SPAWN_MAP))
    limits = dict(NO_SPAWN_LIMITS, guard_spawn_min_distance=8)

    with pytest.raises(ValueError, match="no guard spawn cell"):
        load_map(path, **limits)
