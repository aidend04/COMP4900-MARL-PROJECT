from dataclasses import replace
from itertools import combinations

import numpy as np
import pytest
from limits import GEN_KWARGS, LIMITS
from sample_map import MAP

from heist_env.alarms import alarm_radius, alarm_zone
from heist_env.grid_map import bfs_distances, map_to_text, parse_map
from heist_env.map_generator import generate_map
from heist_env.tiles import Tile

# The done-when for the card: 1,000 seeds give zero invalid maps.
SEEDS = range(1000)

(MIN_WIDTH, MIN_HEIGHT), (MAX_WIDTH, MAX_HEIGHT) = (
    GEN_KWARGS["min_map_size"],
    GEN_KWARGS["max_map_size"],
)


@pytest.fixture(scope="module")
def maps():
    """
    Fixture that generates one map per seed in SEEDS, once for the whole module.
    """
    return [generate_map(seed, **GEN_KWARGS) for seed in SEEDS]


# Seed tests


def test_same_seed_gives_the_same_map():
    """
    Test that generating a map twice from the same seed gives equal maps.
    """
    a, b = generate_map(7, **GEN_KWARGS), generate_map(7, **GEN_KWARGS)
    assert a == b
    assert hash(a) == hash(b)


def test_different_seeds_give_different_maps():
    """
    Test that different seeds do not all give the same map.
    """
    first_ten = {generate_map(seed, **GEN_KWARGS) for seed in range(10)}
    assert len(first_ten) > 1


# Map rule tests, over every seed


def test_every_map_is_within_the_size_limits(maps):
    """
    Test that every map is between min_map_size and max_map_size.

    Parameters:
        maps: One generated map per seed.
    """
    for grid_map in maps:
        height, width = grid_map.grid.shape
        assert MIN_WIDTH <= width <= MAX_WIDTH
        assert MIN_HEIGHT <= height <= MAX_HEIGHT


def test_every_size_appears(maps):
    """
    Test that every allowed width and height shows up across the seeds, so
    training sees every map size.

    Parameters:
        maps: One generated map per seed.
    """
    widths = {grid_map.grid.shape[1] for grid_map in maps}
    heights = {grid_map.grid.shape[0] for grid_map in maps}

    assert widths == set(range(MIN_WIDTH, MAX_WIDTH + 1))
    assert heights == set(range(MIN_HEIGHT, MAX_HEIGHT + 1))


def test_every_map_has_one_entrance_on_the_border(maps):
    """
    Test that every map has exactly one entrance, on the border, and that
    GridMap.entrance points at it.

    Parameters:
        maps: One generated map per seed.
    """
    for grid_map in maps:
        height, width = grid_map.grid.shape
        row, col = grid_map.entrance

        assert np.count_nonzero(grid_map.grid == Tile.ENTRANCE_EXIT) == 1
        assert grid_map.grid[row, col] == Tile.ENTRANCE_EXIT
        assert row in (0, height - 1) or col in (0, width - 1)


def test_every_painting_is_reachable_and_far_enough(maps):
    """
    Test that every map has one painting, reachable from the entrance and at
    least painting_min_distance BFS steps away.

    Parameters:
        maps: One generated map per seed.
    """
    for grid_map in maps:
        assert np.count_nonzero(grid_map.grid == Tile.PAINTING) == 1
        assert grid_map.grid[grid_map.painting] == Tile.PAINTING

        distance = bfs_distances(grid_map.grid, grid_map.entrance)[grid_map.painting]
        assert distance >= GEN_KWARGS["painting_min_distance"]


def test_every_map_has_0_to_n_max_hall_alarms(maps):
    """
    Test that every map has 0 to N_max hall alarms, with the painting's alarm
    first in the alarm list and the hall alarms on ALARM cells.

    Parameters:
        maps: One generated map per seed.
    """
    for grid_map in maps:
        hall_alarms = grid_map.alarms[1:]

        assert grid_map.alarms[0] == grid_map.painting
        assert 0 <= len(hall_alarms) <= GEN_KWARGS["n_max_hall_alarms"]
        assert len(hall_alarms) == np.count_nonzero(grid_map.grid == Tile.ALARM)
        assert all(grid_map.grid[alarm] == Tile.ALARM for alarm in hall_alarms)


def test_hall_alarm_counts_vary(maps):
    """
    Test that every hall-alarm count from 0 to N_max shows up across the seeds.

    Parameters:
        maps: One generated map per seed.
    """
    counts = {len(grid_map.alarms) - 1 for grid_map in maps}
    assert counts == set(range(GEN_KWARGS["n_max_hall_alarms"] + 1))


def test_every_hall_alarm_is_reachable(maps):
    """
    Test that the entrance can reach every hall alarm.

    Parameters:
        maps: One generated map per seed.
    """
    for grid_map in maps:
        from_entrance = bfs_distances(grid_map.grid, grid_map.entrance)
        assert all(from_entrance[alarm] >= 0 for alarm in grid_map.alarms[1:])


def test_no_two_alarm_zones_share_a_cell(maps):
    """
    Test that no two alarm zones on any map share a cell, the painting's alarm
    included.

    Parameters:
        maps: One generated map per seed.
    """
    for grid_map in maps:
        height, width = grid_map.grid.shape
        radius = alarm_radius(
            width,
            height,
            small=GEN_KWARGS["alarm_radius_small"],
            large=GEN_KWARGS["alarm_radius_large"],
            max_side=GEN_KWARGS["alarm_radius_max_side"],
        )
        zones = [alarm_zone(grid_map.grid, alarm, radius) for alarm in grid_map.alarms]

        for zone_a, zone_b in combinations(zones, 2):
            assert not zone_a & zone_b


def test_every_map_passes_the_loader(maps):
    """
    Test that every map, written as map-file text, loads with parse_map, so a
    generated map follows the same rules as a hand-made one.

    Parameters:
        maps: One generated map per seed.
    """
    for grid_map in maps:
        assert parse_map(map_to_text(grid_map.grid), **LIMITS) == grid_map


def test_every_map_spawns_the_guard_at_random(maps):
    """
    Test that no generated map has a fixed guard start. Only the baseline map
    has one.

    Parameters:
        maps: One generated map per seed.
    """
    assert all(grid_map.guard_start is None for grid_map in maps)


def test_every_grid_is_read_only(maps):
    """
    Test that a generated grid cannot be changed, like a loaded one.

    Parameters:
        maps: One generated map per seed.
    """
    with pytest.raises(ValueError):
        maps[0].grid[1, 1] = Tile.WALL


# Failure tests


def test_impossible_limits_raise():
    """
    Test that the generator gives up with RuntimeError when no map can meet the
    limits, instead of looping forever.
    """
    kwargs = dict(GEN_KWARGS, painting_min_distance=1000, map_generation_attempts=5)

    with pytest.raises(RuntimeError):
        generate_map(0, **kwargs)


# map_to_text tests


def test_map_to_text_round_trips_the_sample_map():
    """
    Test that writing a parsed map back to text gives the same text.
    """
    text = "\n".join(MAP)
    assert map_to_text(parse_map(text, **LIMITS).grid) == text


def test_map_to_text_round_trips_the_baseline(baseline):
    """
    Test that the baseline map, written to text and parsed again, gives the same
    map (without the guard start, which only load_baseline_map adds).

    Parameters:
        baseline: The baseline GridMap object.
    """
    parsed = parse_map(map_to_text(baseline.grid), **LIMITS)
    assert parsed == replace(baseline, guard_start=None)


def test_map_to_text_rejects_padding():
    """
    Test that map_to_text raises ValueError on a PADDING cell, which has no
    map character.
    """
    grid = np.full((10, 10), Tile.FLOOR, dtype=np.int8)
    grid[0, 0] = Tile.PADDING

    with pytest.raises(ValueError):
        map_to_text(grid)
