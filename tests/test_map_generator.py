from collections import Counter
from dataclasses import replace
from itertools import combinations

import numpy as np
import pytest
from limits import GEN_KWARGS, LIMITS
from sample_map import MAP

from heist_env import map_generator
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

# The top of D_min's tunable range (4 to 8). The guard spawns on a floor cell at
# least D_min BFS steps from the entrance, so every map needs one.
LARGEST_GUARD_SPAWN_MIN_DISTANCE = 8


@pytest.fixture(scope="module")
def maps():
    """
    Fixture that generates one map per seed in SEEDS, once for the whole module.
    """
    return [generate_map(seed, **GEN_KWARGS) for seed in SEEDS]


def zones_of(grid_map, kwargs=GEN_KWARGS):
    """
    Return the zone of every alarm on a map, the painting's first.

    Parameters:
        grid_map: A generated map.
        kwargs: The generate_map arguments it was made with.

    Returns:
        A list of zones, in the order of grid_map.alarms.
    """
    radius = alarm_radius(
        grid_map.width,
        grid_map.height,
        small=kwargs["alarm_radius_small"],
        large=kwargs["alarm_radius_large"],
        max_side=kwargs["alarm_radius_max_side"],
    )
    return [alarm_zone(grid_map.grid, alarm, radius) for alarm in grid_map.alarms]


# Seed tests


def test_same_seed_gives_the_same_map():
    """
    Test that generating a map twice from the same seed gives equal maps, even
    when numpy's global random state changes in between.
    """
    for seed in range(20):
        a = generate_map(seed, **GEN_KWARGS)
        np.random.seed(seed + 1)
        b = generate_map(seed, **GEN_KWARGS)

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


def test_every_map_has_a_wall_ring_with_the_entrance_off_the_corners(maps):
    """
    Test that every border cell is wall except the entrance, and that the
    entrance is not a corner, so it always opens onto the interior.

    Parameters:
        maps: One generated map per seed.
    """
    for grid_map in maps:
        height, width = grid_map.grid.shape
        row, col = grid_map.entrance

        border = np.ones(grid_map.grid.shape, dtype=bool)
        border[1:-1, 1:-1] = False
        border[row, col] = False

        assert np.all(grid_map.grid[border] == Tile.WALL)
        assert (row, col) not in {
            (0, 0),
            (0, width - 1),
            (height - 1, 0),
            (height - 1, width - 1),
        }


def test_entrances_appear_on_every_side(maps):
    """
    Test that the entrance shows up on the top, bottom, left and right borders
    across the seeds.

    Parameters:
        maps: One generated map per seed.
    """
    sides = set()

    for grid_map in maps:
        height, width = grid_map.grid.shape
        row, col = grid_map.entrance
        sides.add(
            {0: "top", height - 1: "bottom"}.get(row)
            or {0: "left", width - 1: "right"}[col]
        )

    assert sides == {"top", "bottom", "left", "right"}


def test_interior_walls_stay_within_max_wall_density(maps):
    """
    Test that the share of interior cells that are wall never goes above
    max_wall_density, and that some maps do get interior walls.

    Parameters:
        maps: One generated map per seed.
    """
    shares = [np.mean(grid_map.grid[1:-1, 1:-1] == Tile.WALL) for grid_map in maps]

    assert max(shares) <= GEN_KWARGS["max_wall_density"]
    assert max(shares) > 0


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


def test_every_floor_cell_is_reachable(maps):
    """
    Test that every floor cell on every map can be reached from the entrance,
    so the patrolling guard can cover all of them.

    Parameters:
        maps: One generated map per seed.
    """
    for grid_map in maps:
        distances = bfs_distances(grid_map.grid, grid_map.entrance)
        assert not np.any((grid_map.grid == Tile.FLOOR) & (distances < 0))


def test_all_floor_reachable_flags_a_cut_off_cell():
    """
    Test that _all_floor_reachable is False when one floor cell is unreachable
    and True when only a wall is.
    """
    grid = np.full((2, 2), Tile.FLOOR, dtype=np.int8)
    distances = np.array([[0, 1], [1, -1]])

    assert not map_generator._all_floor_reachable(grid, distances)

    grid[1, 1] = Tile.WALL
    assert map_generator._all_floor_reachable(grid, distances)


# The config value and the top of the range the tunable-range test uses. A 10x10
# map has the least room, so it is the hardest size to meet the distance on.
@pytest.mark.parametrize("painting_min_distance", [10, 14])
def test_painting_rule_holds_on_the_smallest_maps(painting_min_distance):
    """
    Test that on 10x10 maps the painting sits on a reachable cell at least
    painting_min_distance BFS steps from the entrance, for every seed.

    Parameters:
        painting_min_distance: Minimum BFS steps from the entrance to the painting.
    """
    kwargs = dict(
        GEN_KWARGS,
        painting_min_distance=painting_min_distance,
        min_map_size=(MIN_WIDTH, MIN_HEIGHT),
        max_map_size=(MIN_WIDTH, MIN_HEIGHT),
    )

    for seed in range(300):
        grid_map = generate_map(seed, **kwargs)
        distance = bfs_distances(grid_map.grid, grid_map.entrance)[grid_map.painting]

        assert grid_map.grid.shape == (MIN_HEIGHT, MIN_WIDTH)
        assert grid_map.grid[grid_map.painting] == Tile.PAINTING
        assert distance >= painting_min_distance


# A 3x4 grid for _place_painting, with hand-set BFS distances: -1 is unreachable.
# (0, 3) is a wall with a large distance, so only the floor check keeps it out.
PLACE_GRID = np.array(
    [[Tile.FLOOR, Tile.FLOOR, Tile.FLOOR, Tile.WALL]] + [[Tile.FLOOR] * 4] * 2,
    dtype=np.int8,
)
PLACE_DISTANCES = np.array(
    [
        [0, 1, 2, 99],
        [5, 9, 10, -1],
        [-1, 10, 11, 12],
    ]
)
PLACE_MIN_DISTANCE = 10
FAR_FLOOR_CELLS = {(1, 2), (2, 1), (2, 2), (2, 3)}


def test_place_painting_picks_only_far_reachable_floor():
    """
    Test that _place_painting only picks floor cells at least
    painting_min_distance steps away, never an unreachable or wall cell, that
    every such cell can be picked, and that it writes PAINTING on its pick.
    """
    picks = set()

    for seed in range(200):
        grid = PLACE_GRID.copy()
        painting = map_generator._place_painting(
            np.random.default_rng(seed), grid, PLACE_DISTANCES, PLACE_MIN_DISTANCE
        )

        assert painting in FAR_FLOOR_CELLS
        assert grid[painting] == Tile.PAINTING
        assert np.count_nonzero(grid == Tile.PAINTING) == 1
        picks.add(painting)

    assert picks == FAR_FLOOR_CELLS


def test_place_painting_returns_none_when_no_cell_is_far_enough():
    """
    Test that _place_painting returns None and leaves the grid unchanged when no
    floor cell is far enough, so generate_map draws a new map.
    """
    grid = PLACE_GRID.copy()
    painting = map_generator._place_painting(
        np.random.default_rng(0), grid, PLACE_DISTANCES, 13
    )

    assert painting is None
    assert np.array_equal(grid, PLACE_GRID)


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


def test_hall_alarm_counts_are_close_to_even(maps):
    """
    Test that each hall-alarm count from 0 to N_max shows up in at least 3/4 of
    its even share of the seeds, so maps with more alarms are not rarer. Throwing
    away whole maps whose zones overlap would make them rarer.

    Parameters:
        maps: One generated map per seed.
    """
    n_counts = GEN_KWARGS["n_max_hall_alarms"] + 1
    counts = Counter(len(grid_map.alarms) - 1 for grid_map in maps)

    for count in range(n_counts):
        assert counts[count] >= 0.75 * len(maps) / n_counts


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
        for zone_a, zone_b in combinations(zones_of(grid_map), 2):
            assert not zone_a & zone_b


def test_no_zone_covers_the_entrance(maps):
    """
    Test that the entrance is outside every alarm zone on every map, so the
    agents never start inside one.

    Parameters:
        maps: One generated map per seed.
    """
    for grid_map in maps:
        assert all(grid_map.entrance not in zone for zone in zones_of(grid_map))


def test_every_map_has_a_guard_spawn_cell(maps):
    """
    Test that every map has a floor cell at least D_min BFS steps from the
    entrance, for the top of D_min's tunable range, so the guard can spawn.

    Parameters:
        maps: One generated map per seed.
    """
    for grid_map in maps:
        from_entrance = bfs_distances(grid_map.grid, grid_map.entrance)
        spawn_cells = (grid_map.grid == Tile.FLOOR) & (
            from_entrance >= LARGEST_GUARD_SPAWN_MIN_DISTANCE
        )

        assert np.any(spawn_cells)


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


def test_placement_never_needs_the_safety_net(monkeypatch):
    """
    Test that the placement steps alone make valid maps: _validate_map never
    rejects one. generate_map retries on a rejection, so without this test a
    placement bug would only make generation slower, and every rule test above
    would still pass.

    Parameters:
        monkeypatch: pytest's monkeypatch fixture.
    """
    validate = map_generator._validate_map
    rejected = []

    def counting_validate(grid, **kwargs):
        try:
            return validate(grid, **kwargs)
        except ValueError as error:
            rejected.append(error)
            raise

    monkeypatch.setattr(map_generator, "_validate_map", counting_validate)

    for seed in SEEDS:
        generate_map(seed, **GEN_KWARGS)

    assert rejected == []


# Tunable range tests

# Each end of a tunable range, one key at a time: N_max is 0 to 3,
# max_wall_density is 0.0 to 0.5, and painting_min_distance moves in steps of 1.
TUNABLE_OVERRIDES = [
    dict(n_max_hall_alarms=0),
    dict(n_max_hall_alarms=3),
    dict(max_wall_density=0.0),
    dict(max_wall_density=0.5),
    dict(painting_min_distance=14),
]


@pytest.mark.parametrize("overrides", TUNABLE_OVERRIDES)
def test_generator_works_across_the_tunable_ranges(overrides):
    """
    Test that the generator makes valid maps at each end of the tunable ranges.

    Parameters:
        overrides: The generate_map arguments that differ from GEN_KWARGS.
    """
    kwargs = dict(GEN_KWARGS, **overrides)
    limits = {key: kwargs[key] for key in LIMITS}

    for seed in range(200):
        grid_map = generate_map(seed, **kwargs)
        interior = grid_map.grid[1:-1, 1:-1]

        assert parse_map(map_to_text(grid_map.grid), **limits) == grid_map
        assert len(grid_map.alarms) - 1 <= kwargs["n_max_hall_alarms"]
        assert np.mean(interior == Tile.WALL) <= kwargs["max_wall_density"]

        for zone_a, zone_b in combinations(zones_of(grid_map, kwargs), 2):
            assert not zone_a & zone_b


# Failure tests


@pytest.mark.parametrize("max_wall_density", [-0.1, 1.0])
def test_bad_wall_density_raises(max_wall_density):
    """
    Test that a max_wall_density outside [0, 1) raises ValueError naming the
    key, instead of failing inside numpy.

    Parameters:
        max_wall_density: An invalid value.
    """
    kwargs = dict(GEN_KWARGS, max_wall_density=max_wall_density)

    with pytest.raises(ValueError, match="max_wall_density"):
        generate_map(0, **kwargs)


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
