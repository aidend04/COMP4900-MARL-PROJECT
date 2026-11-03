from collections import Counter

import numpy as np
import pytest
from limits import GEN_KWARGS, LIMITS
from sample_map import MAP, NO_SPAWN_MAP

from heist_env.grid_map import bfs_distances, parse_map
from heist_env.guard import guard_spawn_cells, spawn_guard
from heist_env.map_generator import generate_map
from heist_env.tiles import Tile

# D_min from the config, through the shared test values.
D_MIN = GEN_KWARGS["guard_spawn_min_distance"]

# The ends of D_min's tunable range (4 to 8) and the config value.
D_MIN_RANGE = [4, D_MIN, 8]

F, W, E, P, A = Tile.FLOOR, Tile.WALL, Tile.ENTRANCE_EXIT, Tile.PAINTING, Tile.ALARM

# A 3x5 grid for guard_spawn_cells, with hand-set BFS distances: -1 is
# unreachable. Every non-floor tile has a large distance, so only the floor
# check keeps it out. (1, 0) is one step short of SPAWN_MIN_DISTANCE, and
# (1, 1) and (2, 0) are exactly on it.
SPAWN_GRID = np.array(
    [
        [E, F, F, F, W],
        [F, F, A, F, F],
        [F, P, F, F, F],
    ],
    dtype=np.int8,
)
SPAWN_DISTANCES = np.array(
    [
        [0, 1, 2, 3, 99],
        [5, 6, 7, 8, 9],
        [6, 7, 8, -1, 10],
    ]
)
SPAWN_MIN_DISTANCE = 6
SPAWN_CELLS = [(1, 1), (1, 3), (1, 4), (2, 0), (2, 2), (2, 4)]


def sample_map():
    """
    Return the shared sample map, parsed with the config's limits.
    """
    return parse_map("\n".join(MAP), **LIMITS)


def far_floor(grid_map, guard_spawn_min_distance):
    """
    Return the set of floor cells at least guard_spawn_min_distance BFS steps
    from the entrance, worked out here without guard_spawn_cells, so the tests
    do not check the code against itself.

    Parameters:
        grid_map: The map.
        guard_spawn_min_distance: D_min.

    Returns:
        A set of (row, col).
    """
    from_entrance = bfs_distances(grid_map.grid, grid_map.entrance)
    return {
        (row, col)
        for row in range(grid_map.height)
        for col in range(grid_map.width)
        if grid_map.grid[row, col] == Tile.FLOOR
        and from_entrance[row, col] >= guard_spawn_min_distance
    }


# guard_spawn_cells tests


def test_spawn_cells_are_far_reachable_floor_only():
    """
    Test that guard_spawn_cells returns exactly the floor cells at least D_min
    steps away, in row-major order: no wall, entrance, painting, alarm or
    unreachable cell, and the cells exactly D_min away are included.
    """
    cells = guard_spawn_cells(SPAWN_GRID, SPAWN_DISTANCES, SPAWN_MIN_DISTANCE)

    assert cells.shape == (len(SPAWN_CELLS), 2)
    assert [tuple(map(int, cell)) for cell in cells] == SPAWN_CELLS


def test_spawn_cells_drop_the_cells_one_step_short():
    """
    Test that raising D_min by one drops the cells that were exactly D_min away.
    """
    cells = guard_spawn_cells(SPAWN_GRID, SPAWN_DISTANCES, SPAWN_MIN_DISTANCE + 1)
    expected = [cell for cell in SPAWN_CELLS if cell not in {(1, 1), (2, 0)}]

    assert [tuple(map(int, cell)) for cell in cells] == expected


def test_spawn_cells_empty_has_shape_0_by_2():
    """
    Test that guard_spawn_cells returns an empty (0, 2) array when no floor cell
    is far enough, so len() is 0 and callers can still index it by column.
    """
    cells = guard_spawn_cells(SPAWN_GRID, SPAWN_DISTANCES, 11)

    assert cells.shape == (0, 2)


def test_spawn_cells_leave_their_inputs_unchanged():
    """
    Test that guard_spawn_cells does not change the grid or the distances.
    """
    grid, distances = SPAWN_GRID.copy(), SPAWN_DISTANCES.copy()
    guard_spawn_cells(grid, distances, SPAWN_MIN_DISTANCE)

    assert np.array_equal(grid, SPAWN_GRID)
    assert np.array_equal(distances, SPAWN_DISTANCES)


@pytest.mark.parametrize("guard_spawn_min_distance", D_MIN_RANGE)
def test_spawn_cells_on_the_sample_map(guard_spawn_min_distance):
    """
    Test that on the sample map guard_spawn_cells gives the same cells as
    far_floor, across D_min's tunable range.

    Parameters:
        guard_spawn_min_distance: D_min.
    """
    grid_map = sample_map()
    from_entrance = bfs_distances(grid_map.grid, grid_map.entrance)
    cells = guard_spawn_cells(grid_map.grid, from_entrance, guard_spawn_min_distance)

    assert {tuple(map(int, cell)) for cell in cells} == far_floor(
        grid_map, guard_spawn_min_distance
    )


# spawn_guard tests


@pytest.mark.parametrize("guard_spawn_min_distance", D_MIN_RANGE)
def test_baseline_guard_spawns_on_its_fixed_start(baseline, guard_spawn_min_distance):
    """
    Test that on the baseline map the guard always starts on guard_start, for any
    seed and any D_min, and that spawn_guard leaves the rng untouched there.

    Parameters:
        baseline: The baseline GridMap object.
        guard_spawn_min_distance: D_min.
    """
    for seed in range(20):
        rng = np.random.default_rng(seed)
        state = rng.bit_generator.state

        assert spawn_guard(rng, baseline, guard_spawn_min_distance) == (1, 8)
        assert rng.bit_generator.state == state


def test_random_spawn_is_a_far_floor_cell():
    """
    Test that on a map with no fixed start the guard spawns on a floor cell at
    least D_min steps from the entrance, as a tuple of Python ints.
    """
    grid_map = sample_map()
    allowed = far_floor(grid_map, D_MIN)

    for seed in range(200):
        spawn = spawn_guard(np.random.default_rng(seed), grid_map, D_MIN)

        assert isinstance(spawn, tuple)
        assert all(type(value) is int for value in spawn)
        assert spawn in allowed


def test_random_spawn_covers_every_spawn_cell_evenly():
    """
    Test that every spawn cell gets picked, each at least 3/4 of its even share,
    so the spawn is uniform over the cells and not stuck on the first one. D_min
    13 leaves 5 cells on the sample map; one rng draws 1,000 spawns, as one
    environment would over 1,000 episodes.
    """
    grid_map = sample_map()
    allowed = far_floor(grid_map, 13)
    rng = np.random.default_rng(0)

    counts = Counter(spawn_guard(rng, grid_map, 13) for _ in range(1000))

    assert set(counts) == allowed
    assert all(count >= 0.75 * 1000 / len(allowed) for count in counts.values())


def test_same_seed_gives_the_same_spawn():
    """
    Test that the same seed gives the same spawn on the same map, even when
    numpy's global random state changes in between.
    """
    for seed in range(20):
        grid_map = generate_map(seed, **GEN_KWARGS)
        a = spawn_guard(np.random.default_rng(seed), grid_map, D_MIN)
        np.random.seed(seed + 1)
        b = spawn_guard(np.random.default_rng(seed), grid_map, D_MIN)

        assert a == b


@pytest.mark.parametrize("guard_spawn_min_distance", D_MIN_RANGE)
def test_guard_spawns_on_every_generated_map(guard_spawn_min_distance):
    """
    Test that the guard can spawn on every generated map, on a far floor cell,
    when the generator and the spawn use the same D_min, across its tunable
    range.

    Parameters:
        guard_spawn_min_distance: D_min.
    """
    kwargs = dict(GEN_KWARGS, guard_spawn_min_distance=guard_spawn_min_distance)

    for seed in range(200):
        grid_map = generate_map(seed, **kwargs)
        spawn = spawn_guard(
            np.random.default_rng(seed), grid_map, guard_spawn_min_distance
        )

        assert spawn in far_floor(grid_map, guard_spawn_min_distance)


def test_no_spawn_cell_raises():
    """
    Test that spawn_guard raises ValueError naming the key on the review's
    example map, where no floor cell is 8 steps from the entrance, instead of
    failing inside numpy. A hand-made evaluation map could be like this.
    """
    grid_map = parse_map(
        "\n".join(NO_SPAWN_MAP), **dict(LIMITS, painting_min_distance=8)
    )

    with pytest.raises(ValueError, match="guard_spawn_min_distance"):
        spawn_guard(np.random.default_rng(0), grid_map, 8)
