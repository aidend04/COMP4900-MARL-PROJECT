from collections import Counter

import numpy as np
import pytest
from limits import GEN_KWARGS, LIMITS
from sample_map import MAP, NO_SPAWN_MAP

from heist_env.grid_map import bfs_distances, parse_map
from heist_env.guard import (
    guard_spawn_cells,
    patrol_step,
    spawn_guard,
    walkable_neighbours,
)
from heist_env.map_generator import generate_map
from heist_env.tiles import Tile, is_walkable

# D_min from the config, through the shared test values.
D_MIN = GEN_KWARGS["guard_spawn_min_distance"]

# The ends of D_min's tunable range (4 to 8) and the config value.
D_MIN_RANGE = [4, D_MIN, 8]

F, W, E, P, A = Tile.FLOOR, Tile.WALL, Tile.ENTRANCE_EXIT, Tile.PAINTING, Tile.ALARM
X = Tile.PADDING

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


# Patrol tests

# Steps a patrol test walks before it gives up on covering the map. Over 500
# generated maps at the config values, a walk from the spawn cell covered every
# floor cell in at most 6,014 steps (median 1,292); the baseline and sample maps
# took at most about 1,800. The tests use fixed seeds, so they cannot flake.
PATROL_STEPS = 20_000

# An open 3x3 of floor with no wall ring, so the corners and edges have
# neighbours off the grid.
OPEN_GRID = np.full((3, 3), F, dtype=np.int8)

# Every walkable type round (1, 1): the entrance above, floor below, a hall alarm
# to the left and the painting to the right. (1, 3) has a wall above, padding
# below and a wall to the right, so its only way out is the painting.
MIXED_GRID = np.array(
    [
        [W, E, W, W, W],
        [A, F, P, F, W],
        [W, F, W, X, W],
    ],
    dtype=np.int8,
)


def boxed_in_grid():
    """
    Return a 3x3 grid of walls with one floor cell in the middle.
    """
    grid = np.full((3, 3), W, dtype=np.int8)
    grid[1, 1] = F
    return grid


def is_step(grid, a, b):
    """
    Return whether b is one cell up, down, left or right of a and can be stood
    on, worked out here without walkable_neighbours.

    Parameters:
        grid: 2D array of Tile values.
        a: (row, col) before the step.
        b: (row, col) after the step.

    Returns:
        True for a legal one-cell patrol step.
    """
    height, width = grid.shape
    return (
        abs(a[0] - b[0]) + abs(a[1] - b[1]) == 1
        and 0 <= b[0] < height
        and 0 <= b[1] < width
        and is_walkable(grid[b])
    )


def walk(rng, grid, start, steps):
    """
    Return the cells a patrolling guard stands on, start first, over steps calls
    to patrol_step.

    Parameters:
        rng: The random number generator.
        grid: 2D array of Tile values.
        start: (row, col) of the first cell.
        steps: How many steps to take.

    Returns:
        A list of steps + 1 cells.
    """
    cells = [start]
    for _ in range(steps):
        cells.append(patrol_step(rng, grid, cells[-1]))
    return cells


def steps_to_cover(rng, grid_map, start):
    """
    Return how many patrol steps from start it takes to stand on every floor cell
    of the map, or None if PATROL_STEPS is not enough.

    Parameters:
        rng: The random number generator.
        grid_map: The map.
        start: (row, col) of the guard's first cell.

    Returns:
        The step count, or None.
    """
    floor = {tuple(map(int, cell)) for cell in np.argwhere(grid_map.grid == F)}
    seen, position = {start}, start

    for step in range(1, PATROL_STEPS + 1):
        position = patrol_step(rng, grid_map.grid, position)
        seen.add(position)
        if floor <= seen:
            return step
    return None


# walkable_neighbours tests


def test_neighbours_in_the_open_are_all_four_in_moves_order():
    """
    Test that a cell with floor on every side has four neighbours, in the order
    up, down, left, right, and no diagonals.
    """
    assert walkable_neighbours(OPEN_GRID, (1, 1)) == [(0, 1), (2, 1), (1, 0), (1, 2)]


@pytest.mark.parametrize(
    "position, expected",
    [
        ((0, 0), [(1, 0), (0, 1)]),
        ((0, 2), [(1, 2), (0, 1)]),
        ((2, 0), [(1, 0), (2, 1)]),
        ((2, 2), [(1, 2), (2, 1)]),
        ((0, 1), [(1, 1), (0, 0), (0, 2)]),
    ],
)
def test_neighbours_never_wrap_off_the_grid(position, expected):
    """
    Test that cells off the grid are left out at every corner and on an edge. A
    negative index does not raise in numpy, it wraps to the far side, which on
    this grid is floor, so a missing bounds check shows up here.

    Parameters:
        position: The cell to look around.
        expected: Its neighbours in MOVES order.
    """
    assert walkable_neighbours(OPEN_GRID, position) == expected


def test_neighbours_include_every_walkable_tile():
    """
    Test that the entrance, floor, a hall alarm and the painting all count as
    neighbours, not just floor.
    """
    assert walkable_neighbours(MIXED_GRID, (1, 1)) == [
        (0, 1),
        (2, 1),
        (1, 0),
        (1, 2),
    ]


def test_neighbours_skip_walls_and_padding():
    """
    Test that walls and padding are never neighbours: (1, 3) has a wall above,
    padding below and a wall to the right, so only the painting to its left is
    left.
    """
    assert walkable_neighbours(MIXED_GRID, (1, 3)) == [(1, 2)]


def test_neighbours_are_python_ints_and_leave_the_grid_unchanged():
    """
    Test that every neighbour is a tuple of Python ints, and that the grid is not
    changed.
    """
    grid = MIXED_GRID.copy()
    neighbours = walkable_neighbours(grid, (1, 1))

    assert all(isinstance(cell, tuple) for cell in neighbours)
    assert all(type(value) is int for cell in neighbours for value in cell)
    assert np.array_equal(grid, MIXED_GRID)


def test_numpy_int_position_still_gives_python_ints():
    """
    Test that a position made of numpy ints, such as a row of np.argwhere, still
    gives neighbours and a patrol step made of Python ints, so numpy ints never
    leak into the guard's position.
    """
    position = tuple(np.argwhere(OPEN_GRID == F)[4])
    neighbours = walkable_neighbours(OPEN_GRID, position)
    step = patrol_step(np.random.default_rng(0), OPEN_GRID, position)

    assert neighbours == [(0, 1), (2, 1), (1, 0), (1, 2)]
    assert all(type(value) is int for cell in neighbours for value in cell)
    assert all(type(value) is int for value in step)


def test_boxed_in_cell_has_no_neighbours():
    """
    Test that a cell walled in on every side has an empty list of neighbours.
    """
    assert walkable_neighbours(boxed_in_grid(), (1, 1)) == []


# patrol_step tests


def test_every_patrol_step_is_one_cell_to_a_walkable_neighbour(baseline):
    """
    Test that every step of a long walk moves exactly one cell up, down, left or
    right onto a walkable cell, never stays put and never moves diagonally, on
    the baseline, the sample map and 5 generated maps. Each cell is a tuple of
    Python ints.

    Parameters:
        baseline: The baseline GridMap object.
    """
    maps = [baseline, sample_map()]
    maps += [generate_map(seed, **GEN_KWARGS) for seed in range(5)]

    for seed, grid_map in enumerate(maps):
        rng = np.random.default_rng(seed)
        start = spawn_guard(rng, grid_map, D_MIN)
        cells = walk(rng, grid_map.grid, start, 2000)

        for a, b in zip(cells, cells[1:]):
            assert is_step(grid_map.grid, a, b), f"{a} -> {b} on map {seed}"
            assert isinstance(b, tuple)
            assert all(type(value) is int for value in b)


def test_dead_end_takes_its_only_way_out():
    """
    Test that a guard with one walkable neighbour always steps onto it.
    """
    for seed in range(20):
        assert patrol_step(np.random.default_rng(seed), MIXED_GRID, (1, 3)) == (1, 2)


def test_patrol_step_picks_each_neighbour_evenly():
    """
    Test that from a cell with four walkable neighbours each one gets at least
    3/4 of its even share over 4,000 steps from one rng, so the pick is uniform
    and not stuck on the first neighbour.
    """
    rng = np.random.default_rng(0)
    counts = Counter(patrol_step(rng, OPEN_GRID, (1, 1)) for _ in range(4000))

    assert set(counts) == {(0, 1), (2, 1), (1, 0), (1, 2)}
    assert all(count >= 0.75 * 4000 / 4 for count in counts.values())


def test_same_seed_gives_the_same_walk():
    """
    Test that the same seed replays the same 500-step walk, even when numpy's
    global random state changes in between, so patrol_step uses only its rng.
    """
    for seed in range(5):
        grid_map = generate_map(seed, **GEN_KWARGS)
        start = spawn_guard(np.random.default_rng(seed), grid_map, D_MIN)
        a = walk(np.random.default_rng(seed), grid_map.grid, start, 500)
        np.random.seed(seed + 1)
        b = walk(np.random.default_rng(seed), grid_map.grid, start, 500)

        assert a == b


def test_boxed_in_guard_raises():
    """
    Test that patrol_step raises ValueError instead of failing inside numpy when
    the guard has nowhere to go.
    """
    with pytest.raises(ValueError):
        patrol_step(np.random.default_rng(0), boxed_in_grid(), (1, 1))


def test_patrol_visits_every_floor_cell_on_the_fixed_maps(baseline):
    """
    Test the card's done-when line: over a long run the patrol visits every floor
    cell. From the guard's fixed start on the baseline and from a random spawn on
    the sample map, 20 seeds each, within PATROL_STEPS.

    Parameters:
        baseline: The baseline GridMap object.
    """
    for grid_map in [baseline, sample_map()]:
        for seed in range(20):
            rng = np.random.default_rng(seed)
            start = spawn_guard(rng, grid_map, D_MIN)

            assert steps_to_cover(rng, grid_map, start) is not None, seed


def test_patrol_visits_every_floor_cell_on_generated_maps():
    """
    Test the card's done-when line on random training maps: from its spawn cell
    the patrol visits every floor cell of 100 generated maps, at the config
    values, within PATROL_STEPS.
    """
    for seed in range(100):
        grid_map = generate_map(seed, **GEN_KWARGS)
        rng = np.random.default_rng(seed)
        start = spawn_guard(rng, grid_map, D_MIN)

        assert steps_to_cover(rng, grid_map, start) is not None, seed
