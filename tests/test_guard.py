from collections import Counter, deque

import numpy as np
import pytest
from limits import GEN_KWARGS, LIMITS, SEARCH_PACE, SIGHT_RADIUS
from sample_map import MAP, NO_SPAWN_MAP

from heist_env.agents import Agent
from heist_env.alarms import Alarms, alarm_radius
from heist_env.grid_map import bfs_distances, parse_map
from heist_env.guard import (
    Guard,
    caught_agents,
    guard_sight,
    guard_spawn_cells,
    patrol_step,
    search_path,
    search_step,
    spawn_guard,
    walkable_neighbours,
)
from heist_env.line_of_sight import has_line_of_sight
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


def walk(rng, grid, start, steps, move_probability=1.0):
    """
    Return the cells a patrolling guard stands on, start first, over steps calls
    to patrol_step.

    Parameters:
        rng: The random number generator.
        grid: 2D array of Tile values.
        start: (row, col) of the first cell.
        steps: How many steps to take.
        move_probability: Passed to every patrol_step.

    Returns:
        A list of steps + 1 cells.
    """
    cells = [start]
    for _ in range(steps):
        cells.append(patrol_step(rng, grid, cells[-1], move_probability))
    return cells


def steps_to_cover(rng, grid_map, start, move_probability=1.0):
    """
    Return how many patrol steps from start it takes to stand on every floor cell
    of the map, or None if PATROL_STEPS is not enough.

    Parameters:
        rng: The random number generator.
        grid_map: The map.
        start: (row, col) of the guard's first cell.
        move_probability: Passed to every patrol_step.

    Returns:
        The step count, or None.
    """
    floor = {tuple(map(int, cell)) for cell in np.argwhere(grid_map.grid == F)}
    seen, position = {start}, start

    for step in range(1, PATROL_STEPS + 1):
        position = patrol_step(rng, grid_map.grid, position, move_probability)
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


# Patrol move-probability tests

# Steps each move-probability count takes. At p = 0.5 the share of moves has a
# standard deviation of about 0.008 over this many steps, so MOVE_SHARE_TOLERANCE
# is about 6 of them. The tests use fixed seeds, so they cannot flake.
MOVE_SHARE_STEPS = 4000
MOVE_SHARE_TOLERANCE = 0.05


def old_walk(rng, grid, start, steps):
    """
    Return the cells of a patrol walk as the guard walked before
    move_probability existed, worked out here without patrol_step: one
    rng.integers pick among walkable_neighbours every step, and no other draw.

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
        neighbours = walkable_neighbours(grid, cells[-1])
        cells.append(neighbours[rng.integers(0, len(neighbours))])
    return cells


def test_move_probability_defaults_to_always_moving():
    """
    Test that patrol_step without move_probability always moves, so every
    caller from before the option keeps its old patrol.
    """
    rng = np.random.default_rng(0)
    cells = walk(rng, OPEN_GRID, (1, 1), 500)

    assert all(a != b for a, b in zip(cells, cells[1:]))


def test_move_probability_1_replays_the_old_walk(baseline):
    """
    Test that move_probability 1 gives the same walk as the old patrol and
    leaves rng in the same state afterwards, so no stay-or-move number is drawn
    and every later draw (the next episode's map included) is unchanged. Checked
    on the baseline and 5 generated maps.

    Parameters:
        baseline: The baseline GridMap object.
    """
    maps = [baseline] + [generate_map(seed, **GEN_KWARGS) for seed in range(5)]

    for seed, grid_map in enumerate(maps):
        start = spawn_guard(np.random.default_rng(seed), grid_map, D_MIN)
        new_rng, old_rng = np.random.default_rng(seed), np.random.default_rng(seed)

        new = walk(new_rng, grid_map.grid, start, 500, move_probability=1.0)
        old = old_walk(old_rng, grid_map.grid, start, 500)

        assert new == old, seed
        assert new_rng.random() == old_rng.random(), seed


def test_move_probability_0_always_stays():
    """
    Test that move_probability 0 keeps the guard on its cell for every one of
    MOVE_SHARE_STEPS steps, and that a numpy-int position still comes back as
    Python ints.
    """
    rng = np.random.default_rng(0)
    position = tuple(np.argwhere(OPEN_GRID == F)[4])

    for _ in range(MOVE_SHARE_STEPS):
        step = patrol_step(rng, OPEN_GRID, position, move_probability=0.0)
        assert step == (1, 1)
        assert isinstance(step, tuple)
        assert all(type(value) is int for value in step)


@pytest.mark.parametrize("move_probability", [0.1, 0.25, 0.5, 0.75, 0.9])
def test_share_of_moves_matches_move_probability(move_probability):
    """
    Test that the share of patrol steps that move is within
    MOVE_SHARE_TOLERANCE of move_probability over MOVE_SHARE_STEPS steps, so
    the weight points the right way (1 = move) and is not ignored.

    Parameters:
        move_probability: The chance of moving.
    """
    rng = np.random.default_rng(0)
    moves = sum(
        patrol_step(rng, OPEN_GRID, (1, 1), move_probability) != (1, 1)
        for _ in range(MOVE_SHARE_STEPS)
    )

    assert abs(moves / MOVE_SHARE_STEPS - move_probability) < MOVE_SHARE_TOLERANCE


def test_moves_still_pick_each_neighbour_evenly():
    """
    Test that at move_probability 0.5 the steps that do move still give each
    of the four neighbours at least 3/4 of its even share, so staying does not
    replace one particular neighbour.
    """
    rng = np.random.default_rng(0)
    counts = Counter(
        patrol_step(rng, OPEN_GRID, (1, 1), 0.5) for _ in range(MOVE_SHARE_STEPS)
    )
    moves = MOVE_SHARE_STEPS - counts.pop((1, 1))

    assert set(counts) == {(0, 1), (2, 1), (1, 0), (1, 2)}
    assert all(count >= 0.75 * moves / 4 for count in counts.values())


def test_every_step_stays_or_moves_one_cell(baseline):
    """
    Test that at move_probability 0.5 every step of a long walk either stays on
    its cell or moves one cell onto a walkable neighbour, on the baseline, the
    sample map and 5 generated maps, and that both happen.

    Parameters:
        baseline: The baseline GridMap object.
    """
    maps = [baseline, sample_map()]
    maps += [generate_map(seed, **GEN_KWARGS) for seed in range(5)]

    for seed, grid_map in enumerate(maps):
        rng = np.random.default_rng(seed)
        start = spawn_guard(rng, grid_map, D_MIN)
        cells = walk(rng, grid_map.grid, start, 2000, move_probability=0.5)
        pairs = list(zip(cells, cells[1:]))

        for a, b in pairs:
            assert a == b or is_step(grid_map.grid, a, b), f"{a} -> {b} on {seed}"
            assert all(type(value) is int for value in b)
        assert any(a == b for a, b in pairs), seed
        assert any(a != b for a, b in pairs), seed


def test_same_seed_gives_the_same_walk_with_stays():
    """
    Test that at move_probability 0.5 the same seed replays the same walk, even
    when numpy's global random state changes in between, so the stay-or-move
    draw also comes only from rng.
    """
    for seed in range(5):
        grid_map = generate_map(seed, **GEN_KWARGS)
        start = spawn_guard(np.random.default_rng(seed), grid_map, D_MIN)
        a = walk(np.random.default_rng(seed), grid_map.grid, start, 500, 0.5)
        np.random.seed(seed + 1)
        b = walk(np.random.default_rng(seed), grid_map.grid, start, 500, 0.5)

        assert a == b


@pytest.mark.parametrize("move_probability", [-0.1, 1.1, 2.0, float("nan")])
def test_move_probability_outside_0_to_1_raises(move_probability):
    """
    Test that a move_probability outside 0 to 1 raises ValueError, even on a
    cell with neighbours, instead of quietly always moving or always staying.
    NaN fails every comparison, so a check written as "p < 0 or p > 1" lets it
    through.

    Parameters:
        move_probability: A value outside the range.
    """
    with pytest.raises(ValueError):
        patrol_step(np.random.default_rng(0), OPEN_GRID, (1, 1), move_probability)


@pytest.mark.parametrize("move_probability", [0.0, 0.5, 1.0])
def test_boxed_in_guard_raises_whatever_the_move_probability(move_probability):
    """
    Test that a guard with no walkable neighbour still raises ValueError when it
    might stay, so a bad map is never hidden by a low move_probability.

    Parameters:
        move_probability: The chance of moving.
    """
    with pytest.raises(ValueError):
        patrol_step(np.random.default_rng(0), boxed_in_grid(), (1, 1), move_probability)


def test_patrol_with_stays_still_visits_every_floor_cell(baseline):
    """
    Test that at move_probability 0.5 the patrol still visits every floor cell
    of the baseline and the sample map within PATROL_STEPS, 10 seeds each.

    Parameters:
        baseline: The baseline GridMap object.
    """
    for grid_map in [baseline, sample_map()]:
        for seed in range(10):
            rng = np.random.default_rng(seed)
            start = spawn_guard(rng, grid_map, D_MIN)

            assert steps_to_cover(rng, grid_map, start, 0.5) is not None, seed


def test_guard_defaults_to_always_moving():
    """
    Test that a Guard built without patrol_move_probability stores 1, so every
    caller from before the option keeps its old patrol.
    """
    assert Guard((0, 0), SEARCH_PACE).patrol_move_probability == 1.0


def test_patrolling_guard_passes_its_move_probability_on():
    """
    Test that a patrolling Guard with patrol_move_probability 0 stays on its
    cell every step, and returns that cell as the one cell for the sight
    checks.
    """
    guard = Guard((1, 1), SEARCH_PACE, patrol_move_probability=0.0)
    rng = np.random.default_rng(0)

    for _ in range(100):
        assert guard.step(rng, OPEN_GRID) == [(1, 1)]
        assert guard.position == (1, 1)


def test_searching_guard_ignores_its_move_probability():
    """
    Test that a searching Guard with patrol_move_probability 0 still runs to
    its alarm at the search pace, cell for cell like one at 1.
    """
    stay = Guard((0, 0), SEARCH_PACE, patrol_move_probability=0.0)
    move = Guard((0, 0), SEARCH_PACE, patrol_move_probability=1.0)
    stay.hear([(0, 11)])
    move.hear([(0, 11)])

    while move.searching:
        assert stay.step(np.random.default_rng(0), CORRIDOR) == move.step(
            np.random.default_rng(0), CORRIDOR
        )
    assert stay.position == (0, 11)
    assert not stay.searching


# Search tests

# A 1x12 corridor of floor: a path along it is the cells in between, in order.
CORRIDOR = np.full((1, 12), F, dtype=np.int8)

# A wall down the middle of the top two rows, so the only shortest path from
# (0, 0) to (0, 2) goes down, along the bottom row and back up.
DETOUR_GRID = np.array(
    [
        [F, W, F],
        [F, W, F],
        [F, F, F],
    ],
    dtype=np.int8,
)
DETOUR_PATH = [(1, 0), (2, 0), (2, 1), (2, 2), (1, 2), (0, 2)]

# Two floor cells with a wall between them: neither can reach the other.
SPLIT_GRID = np.array([[F, W, F]], dtype=np.int8)

# Steps a whole search may take before the test gives up, so a search_step that
# never empties the queue fails instead of hanging.
SEARCH_STEP_LIMIT = 1_000


def run_search(grid, start, alarms, guard_search_pace=SEARCH_PACE):
    """
    Search from start until every alarm has been reached, calling search_step with
    the pace index it returns each time.

    Parameters:
        grid: 2D array of Tile values.
        start: (row, col) of the guard.
        alarms: Alarm positions to visit, oldest first.
        guard_search_pace: Cells per step, repeated in order.

    Returns:
        A list with one entry per step: the cells moved through that step.
    """
    queue, position, pace_index, steps = deque(alarms), start, 0, []

    while queue:
        assert len(steps) < SEARCH_STEP_LIMIT, "the search never ended"
        moved, pace_index = search_step(
            grid, position, queue, pace_index, guard_search_pace
        )
        steps.append(moved)
        if moved:
            position = moved[-1]

    assert pace_index == 0
    return steps


def expected_counts(total, guard_search_pace=SEARCH_PACE):
    """
    Return the cells moved on each step of a search that covers total cells,
    worked out here without search_step: the pace in order, with the last step
    cut short.

    Parameters:
        total: The cells to cover, the sum of the BFS distances.
        guard_search_pace: Cells per step, repeated in order.

    Returns:
        A list of cell counts, one per step.
    """
    counts, index = [], 0
    while total > 0:
        count = min(guard_search_pace[index % len(guard_search_pace)], total)
        counts.append(count)
        total -= count
        index += 1
    return counts


def test_search_path_along_a_corridor():
    """
    Test that the path along a corridor is every cell after start, in order,
    ending on the goal, in both directions.
    """
    assert search_path(CORRIDOR, (0, 2), (0, 6)) == [(0, 3), (0, 4), (0, 5), (0, 6)]
    assert search_path(CORRIDOR, (0, 6), (0, 2)) == [(0, 5), (0, 4), (0, 3), (0, 2)]


def test_search_path_to_its_own_cell_is_empty():
    """
    Test that a guard already on the goal gets an empty path.
    """
    assert search_path(CORRIDOR, (0, 4), (0, 4)) == []


def test_search_path_goes_round_walls():
    """
    Test that the path goes round a wall instead of through it.
    """
    assert search_path(DETOUR_GRID, (0, 0), (0, 2)) == DETOUR_PATH


@pytest.mark.parametrize(
    "start, goal, expected",
    [
        ((0, 0), (2, 2), [(1, 0), (2, 0), (2, 1), (2, 2)]),
        ((2, 2), (0, 0), [(1, 2), (0, 2), (0, 1), (0, 0)]),
        ((0, 2), (2, 0), [(1, 2), (2, 2), (2, 1), (2, 0)]),
    ],
)
def test_search_path_ties_go_to_moves_order(start, goal, expected):
    """
    Test that among the many shortest paths across an open grid, each step takes
    the first neighbour in MOVES order (up, down, left, right) that keeps the
    path shortest.

    Parameters:
        start: (row, col) of the guard.
        goal: (row, col) of the alarm.
        expected: The one path the tie rule allows.
    """
    assert search_path(OPEN_GRID, start, goal) == expected


@pytest.mark.parametrize(
    "goal, expected",
    [
        ((1, 0), [(1, 1), (1, 0)]),
        ((0, 1), [(1, 1), (0, 1)]),
        ((1, 3), [(1, 1), (1, 2), (1, 3)]),
    ],
)
def test_search_path_crosses_every_walkable_tile(goal, expected):
    """
    Test that the path can end on a hall alarm, the entrance or a cell past the
    painting, and walks across the painting on the way.

    Parameters:
        goal: (row, col) of the target.
        expected: The path from (2, 1).
    """
    assert search_path(MIXED_GRID, (2, 1), goal) == expected


def test_search_path_is_shortest_on_every_map(baseline):
    """
    Test the card's done-when line, "BFS shortest path to the alarm": from the
    guard's spawn cell to every alarm (the painting's included) on the baseline,
    the sample map and 50 generated maps, the path takes one legal step at a
    time, ends on the alarm and is exactly the BFS distance long.

    Parameters:
        baseline: The baseline GridMap object.
    """
    grid_maps = [baseline, sample_map()] + [
        generate_map(seed, **GEN_KWARGS) for seed in range(50)
    ]

    for index, grid_map in enumerate(grid_maps):
        start = spawn_guard(np.random.default_rng(index), grid_map, D_MIN)

        for alarm in grid_map.alarms:
            path = search_path(grid_map.grid, start, alarm)

            assert len(path) == bfs_distances(grid_map.grid, start)[alarm], index
            assert path[-1] == alarm
            assert all(
                is_step(grid_map.grid, a, b) for a, b in zip([start] + path, path)
            )


def test_unreachable_goal_raises():
    """
    Test that a goal behind a wall raises instead of looping forever.
    """
    with pytest.raises(ValueError):
        search_path(SPLIT_GRID, (0, 0), (0, 2))


@pytest.mark.parametrize("tile", [W, X])
def test_goal_that_is_not_walkable_raises(tile):
    """
    Test that a wall or padding goal next to the guard's corridor raises instead
    of looping forever: BFS from it gives it distance 0, but no walkable
    neighbour leads onto it.

    Parameters:
        tile: The goal's tile, wall or padding.
    """
    grid = np.array([[F, F, tile]], dtype=np.int8)

    with pytest.raises(ValueError):
        search_path(grid, (0, 0), (0, 2))


def test_search_path_gives_python_ints_and_leaves_the_grid_unchanged():
    """
    Test that a start held as numpy ints still gives a path of Python ints, and
    that the grid is not changed.
    """
    grid = DETOUR_GRID.copy()
    start = tuple(np.array([0, 0]))

    path = search_path(grid, start, (0, 2))

    assert path == DETOUR_PATH
    assert all(type(value) is int for cell in path for value in cell)
    assert np.array_equal(grid, DETOUR_GRID)


def test_search_moves_1_2_1_2_cells():
    """
    Test the card's done-when line, "moves 1, 2, 1, 2 cells on alternating
    steps": along a corridor to an alarm 11 cells away, the steps move
    1, 2, 1, 2, 1, 2, 1 cells and then the 1 cell left, through every cell in
    order.
    """
    steps = run_search(CORRIDOR, (0, 0), [(0, 11)])

    assert [len(moved) for moved in steps] == [1, 2, 1, 2, 1, 2, 1, 1]
    assert [cell for moved in steps for cell in moved] == [
        (0, col) for col in range(1, 12)
    ]


def test_search_step_returns_the_next_pace_index():
    """
    Test the pace index each step hands on: 1 after the first step, 0 after the
    second (wrapped round), and 0 once the queue is empty.
    """
    queue = deque([(0, 11)])

    assert search_step(CORRIDOR, (0, 0), queue, 0, SEARCH_PACE) == ([(0, 1)], 1)
    assert search_step(CORRIDOR, (0, 1), queue, 1, SEARCH_PACE) == (
        [(0, 2), (0, 3)],
        0,
    )
    assert search_step(CORRIDOR, (0, 10), queue, 1, SEARCH_PACE) == ([(0, 11)], 0)
    assert not queue


def test_search_step_stops_on_the_last_alarm():
    """
    Test that a 2-cell step whose first cell reaches the only queued alarm stops
    there, empties the queue and resets the pace.
    """
    queue = deque([(0, 1)])

    assert search_step(CORRIDOR, (0, 0), queue, 1, SEARCH_PACE) == ([(0, 1)], 0)
    assert not queue


def test_spare_cell_carries_on_to_the_next_alarm():
    """
    Test the decided rule for a 2-cell step that reaches a queued alarm on its
    first cell while another is queued: the second cell heads for the next
    alarm, and only the reached alarm leaves the queue.
    """
    queue = deque([(0, 1), (0, 5)])

    assert search_step(CORRIDOR, (0, 0), queue, 1, SEARCH_PACE) == (
        [(0, 1), (0, 2)],
        0,
    )
    assert queue == deque([(0, 5)])


def test_pace_carries_on_across_queued_alarms():
    """
    Test the card's done-when line, "the pace carries on across queued alarms":
    reaching the first of two alarms on a 1-cell step is followed by a 2-cell
    step, not a restart at 1.
    """
    steps = run_search(CORRIDOR, (0, 0), [(0, 1), (0, 8)])

    assert [len(moved) for moved in steps] == [1, 2, 1, 2, 1, 1]


def test_pace_restarts_at_1_after_every_alarm_is_reached():
    """
    Test the card's done-when line, "restarts at 1 only after every queued alarm
    has been reached": the last alarm is reached on a 1-cell step, where the
    pattern alone would hand on a 2-cell step, yet the next search starts with
    a 1-cell step.
    """
    queue = deque([(0, 1)])
    moved, pace_index = search_step(CORRIDOR, (0, 0), queue, 0, SEARCH_PACE)

    assert moved == [(0, 1)] and pace_index == 0 and not queue

    queue = deque([(0, 9)])
    moved, _ = search_step(CORRIDOR, (0, 1), queue, pace_index, SEARCH_PACE)

    assert moved == [(0, 2)]


def test_alarm_under_the_guard_is_reached_without_moving():
    """
    Test that an alarm on the guard's own cell is reached at once: it leaves the
    queue without spending a cell, and the step heads on to the next alarm.
    With nothing else queued, the guard does not move at all.
    """
    queue = deque([(0, 0), (0, 5)])

    assert search_step(CORRIDOR, (0, 0), queue, 0, SEARCH_PACE) == ([(0, 1)], 1)
    assert queue == deque([(0, 5)])

    queue = deque([(0, 4)])

    assert search_step(CORRIDOR, (0, 4), queue, 1, SEARCH_PACE) == ([], 0)
    assert not queue


def test_search_step_keeps_unreached_alarms_in_order():
    """
    Test that the guard heads for the oldest alarm even when a newer one is
    nearer and the other way, that only reached alarms leave the queue, from its
    front, and that the rest keep their order.
    """
    queue = deque([(0, 3), (0, 8), (0, 6)])

    moved, _ = search_step(CORRIDOR, (0, 5), queue, 1, SEARCH_PACE)

    assert moved == [(0, 4), (0, 3)]
    assert queue == deque([(0, 8), (0, 6)])


@pytest.mark.parametrize(
    "guard_search_pace, counts",
    [((1,), [1] * 7), ((3,), [3, 3, 1]), ((1, 2, 3), [1, 2, 3, 1])],
)
def test_search_follows_any_pace(guard_search_pace, counts):
    """
    Test that the pace comes from guard_search_pace, not from numbers in the
    code: other patterns, including a 3-long one that wraps round, give their
    own cell counts along a 7-cell corridor search.

    Parameters:
        guard_search_pace: Cells per step, repeated in order.
        counts: The cells moved on each step.
    """
    steps = run_search(CORRIDOR, (0, 0), [(0, 7)], guard_search_pace)

    assert [len(moved) for moved in steps] == counts


def test_empty_queue_raises():
    """
    Test that searching with nothing queued raises.
    """
    with pytest.raises(ValueError):
        search_step(CORRIDOR, (0, 0), deque(), 0, SEARCH_PACE)


def test_unreachable_alarm_raises():
    """
    Test that an alarm the guard cannot reach raises instead of looping forever.
    """
    with pytest.raises(ValueError):
        search_step(SPLIT_GRID, (0, 0), deque([(0, 2)]), 0, SEARCH_PACE)


def test_search_step_gives_python_ints_and_leaves_the_grid_unchanged():
    """
    Test that a position held as numpy ints still gives cells of Python ints,
    and that the grid is not changed.
    """
    grid = DETOUR_GRID.copy()
    position = tuple(np.array([0, 0]))

    moved, pace_index = search_step(grid, position, deque([(0, 2)]), 1, SEARCH_PACE)

    assert moved == DETOUR_PATH[:2] and pace_index == 0
    assert all(type(value) is int for cell in moved for value in cell)
    assert np.array_equal(grid, DETOUR_GRID)


def test_search_reaches_every_alarm_on_shortest_paths(baseline):
    """
    Test a whole search on real maps: from its spawn cell, the guard visits every
    alarm of the baseline, the sample map and 50 generated maps, queued in a
    random order. Every cell is one legal step on from the last, the guard
    reaches each alarm in queue order after exactly the BFS distances between
    them, and the steps follow the config's pace without a restart.

    Parameters:
        baseline: The baseline GridMap object.
    """
    grid_maps = [baseline, sample_map()] + [
        generate_map(seed, **GEN_KWARGS) for seed in range(50)
    ]

    for index, grid_map in enumerate(grid_maps):
        rng = np.random.default_rng(index)
        start = spawn_guard(rng, grid_map, D_MIN)
        alarms = [grid_map.alarms[i] for i in rng.permutation(len(grid_map.alarms))]

        steps = run_search(grid_map.grid, start, alarms)
        cells = [cell for moved in steps for cell in moved]

        # Cells walked by the time each alarm is reached, if every leg is a
        # shortest path in queue order
        stops = [start] + alarms
        legs = [bfs_distances(grid_map.grid, a)[b] for a, b in zip(stops, stops[1:])]
        reached_at = np.cumsum(legs)

        assert all(is_step(grid_map.grid, a, b) for a, b in zip([start] + cells, cells))
        assert [cells[n - 1] for n in reached_at] == alarms, index
        assert len(cells) == reached_at[-1]
        assert [len(moved) for moved in steps] == expected_counts(len(cells)), index


# Queue tests

# Steps the queue test on real maps runs per map, setting alarms off at random.
QUEUE_TEST_STEPS = 300


def finish_search(rng, grid, guard):
    """
    Step the guard until its queue is empty, with no new alerts.

    Parameters:
        rng: The random number generator.
        grid: 2D array of Tile values.
        guard: The Guard, searching or not.

    Returns:
        A list with one entry per step: the cells moved through that step.
    """
    steps = []
    while guard.searching:
        assert len(steps) < SEARCH_STEP_LIMIT, "the search never ended"
        steps.append(guard.step(rng, grid))
    return steps


def test_new_guard_patrols_with_an_empty_queue():
    """
    Test that a new guard stands on its start, as Python ints, with an empty
    queue, at the start of the pace, and patrolling.
    """
    guard = Guard(np.array([2, 3]), list(SEARCH_PACE))

    assert guard.position == (2, 3)
    assert all(type(value) is int for value in guard.position)
    assert guard.queue == deque()
    assert guard.pace_index == 0
    assert guard.guard_search_pace == SEARCH_PACE
    assert not guard.searching


def test_hear_queues_alerts_oldest_first():
    """
    Test that alerts join the back of the queue in the order they went off,
    across steps, and that a queued alarm starts the search.
    """
    guard = Guard((0, 0), SEARCH_PACE)

    guard.hear([(0, 3), (0, 8)])
    guard.hear([(0, 1)])

    assert guard.queue == deque([(0, 3), (0, 8), (0, 1)])
    assert guard.searching


def test_hear_nothing_leaves_the_guard_patrolling():
    """
    Test that a step with no alerts queues nothing.
    """
    guard = Guard((0, 0), SEARCH_PACE)

    guard.hear([])

    assert guard.queue == deque()
    assert not guard.searching


def test_hear_skips_an_alarm_already_queued():
    """
    Test that a second alert from an alarm still in the queue is not queued
    again, and the alarm keeps its first place.
    """
    guard = Guard((0, 0), SEARCH_PACE)

    guard.hear([(0, 3), (0, 8)])
    guard.hear([(0, 8), (0, 1), (0, 3)])

    assert guard.queue == deque([(0, 3), (0, 8), (0, 1)])


def test_hear_skips_a_repeat_within_one_call():
    """
    Test that the same alarm twice in one step's alerts is queued once.
    """
    guard = Guard((0, 0), SEARCH_PACE)

    guard.hear([(0, 3), (0, 3)])

    assert guard.queue == deque([(0, 3)])


def test_hear_matches_numpy_positions_to_queued_ones():
    """
    Test that a numpy position is stored as Python ints, so it matches the same
    alarm given as a tuple and is not queued twice.
    """
    guard = Guard((0, 0), SEARCH_PACE)

    guard.hear([np.array([0, 3])])
    guard.hear([(0, 3), (np.int64(0), np.int64(3))])

    assert guard.queue == deque([(0, 3)])
    assert all(type(value) is int for value in guard.queue[0])


def test_alarms_are_visited_oldest_first():
    """
    Test the card's first rule on a corridor. The guard at (0, 5) hears (0, 3),
    then (0, 8), then (0, 6), one alert per step. It goes to (0, 3) first, then
    to (0, 8), walking past (0, 6) without stopping, and only then back to
    (0, 6). Heading for the newest alarm, or the nearest, would reach (0, 6)
    sooner. The pace carries on throughout: 1, 2, 1, 2, 1, 2 cells.
    """
    rng = np.random.default_rng(0)
    guard = Guard((0, 5), SEARCH_PACE)
    steps = []

    for alert in [(0, 3), (0, 8), (0, 6)]:
        guard.hear([alert])
        steps.append(guard.step(rng, CORRIDOR))
    steps += finish_search(rng, CORRIDOR, guard)

    assert steps == [
        [(0, 4)],
        [(0, 3), (0, 4)],
        [(0, 5)],
        [(0, 6), (0, 7)],
        [(0, 8)],
        [(0, 7), (0, 6)],
    ]
    assert guard.position == (0, 6)


def test_alert_while_patrolling_starts_the_search_that_step():
    """
    Test that the guard heads for an alarm on the same step it hears it, along
    search_path rather than at random.
    """
    rng = np.random.default_rng(0)
    guard = Guard((0, 5), SEARCH_PACE)

    guard.hear([(0, 9)])

    assert guard.step(rng, CORRIDOR) == [(0, 6)]
    assert guard.step(rng, CORRIDOR) == [(0, 7), (0, 8)]
    assert guard.position == (0, 8)


def test_search_stops_on_the_last_alarm():
    """
    Test that a 2-cell step that reaches the last queued alarm on its first cell
    stops there: the spare cell is not spent patrolling, and the pace restarts.
    """
    rng = np.random.default_rng(0)
    guard = Guard((0, 0), SEARCH_PACE)

    guard.hear([(0, 2)])

    assert guard.step(rng, CORRIDOR) == [(0, 1)]
    assert guard.step(rng, CORRIDOR) == [(0, 2)]
    assert guard.position == (0, 2)
    assert not guard.searching
    assert guard.pace_index == 0


@pytest.mark.parametrize("seed", range(5))
def test_guard_returns_to_patrol_from_the_last_alarm(seed):
    """
    Test the card's second rule on the sample map: after reaching its only
    alarm, the guard patrols from that cell. Its next steps are the same as
    patrol_step from the alarm with the same seed.

    Parameters:
        seed: The seed for the guard's rng and the twin rng.
    """
    grid_map = sample_map()
    alarm = grid_map.alarms[-1]
    start = spawn_guard(np.random.default_rng(seed), grid_map, D_MIN)
    guard = Guard(start, SEARCH_PACE)

    guard.hear([alarm])
    rng = np.random.default_rng(seed)
    finish_search(rng, grid_map.grid, guard)

    assert guard.position == alarm

    twin = np.random.default_rng(seed)
    expected = walk(twin, grid_map.grid, alarm, 20)[1:]
    cells = [guard.step(rng, grid_map.grid) for _ in range(20)]

    assert cells == [[cell] for cell in expected]
    assert guard.position == expected[-1]
    assert not guard.searching


def test_patrolling_guard_takes_one_patrol_step(baseline):
    """
    Test that with an empty queue every step is one patrol_step: one cell, the
    same cell a twin rng gives, and the guard's position follows it.

    Parameters:
        baseline: The baseline GridMap object.
    """
    rng, twin = np.random.default_rng(3), np.random.default_rng(3)
    guard = Guard(baseline.guard_start, SEARCH_PACE)
    expected = walk(twin, baseline.grid, baseline.guard_start, 200)[1:]

    for cell in expected:
        assert guard.step(rng, baseline.grid) == [cell]
        assert guard.position == cell


def test_search_does_not_use_rng():
    """
    Test that a search replays the same way whatever the rng, and draws nothing
    from it, so the episode's other random draws are not shifted.
    """
    walks = []
    for seed in range(3):
        rng = np.random.default_rng(seed)
        before = rng.bit_generator.state
        guard = Guard((0, 0), SEARCH_PACE)
        guard.hear([(0, 7), (0, 2)])

        walks.append(finish_search(rng, CORRIDOR, guard))
        assert rng.bit_generator.state == before

    assert walks[0] == walks[1] == walks[2]


def test_alarm_under_a_patrolling_guard_is_reached_without_moving():
    """
    Test that an alarm going off under a patrolling guard is reached at once:
    the guard does not move that step, and patrols again on the next.
    """
    rng = np.random.default_rng(0)
    guard = Guard((0, 4), SEARCH_PACE)

    guard.hear([(0, 4)])

    assert guard.step(rng, CORRIDOR) == []
    assert guard.position == (0, 4)
    assert not guard.searching
    assert guard.pace_index == 0
    assert guard.step(rng, CORRIDOR) in ([(0, 3)], [(0, 5)])


def test_reached_alarm_is_queued_again_on_a_new_alert():
    """
    Test that once an alarm has been reached, a new alert from it is queued
    again, at the back.
    """
    rng = np.random.default_rng(0)
    guard = Guard((0, 0), SEARCH_PACE)

    guard.hear([(0, 1), (0, 5)])
    guard.step(rng, CORRIDOR)
    guard.hear([(0, 1)])

    assert guard.queue == deque([(0, 5), (0, 1)])


def test_pace_restarts_at_1_after_a_search_that_ended_on_a_1_cell_step():
    """
    Test that the guard keeps the pace index search_step returns: a search that
    ended on a 1-cell step would go on with 2 cells if the guard only counted
    up, but the next search starts with 1.
    """
    rng = np.random.default_rng(0)
    guard = Guard((0, 0), SEARCH_PACE)

    guard.hear([(0, 1)])
    assert guard.step(rng, CORRIDOR) == [(0, 1)]

    guard.hear([(0, 6)])
    assert guard.step(rng, CORRIDOR) == [(0, 2)]
    assert guard.step(rng, CORRIDOR) == [(0, 3), (0, 4)]


def test_unreachable_queued_alarm_raises():
    """
    Test that a queued alarm the guard cannot reach raises instead of hanging.
    """
    guard = Guard((0, 0), SEARCH_PACE)
    guard.hear([(0, 2)])

    with pytest.raises(ValueError):
        guard.step(np.random.default_rng(0), SPLIT_GRID)


def test_queue_on_real_maps_with_alarms(baseline):
    """
    Test the guard against Alarms on the baseline, the sample map and 30
    generated maps. For QUEUE_TEST_STEPS steps, random alarms are TRIPped and
    the guard hears Alarms.alerts, then steps. On every step:
        - each cell is one legal step on from the last;
        - alarms only leave the front of the queue, so they are reached oldest
          first, and each one that leaves was stood on that step;
        - the queue holds each alarm at most once, as Python ints, so it never
          has more entries than the true state's queue slots.
    Once the alerts stop, the guard reaches every queued alarm and patrols.

    Parameters:
        baseline: The baseline GridMap object.
    """
    grid_maps = [baseline, sample_map()] + [
        generate_map(seed, **GEN_KWARGS) for seed in range(30)
    ]

    for index, grid_map in enumerate(grid_maps):
        rng = np.random.default_rng(index)
        trips = np.random.default_rng(1_000 + index)
        radius = alarm_radius(
            grid_map.width,
            grid_map.height,
            small=GEN_KWARGS["alarm_radius_small"],
            large=GEN_KWARGS["alarm_radius_large"],
            max_side=GEN_KWARGS["alarm_radius_max_side"],
        )
        alarms = Alarms(grid_map, radius)
        guard = Guard(spawn_guard(rng, grid_map, D_MIN), SEARCH_PACE)

        for _ in range(QUEUE_TEST_STEPS):
            alarms.begin_step()
            for alarm in trips.permutation(len(alarms.positions)):
                if trips.random() < 0.1:
                    alarms.trip(int(alarm))

            guard.hear(alarms.alerts)
            start, before = guard.position, list(guard.queue)
            cells = guard.step(rng, grid_map.grid)
            after = list(guard.queue)
            walked = [start] + cells

            assert all(is_step(grid_map.grid, a, b) for a, b in zip(walked, cells))
            assert guard.position == walked[-1]

            reached = before[: len(before) - len(after)]
            assert after == before[len(reached) :], index
            assert all(alarm in walked for alarm in reached), index

            assert len(set(after)) == len(after) <= len(alarms.positions)
            assert all(type(value) is int for cell in after for value in cell)

        finish_search(rng, grid_map.grid, guard)
        assert guard.pace_index == 0
        assert len(guard.step(rng, grid_map.grid)) == 1


# Sight tests

# Steps the catch test on real maps runs per map.
SIGHT_TEST_STEPS = 200

# A 5x5 room of floor.
OPEN_ROOM = np.full((5, 5), F, dtype=np.int8)

# A guard at (1, 1) cannot see (0, 0): the diagonal step squeezes between the
# walls at (0, 1) and (1, 0), which touch at a corner. It can see (0, 2) and
# (2, 0), where only one cell beside the diagonal step is a wall.
SQUEEZE_GRID = np.array(
    [
        [F, W, F],
        [W, F, F],
        [F, F, F],
    ],
    dtype=np.int8,
)
SQUEEZE_SIGHT = {(0, 2), (1, 1), (1, 2), (2, 0), (2, 1), (2, 2)}

# Every walkable tile other than floor, next to a guard at (1, 1).
TILES_GRID = np.array(
    [
        [E, P, A],
        [F, F, F],
    ],
    dtype=np.int8,
)

# A wall at (0, 2) between a guard at (0, 1) and the cells past it, for r = 2.
WALLED_CORRIDOR = np.array([[F, F, W, F, F]], dtype=np.int8)


def square_sight(grid, position, radius):
    """
    The sight rule written out from has_line_of_sight, to check guard_sight
    against: every walkable cell within radius rows and columns of position that
    the guard has a line of sight to.

    Parameters:
        grid: 2D array of Tile values.
        position: (row, col) of the guard.
        radius: The sight radius r.

    Returns:
        A set of (row, col) cells.
    """
    return {
        (row, col)
        for row in range(grid.shape[0])
        for col in range(grid.shape[1])
        if max(abs(row - position[0]), abs(col - position[1])) <= radius
        and is_walkable(grid[row, col])
        and has_line_of_sight(grid, position, (row, col))
    }


def walkable_cells(grid):
    """
    Every walkable cell of a grid, in row-major order.

    Parameters:
        grid: 2D array of Tile values.

    Returns:
        A list of (row, col) as Python ints.
    """
    return [
        (row, col)
        for row in range(grid.shape[0])
        for col in range(grid.shape[1])
        if is_walkable(grid[row, col])
    ]


def sight_test_maps(baseline):
    """
    The maps the sight tests run on: the baseline, the sample map and 30
    generated maps.

    Parameters:
        baseline: The baseline GridMap object.

    Returns:
        A list of GridMap objects.
    """
    return [baseline, sample_map()] + [
        generate_map(seed, **GEN_KWARGS) for seed in range(30)
    ]


def test_guard_sees_the_3x3_square_in_the_open():
    """
    Test that in an open room the guard sees the 3x3 square around it, its own
    cell included, as a frozenset of Python ints.
    """
    sight = guard_sight(OPEN_ROOM, (2, 2), SIGHT_RADIUS)

    assert type(sight) is frozenset
    assert sight == {(row, col) for row in range(1, 4) for col in range(1, 4)}
    assert all(type(value) is int for cell in sight for value in cell)


@pytest.mark.parametrize(
    "position, expected",
    [
        ((0, 0), {(0, 0), (0, 1), (1, 0), (1, 1)}),
        ((4, 4), {(3, 3), (3, 4), (4, 3), (4, 4)}),
        ((0, 2), {(0, 1), (0, 2), (0, 3), (1, 1), (1, 2), (1, 3)}),
    ],
)
def test_sight_is_cut_to_the_map(position, expected):
    """
    Test that sight at a corner or an edge stops at the map, and never wraps to
    the far side.

    Parameters:
        position: (row, col) of the guard.
        expected: The cells it should see.
    """
    assert guard_sight(OPEN_ROOM, position, SIGHT_RADIUS) == expected


def test_sight_skips_walls_and_a_squeezed_diagonal():
    """
    Test that walls are never in sight, and that a diagonal cell is hidden only
    when both cells beside the diagonal step are walls.
    """
    assert guard_sight(SQUEEZE_GRID, (1, 1), SIGHT_RADIUS) == SQUEEZE_SIGHT


def test_sight_includes_the_entrance_painting_and_alarm_cells():
    """
    Test that every walkable tile is in sight. The entrance is safe from alarm
    zones, but not from the guard.
    """
    sight = guard_sight(TILES_GRID, (1, 1), SIGHT_RADIUS)

    assert sight == {(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)}


def test_walls_hide_the_entrance_like_any_cell():
    """
    Test that the line-of-sight rule applies to the entrance too: an entrance
    behind a squeezed diagonal is hidden, and so is one behind a wall at r = 2.
    """
    squeezed = SQUEEZE_GRID.copy()
    squeezed[0, 0] = E
    walled = WALLED_CORRIDOR.copy()
    walled[0, 3] = E

    assert (0, 0) not in guard_sight(squeezed, (1, 1), SIGHT_RADIUS)
    assert (0, 3) not in guard_sight(walled, (0, 1), 2)


def test_sight_uses_the_radius_it_is_given():
    """
    Test that r = 2 sees the 5x5 square, and that a wall between the guard and a
    cell 2 away hides it.
    """
    assert len(guard_sight(OPEN_ROOM, (2, 2), 2)) == 25
    assert guard_sight(WALLED_CORRIDOR, (0, 1), 2) == {(0, 0), (0, 1)}


def test_sight_takes_numpy_positions():
    """
    Test that a numpy position gives the same cells as a tuple.
    """
    position = (np.int64(1), np.int64(1))

    assert guard_sight(SQUEEZE_GRID, np.array([1, 1]), SIGHT_RADIUS) == SQUEEZE_SIGHT
    assert guard_sight(SQUEEZE_GRID, position, SIGHT_RADIUS) == SQUEEZE_SIGHT


def test_sight_on_real_maps(baseline):
    """
    Test on the baseline, the sample map and 30 generated maps that, from every
    walkable cell, the guard sees exactly the walkable cells in its 3x3 square
    that it has a line of sight to, its own cell always included. Sight goes
    both ways: the guard at a sees b exactly when the guard at b sees a.

    Parameters:
        baseline: The baseline GridMap object.
    """
    for index, grid_map in enumerate(sight_test_maps(baseline)):
        grid = grid_map.grid
        cells = walkable_cells(grid)
        sights = {cell: guard_sight(grid, cell, SIGHT_RADIUS) for cell in cells}

        for cell, sight in sights.items():
            assert sight == square_sight(grid, cell, SIGHT_RADIUS), (index, cell)
            assert cell in sight
            assert all(cell in sights[other] for other in sight), (index, cell)


# Catch tests

THIEF, HACKER = Agent.THIEF, Agent.HACKER


def test_nobody_in_sight_is_not_caught():
    """
    Test that agents outside the guard's sight from every cell are not caught.
    """
    agents = {THIEF: (0, 5), HACKER: (0, 9)}

    assert caught_agents(CORRIDOR, (0, 0), [(0, 1)], agents, SIGHT_RADIUS) == []


def test_agent_next_to_the_start_is_caught_when_the_guard_walks_away():
    """
    Test that sight is checked from the guard's cell before it moves: a thief
    that stepped next to the guard is caught, though the guard's 2-cell step
    takes it out of sight.
    """
    agents = {THIEF: (0, 4), HACKER: None}
    moved = [(0, 6), (0, 7)]

    assert caught_agents(CORRIDOR, (0, 5), moved, agents, SIGHT_RADIUS) == [THIEF]


def test_guard_that_does_not_move_still_checks_its_cell():
    """
    Test that a guard that reached an alarm under it without moving still sees
    the agent next to it.
    """
    agents = {THIEF: (0, 6), HACKER: (0, 9)}

    assert caught_agents(CORRIDOR, (0, 5), [], agents, SIGHT_RADIUS) == [THIEF]


@pytest.mark.parametrize("agent_cell", [(0, 0), (0, 4), (0, 10)])
def test_sight_is_checked_from_every_cell(agent_cell):
    """
    Test that sight is checked from the start and from each moved cell, not only
    the first or the last. The cells are spread out so each agent cell is in
    sight from one of them only; caught_agents does not need them to be a walk.

    Parameters:
        agent_cell: A cell in sight from the start, the first moved cell or the
            second moved cell only.
    """
    agents = {THIEF: agent_cell, HACKER: None}
    moved = [(0, 5), (0, 9)]

    assert caught_agents(CORRIDOR, (0, 1), moved, agents, SIGHT_RADIUS) == [THIEF]


def test_two_cell_step_checks_after_each_cell():
    """
    Test the card on a corridor with a searching guard. Its first step, 1 cell,
    leaves the hacker out of sight. Its second, 2 cells, brings the hacker into
    sight after the second cell, and the hacker is caught.
    """
    rng = np.random.default_rng(0)
    guard = Guard((0, 0), SEARCH_PACE)
    agents = {THIEF: None, HACKER: (0, 4)}
    guard.hear([(0, 11)])

    caught = []
    for _ in range(2):
        start = guard.position
        moved = guard.step(rng, CORRIDOR)
        caught.append(caught_agents(CORRIDOR, start, moved, agents, SIGHT_RADIUS))

    assert caught == [[], [HACKER]]


def test_agent_on_the_guards_cell_is_caught():
    """
    Test that an agent on the guard's start cell, and one on a cell it moves
    onto, are both caught.
    """
    agents = {THIEF: (0, 3), HACKER: (0, 7)}
    moved = [(0, 7)]

    assert caught_agents(CORRIDOR, (0, 3), moved, agents, SIGHT_RADIUS) == [
        THIEF,
        HACKER,
    ]


def test_caught_agents_are_in_agent_order():
    """
    Test that the hacker can be caught, and that both agents come back thief
    first, whatever order the positions are given in.
    """
    agents = {HACKER: (0, 1), THIEF: (0, 2)}

    assert caught_agents(CORRIDOR, (0, 1), [], agents, SIGHT_RADIUS) == [
        THIEF,
        HACKER,
    ]
    assert caught_agents(CORRIDOR, (0, 0), [], {HACKER: (0, 1)}, SIGHT_RADIUS) == [
        HACKER
    ]


def test_exited_agent_is_never_caught():
    """
    Test that an agent that has left the grid (position None) is not caught.
    """
    agents = {THIEF: None, HACKER: (0, 1)}

    assert caught_agents(CORRIDOR, (0, 0), [], agents, SIGHT_RADIUS) == [HACKER]
    assert caught_agents(CORRIDOR, (0, 0), [], {THIEF: None, HACKER: None}, 1) == []


def test_catch_follows_the_sight_rule():
    """
    Test that a thief 2 cells away and one behind a squeezed diagonal are not
    caught, and that one on a diagonal is.
    """
    room = {THIEF: (0, 2), HACKER: (1, 1)}
    squeeze = {THIEF: (0, 0), HACKER: (0, 2)}

    assert caught_agents(OPEN_ROOM, (2, 2), [], room, SIGHT_RADIUS) == [HACKER]
    assert caught_agents(SQUEEZE_GRID, (1, 1), [], squeeze, SIGHT_RADIUS) == [HACKER]


def test_catch_takes_numpy_positions():
    """
    Test that numpy positions for the agents and the guard are matched like
    tuples.
    """
    agents = {THIEF: np.array([0, 2]), HACKER: (np.int64(0), np.int64(9))}
    moved = [(np.int64(0), np.int64(8))]

    assert caught_agents(CORRIDOR, np.array([0, 1]), moved, agents, 1) == [
        THIEF,
        HACKER,
    ]


def test_catch_uses_the_radius_it_is_given():
    """
    Test that a thief 2 cells away is caught with r = 2 but not with r = 1.
    """
    agents = {THIEF: (0, 7), HACKER: None}

    assert caught_agents(CORRIDOR, (0, 5), [], agents, 1) == []
    assert caught_agents(CORRIDOR, (0, 5), [], agents, 2) == [THIEF]


def test_catch_leaves_its_inputs_unchanged():
    """
    Test that the moved cells and the agent positions are not changed.
    """
    agents = {THIEF: (0, 2), HACKER: None}
    moved = [(0, 2), (0, 3)]

    caught_agents(CORRIDOR, (0, 1), moved, agents, SIGHT_RADIUS)

    assert agents == {THIEF: (0, 2), HACKER: None}
    assert moved == [(0, 2), (0, 3)]


def test_catch_on_real_maps(baseline):
    """
    Test on the baseline, the sample map and 30 generated maps, for
    SIGHT_TEST_STEPS guard steps each with alarms going off at random, that an
    agent on a random walkable cell (or exited) is caught exactly when the guard
    has a line of sight to it, within r rows and columns, from its start or any
    cell it moved through.

    Parameters:
        baseline: The baseline GridMap object.
    """
    catches = misses = 0
    for index, grid_map in enumerate(sight_test_maps(baseline)):
        grid = grid_map.grid
        rng = np.random.default_rng(index)
        agent_rng = np.random.default_rng(1_000 + index)
        cells = walkable_cells(grid)
        guard = Guard(spawn_guard(rng, grid_map, D_MIN), SEARCH_PACE)

        for _ in range(SIGHT_TEST_STEPS):
            if agent_rng.random() < 0.05:
                guard.hear([grid_map.alarms[agent_rng.integers(len(grid_map.alarms))]])

            start = guard.position
            moved = guard.step(rng, grid)
            checked = [start] + moved

            # Most agents stand within 2 cells of the guard's path, so some are
            # in sight and some are just out of it, behind walls or too far.
            near = [
                cell
                for cell in cells
                if any(max(abs(cell[0] - r), abs(cell[1] - c)) <= 2 for r, c in checked)
            ]
            choices = near + [None]
            agents = {
                agent: choices[agent_rng.integers(len(choices))]
                for agent in (HACKER, THIEF)
            }

            expected = [
                agent
                for agent in (THIEF, HACKER)
                if agents[agent] is not None
                and any(
                    agents[agent] in square_sight(grid, cell, SIGHT_RADIUS)
                    for cell in checked
                )
            ]

            caught = caught_agents(grid, start, moved, agents, SIGHT_RADIUS)
            assert caught == expected, (index, start, moved, agents)
            catches += len(caught)
            misses += 2 - len(caught)

    # Both outcomes happen often, so the test checks each of them.
    assert catches > 1_000 and misses > 1_000
