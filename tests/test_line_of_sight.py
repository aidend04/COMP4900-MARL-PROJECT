import itertools

import numpy as np
import pytest

from heist_env.line_of_sight import (
    VISIBILITY_CACHE_SIZE,
    _cached_visibility_square,
    bresenham_line,
    has_line_of_sight,
    visibility_square,
)
from heist_env.tiles import Tile


def open_grid() -> np.ndarray:
    """
    Return a 7x7 grid of floor cells, so each test adds only the walls it needs.

    Returns:
        2D array of Tile values, all FLOOR.
    """
    return np.full((7, 7), Tile.FLOOR, dtype=np.int8)


# Bresenham line tests


@pytest.mark.parametrize(
    "a, b",
    [((0, 0), (0, 6)), ((0, 0), (6, 6)), ((0, 0), (2, 5)), ((6, 1), (0, 3))],
)
def test_line_runs_between_its_endpoints_one_cell_at_a_time(a, b):
    """
    Test that the line starts and ends at the two endpoints, and that each step
    moves to one of the 8 neighbouring cells.

    Parameters:
        a: (row, col) of one end.
        b: (row, col) of the other end.
    """
    line = bresenham_line(a, b)

    assert line[0] == a
    assert line[-1] == b
    assert len(line) == max(abs(a[0] - b[0]), abs(a[1] - b[1])) + 1

    for (r1, c1), (r2, c2) in zip(line, line[1:]):
        assert max(abs(r2 - r1), abs(c2 - c1)) == 1


def test_line_with_no_tie_is_the_same_in_both_directions():
    """
    Test that a line with no rounding tie passes the same cells drawn from
    either end.
    """
    for a, b in [((0, 0), (2, 5)), ((5, 1), (2, 6)), ((0, 0), (6, 6))]:
        assert bresenham_line(b, a) == bresenham_line(a, b)[::-1]


def test_tie_takes_the_cell_on_the_far_end_side():
    """
    Test the line (0, 0) to (1, 2), which runs exactly between (0, 1) and
    (1, 1). Each direction takes the cell on the side of the end it goes to, so
    the two directions pass different cells.
    """
    assert bresenham_line((0, 0), (1, 2)) == [(0, 0), (1, 1), (1, 2)]
    assert bresenham_line((1, 2), (0, 0)) == [(1, 2), (0, 1), (0, 0)]


def test_steep_tie_takes_the_cell_on_the_far_end_side():
    """
    Test the steep line (0, 0) to (2, 1), which runs exactly between (1, 0) and
    (1, 1), so the tie is in the column instead of the row.
    """
    assert bresenham_line((0, 0), (2, 1)) == [(0, 0), (1, 1), (2, 1)]
    assert bresenham_line((2, 1), (0, 0)) == [(2, 1), (1, 0), (0, 0)]


def test_line_accepts_lists_and_numpy_arrays():
    """
    Test that positions given as lists or numpy arrays give the same line as tuples.
    """
    expected = bresenham_line((0, 0), (2, 3))

    assert bresenham_line([0, 0], (2, 3)) == expected
    assert bresenham_line(np.array([0, 0]), np.array([2, 3])) == expected


def test_line_to_the_same_cell_is_one_cell():
    """
    Test that a line from a cell to itself holds only that cell.
    """
    assert bresenham_line((3, 3), (3, 3)) == [(3, 3)]


def test_shallow_line_passes_the_expected_cells():
    """
    Test the cells of a line with no rounding ties, so every correct Bresenham
    gives the same answer. Row = 0.4 * col, rounded.
    """
    assert set(bresenham_line((0, 0), (2, 5))) == {
        (0, 0),
        (0, 1),
        (1, 2),
        (1, 3),
        (2, 4),
        (2, 5),
    }


# Line of sight tests


@pytest.mark.parametrize(
    "a, b, wall",
    [
        ((3, 0), (3, 6), (3, 3)),  # along a row
        ((0, 3), (6, 3), (3, 3)),  # along a column
        ((0, 0), (4, 4), (2, 2)),  # along a diagonal
        ((0, 0), (2, 5), (1, 2)),  # a shallow line
    ],
)
def test_wall_between_blocks(a, b, wall):
    """
    Test that a wall on the line between two cells blocks the line of sight,
    and that the same line is clear without it.

    Parameters:
        a: (row, col) of one end.
        b: (row, col) of the other end.
        wall: (row, col) of a wall on the line.
    """
    grid = open_grid()
    assert has_line_of_sight(grid, a, b) is True

    grid[wall] = Tile.WALL
    assert has_line_of_sight(grid, a, b) is False


def test_clear_diagonal_is_visible():
    """
    Test that a diagonal with walls on both sides of it, but none on it, is clear.
    """
    grid = open_grid()
    grid[0, 1] = Tile.WALL
    grid[2, 1] = Tile.WALL
    grid[4, 5] = Tile.WALL

    assert has_line_of_sight(grid, (0, 0), (6, 6)) is True


def test_wall_just_off_a_shallow_line_does_not_block():
    """
    Test that a wall beside the line's cells, but not on them, does not block.
    """
    grid = open_grid()
    grid[0, 2] = Tile.WALL

    assert has_line_of_sight(grid, (0, 0), (2, 5)) is True


def test_wall_at_an_end_does_not_block():
    """
    Test that a wall at either end is still seen: only the cells between block.
    The 5x5 window needs this to show walls.
    """
    grid = open_grid()
    grid[3, 3] = Tile.WALL

    assert has_line_of_sight(grid, (3, 0), (3, 3)) is True
    assert has_line_of_sight(grid, (3, 3), (3, 0)) is True


def test_same_cell_and_neighbours_are_visible():
    """
    Test that a cell sees itself and its 8 neighbours, when only one
    neighbour is a wall.
    """
    grid = open_grid()
    grid[2, 3] = Tile.WALL

    assert has_line_of_sight(grid, (3, 3), (3, 3)) is True

    for d_row, d_col in itertools.product((-1, 0, 1), repeat=2):
        assert has_line_of_sight(grid, (3, 3), (3 + d_row, 3 + d_col)) is True


@pytest.mark.parametrize("wall", [(0, 1), (1, 1)])
def test_ambiguous_line_gives_the_same_answer_both_ways(wall):
    """
    Test the line (0, 0) to (1, 2), where standard Bresenham passes (0, 1) one
    way and (1, 1) the other way. Both directions must agree.

    Parameters:
        wall: (row, col) of one of the two cells the line could pass.
    """
    grid = open_grid()
    grid[wall] = Tile.WALL

    assert has_line_of_sight(grid, (0, 0), (1, 2)) == has_line_of_sight(
        grid, (1, 2), (0, 0)
    )


@pytest.mark.parametrize("wall", [(0, 1), (1, 1)])
@pytest.mark.parametrize("a, b", [((0, 0), (1, 2)), ((1, 2), (0, 0))])
def test_ambiguous_line_is_blocked_by_either_of_its_two_cells(wall, a, b):
    """
    Test that the line (0, 0) to (1, 2), which runs exactly between (0, 1) and
    (1, 1), is blocked by a wall on either cell, from either end.

    Parameters:
        wall: (row, col) of one of the two cells the line could pass.
        a: (row, col) of one end.
        b: (row, col) of the other end.
    """
    grid = open_grid()
    grid[wall] = Tile.WALL

    assert has_line_of_sight(grid, a, b) is False


def test_ambiguous_line_with_floor_on_both_cells_is_clear():
    """
    Test that a tie with floor on both cells is clear: the stricter tie rule
    only blocks when a wall is on one of the two cells.
    """
    grid = open_grid()
    grid[0, 0] = Tile.WALL  # a wall elsewhere, off the line

    assert has_line_of_sight(grid, (2, 2), (3, 4)) is True
    assert has_line_of_sight(grid, (3, 4), (2, 2)) is True


@pytest.mark.parametrize("wall", [(4, 1), (4, 2)])
def test_steep_ambiguous_line_is_blocked_by_either_of_its_two_cells(wall):
    """
    Test the steep line (3, 1) to (5, 2), which runs exactly between (4, 1) and
    (4, 2). A wall on either tie cell blocks, from either end.

    Parameters:
        wall: (row, col) of one of the two cells the line could pass.
    """
    grid = open_grid()
    grid[wall] = Tile.WALL

    assert has_line_of_sight(grid, (3, 1), (5, 2)) is False
    assert has_line_of_sight(grid, (5, 2), (3, 1)) is False


def test_wall_row_hides_tie_cells_on_both_sides():
    """
    Test a cell in a row of walls, like an alarm set in a wall (the
    eval_1_unavoidable_large map). The tie cells two columns away and one row
    up or down are hidden on both sides, so what is seen is the same above
    and below the row and left and right of the cell.
    """
    grid = open_grid()
    grid[3, :] = Tile.WALL
    grid[3, 3] = Tile.FLOOR

    for row in (2, 4):
        for col in (1, 5):
            assert has_line_of_sight(grid, (3, 3), (row, col)) is False
        for col in (2, 3, 4):
            assert has_line_of_sight(grid, (3, 3), (row, col)) is True

    for row in (1, 5):
        for col in range(1, 6):
            assert has_line_of_sight(grid, (3, 3), (row, col)) is True


def test_every_pair_gives_the_same_answer_both_ways():
    """
    Test on a grid with scattered walls that every pair of cells gets the same
    answer in both directions.
    """
    grid = open_grid()

    for wall in [(0, 3), (1, 1), (2, 4), (2, 5), (3, 2), (4, 4), (5, 1), (6, 5)]:
        grid[wall] = Tile.WALL

    cells = list(itertools.product(range(7), repeat=2))

    for a, b in itertools.combinations(cells, 2):
        assert has_line_of_sight(grid, a, b) == has_line_of_sight(grid, b, a), (a, b)


def test_cells_off_the_grid_count_as_wall():
    """
    Test that a line through cells outside the grid is blocked, and that
    negative indices do not wrap to the far side of the grid.
    """
    grid = open_grid()

    assert has_line_of_sight(grid, (0, 0), (-2, -2)) is False
    assert has_line_of_sight(grid, (6, 6), (8, 8)) is False
    assert has_line_of_sight(grid, (0, 0), (0, -1)) is True


def test_padding_blocks_like_a_wall():
    """
    Test that a padding cell on a line blocks it, and that padding on both
    corners of a diagonal step blocks that step.
    """
    grid = open_grid()
    grid[3, 3] = Tile.PADDING

    assert has_line_of_sight(grid, (3, 0), (3, 6)) is False

    grid = open_grid()
    grid[1, 2] = Tile.PADDING
    grid[2, 1] = Tile.PADDING

    assert has_line_of_sight(grid, (1, 1), (2, 2)) is False


# Corner gap tests


def test_diagonal_between_two_corner_walls_is_blocked():
    """
    Test that a diagonal step that squeezes between two walls touching at a
    corner is blocked. CLAUDE.md's line-of-sight rule: walls on (r+1, c) and
    (r, c+1) block the step from (r, c) to (r+1, c+1).
    """
    grid = open_grid()
    grid[1, 2] = Tile.WALL
    grid[2, 1] = Tile.WALL

    assert has_line_of_sight(grid, (1, 1), (2, 2)) is False
    assert has_line_of_sight(grid, (2, 2), (1, 1)) is False


def test_longer_diagonal_through_a_corner_gap_is_blocked():
    """
    Test that a corner gap in the middle of a longer diagonal also blocks it.
    """
    grid = open_grid()
    grid[2, 3] = Tile.WALL
    grid[3, 2] = Tile.WALL

    assert has_line_of_sight(grid, (0, 0), (5, 5)) is False
    assert has_line_of_sight(grid, (5, 5), (0, 0)) is False


def test_diagonal_past_one_corner_wall_is_clear():
    """
    Test that one wall beside a diagonal step does not block: both corner cells
    must be walls.
    """
    grid = open_grid()
    grid[1, 2] = Tile.WALL

    assert has_line_of_sight(grid, (1, 1), (2, 2)) is True


# Baseline map tests


def test_baseline_wall_block_hides_the_far_side(baseline):
    """
    Test that the 2x2 wall block in the middle of the baseline map blocks the
    line across it, and that an open row is clear.
    """
    assert has_line_of_sight(baseline.grid, (3, 2), (3, 5)) is False
    assert has_line_of_sight(baseline.grid, (1, 1), (1, 8)) is True


# Visibility square tests


def random_wall_grid(seed: int, shape=(7, 7)) -> np.ndarray:
    """
    Return a grid of floor with about a third of the cells walls, and a padding
    cell, so the squares meet walls, corners and padding.

    Parameters:
        seed: Seeds where the walls go.
        shape: (height, width) of the grid.
    """
    rng = np.random.default_rng(seed)
    grid = np.full(shape, Tile.FLOOR, dtype=np.int8)
    grid[rng.random(shape) < 0.35] = Tile.WALL
    grid[0, 0] = Tile.PADDING
    return grid


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("radius", [1, 2])
def test_visibility_square_matches_line_of_sight(seed, radius):
    """
    Test that every square cell, off-grid ones included, is True exactly when
    has_line_of_sight is, from every cell of the grid.

    Parameters:
        seed: Seeds the walls.
        radius: The square's half side.
    """
    grid = random_wall_grid(seed)

    for row, col in itertools.product(range(7), range(7)):
        square = visibility_square(grid, (row, col), radius)
        assert square.shape == (2 * radius + 1, 2 * radius + 1)
        for i, j in itertools.product(range(2 * radius + 1), range(2 * radius + 1)):
            cell = (row + i - radius, col + j - radius)
            assert square[i, j] == has_line_of_sight(grid, (row, col), cell)


def test_visibility_square_is_cached_and_read_only():
    """
    Test that a second call on an equal grid returns the same array without
    working it out again, and that the array cannot be written to.
    """
    grid = random_wall_grid(10)

    first = visibility_square(grid, (3, 3), 2)
    second = visibility_square(grid.copy(), np.array([3, 3]), 2)

    assert second is first
    with pytest.raises(ValueError):
        first[0, 0] = not first[0, 0]


def test_visibility_square_sees_a_changed_grid():
    """
    Test that the cache is keyed by the grid's contents: adding a wall to the
    same array gives the new answer, not the old one.
    """
    grid = open_grid()
    assert visibility_square(grid, (3, 1), 2)[2, 4]

    grid[3, 2] = Tile.WALL

    assert not visibility_square(grid, (3, 1), 2)[2, 4]


def test_visibility_square_keeps_grids_of_different_shapes_apart():
    """
    Test that two grids with the same bytes but different shapes (6x8 and
    8x6) do not share answers.
    """
    flat = np.full(48, Tile.FLOOR, dtype=np.int8)
    flat[9] = Tile.WALL
    wide, tall = flat.reshape(6, 8), flat.reshape(8, 6)

    for grid in (wide, tall):
        square = visibility_square(grid, (2, 2), 2)
        for i, j in itertools.product(range(5), range(5)):
            cell = (i, j)
            assert square[i, j] == has_line_of_sight(grid, (2, 2), cell)


def test_visibility_cache_is_bounded():
    """
    Test that the cache holds at most VISIBILITY_CACHE_SIZE squares, so a long
    run on new random maps does not grow without limit.
    """
    assert _cached_visibility_square.cache_info().maxsize == VISIBILITY_CACHE_SIZE
