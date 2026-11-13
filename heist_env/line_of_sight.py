"""Line of sight functionality for the heist environment."""

import functools
from collections.abc import Sequence

import numpy as np

from heist_env.tiles import Tile

# Cells that block a line of sight. Padding is not part of the map, so it blocks
# like a wall.
BLOCKING_TILES = frozenset({Tile.WALL, Tile.PADDING})

# How many visibility squares the cache keeps. One map has at most 192
# walkable cells, and each is asked for with radius 2 (the ground window) and
# radius 1 (the guard), so this holds every square of about 20 maps: enough
# for a process that steps several environments to keep hitting the cache.
VISIBILITY_CACHE_SIZE = 8192


def bresenham_line(a: Sequence[int], b: Sequence[int]) -> list[tuple[int, int]]:
    """
    Take two points a and b, and return the cells that a line between them
    passes through.

    Parameters:
        a: (row, col) of one end.
        b: (row, col) of the other end.

    Returns:
        Ordered list of (row, col) cells, from a to b. When the true line runs
        exactly between two cells (a tie), the line takes the cell nearer b, so
        bresenham_line(b, a) can pass a different cell. has_line_of_sight checks
        both directions.
    """

    # Convert to int tuples first, so lists and numpy arrays work like tuples.
    (a_row, a_col), (b_row, b_col) = tuple(map(int, a)), tuple(map(int, b))

    # Run standard integer Bresenham (Claude provided the algorithm)
    d_col = abs(b_col - a_col)
    d_row = -abs(b_row - a_row)

    error = d_col + d_row

    curr_row, curr_col = a_row, a_col
    cells = [(a_row, a_col)]

    while (curr_row, curr_col) != (b_row, b_col):
        error2 = 2 * error

        if error2 >= d_row:
            error += d_row
            curr_col += 1 if a_col < b_col else -1

        if error2 <= d_col:
            error += d_col
            curr_row += 1 if a_row < b_row else -1

        cells.append((curr_row, curr_col))

    return cells


def _blocks(grid: np.ndarray, row: int, col: int) -> bool:
    """
    Return True if the cell blocks a line of sight. Cells outside the grid count
    as wall, so negative indices never wrap to the far side.
    """
    height, width = grid.shape
    if not (0 <= row < height and 0 <= col < width):
        return True
    return grid[row, col] in BLOCKING_TILES


def has_line_of_sight(grid: np.ndarray, a: Sequence[int], b: Sequence[int]) -> bool:
    """
    Check if there is a line of sight between two points a and b in the grid.

    The line is drawn from each end, and both must be clear. On a tie (the true
    line runs exactly between two cells) the two lines pass different cells, so
    a wall on either cell blocks. Checking both makes the answer the same in
    both directions, and makes walls block ties the same way on every side.

    Parameters:
        grid: 2D array of Tile values. WALL and PADDING cells, and cells outside
            the grid, block the line.
        a: (row, col) of one end.
        b: (row, col) of the other end.

    Returns:
        True if nothing blocks the line, otherwise False.
    """

    # Walk each step of the line in both directions
    return _line_is_clear(grid, bresenham_line(a, b)) and _line_is_clear(
        grid, bresenham_line(b, a)
    )


def visibility_square(
    grid: np.ndarray, position: Sequence[int], radius: int
) -> np.ndarray:
    """
    Return which cells of the (2r+1) x (2r+1) square around position pass the
    line-of-sight check from position.

    Square cell [i, j] is cell (row + i - r, col + j - r), so position is at
    [r, r]. It is True exactly when has_line_of_sight(grid, position, cell) is.
    Cells off the grid are included and follow the same rule.

    The answer depends only on the walls, which never change during an
    episode, so it is worked out once per (map, position, radius) and cached
    with functools.lru_cache. The cache is keyed by the grid's contents and
    shape, not by the array object, so a changed or new grid never reads a
    stale answer.

    Parameters:
        grid: 2D array of Tile values.
        position: (row, col) of the centre cell.
        radius: r, the square's half side.

    Returns:
        A read-only bool array of shape (2r+1, 2r+1).
    """
    # lru_cache can only key on hashable arguments, and a numpy array is not
    # hashable, so pass the grid as its shape, dtype and raw bytes instead.
    return _cached_visibility_square(
        grid.shape,
        grid.dtype.str,
        grid.tobytes(),
        int(position[0]),
        int(position[1]),
        int(radius),
    )


@functools.lru_cache(maxsize=VISIBILITY_CACHE_SIZE)
def _cached_visibility_square(
    shape: tuple[int, ...],
    dtype: str,
    data: bytes,
    row: int,
    col: int,
    radius: int,
) -> np.ndarray:
    """
    Work out visibility_square for one grid, given as its shape, dtype and raw
    bytes. lru_cache remembers the answer for each set of arguments and drops
    the least recently used once it holds VISIBILITY_CACHE_SIZE of them.

    Parameters:
        shape: The grid's shape.
        dtype: The grid's dtype, as numpy's type string.
        data: The grid's contents, from grid.tobytes().
        row: The centre cell's row.
        col: The centre cell's column.
        radius: r, the square's half side.

    Returns:
        A read-only bool array of shape (2r+1, 2r+1).
    """
    grid = np.frombuffer(data, dtype=dtype).reshape(shape)

    side = 2 * radius + 1
    square = np.zeros((side, side), dtype=bool)
    for i in range(side):
        for j in range(side):
            cell = (row + i - radius, col + j - radius)
            square[i, j] = has_line_of_sight(grid, (row, col), cell)

    # Read-only, because every caller gets the same cached array.
    square.flags.writeable = False
    return square


def _line_is_clear(grid: np.ndarray, line: list[tuple[int, int]]) -> bool:
    """
    Check if a line of cells is clear of blocking tiles.

    Parameters:
        grid: 2D array of Tile values.
        line: List of (row, col) tuples representing a line.

    Returns:
        True if the line is clear, otherwise False.
    """
    last = line[-1]

    for (r0, c0), (r1, c1) in zip(line, line[1:]):
        # False if a cell between a and b is a wall, padding or off the grid
        if (r1, c1) != last and _blocks(grid, r1, c1):
            return False

        # False if a diagonal step squeezes
        # between two walls that touch at the corner
        if abs(r1 - r0) == 1 and abs(c1 - c0) == 1:  # Diagonal step
            if _blocks(grid, r0, c1) and _blocks(grid, r1, c0):
                return False

    return True
