from collections import deque
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from types import MappingProxyType
from typing import Optional

import numpy as np

from heist_env.tiles import Tile, is_walkable

# Map character to tile type. The map file format is a simple ASCII art grid.
CHAR_TO_TILE = MappingProxyType(
    {
        ".": Tile.FLOOR,
        "#": Tile.WALL,
        "E": Tile.ENTRANCE_EXIT,
        "P": Tile.PAINTING,
        "A": Tile.ALARM,
    }
)

# Map size limits from the spec (fixed, not tunable).
MIN_WIDTH, MIN_HEIGHT = 10, 10
MAX_WIDTH, MAX_HEIGHT = 16, 12

# Up, down, left, right as (row, col) steps.
MOVES = ((-1, 0), (1, 0), (0, -1), (0, 1))


@dataclass(frozen=True)
class GridMap:
    """
    A loaded map. Every position is (row, col).

    alarms lists every alarm, the painting's alarm first. The painting's alarm
    sits on the painting cell, which stays PAINTING in the grid.
    """

    grid: np.ndarray
    entrance: tuple[int, int]
    painting: tuple[int, int]
    alarms: tuple[tuple[int, int], ...]
    guard_start: tuple[int, int]


def bfs_distances(grid: np.ndarray, start: tuple[int, int]) -> np.ndarray:
    """
    Return the shortest-path steps from start to every cell, or -1 if unreachable.

    Parameters:
        grid: 2D array of Tile values.
        start: (row, col) of the starting cell.

    Returns:
        2D array of the same shape as grid, with distances
        or -1 for unreachable from start.
    """
    # Create grid of distances
    distances = np.full(grid.shape, -1, dtype=np.int32)
    distances[start] = 0

    # Breadth-first search from start
    queue = deque([start])
    height, width = grid.shape

    while queue:
        # Take oldest cell from the queue
        row, col = queue.popleft()

        for d_row, d_col in MOVES:
            nxt_cell = (row + d_row, col + d_col)

            if not (0 <= nxt_cell[0] < height and 0 <= nxt_cell[1] < width):
                continue

            if distances[nxt_cell] != -1 or not is_walkable(grid[nxt_cell]):
                continue

            distances[nxt_cell] = distances[row, col] + 1

            queue.append(nxt_cell)

    return distances


def furthest_floor_cell(
    grid: np.ndarray, from_entrance: np.ndarray, from_painting: np.ndarray
) -> Optional[tuple[int, int]]:
    """
    Return the floor cell furthest from both the entrance and the painting.

    "Furthest from both" means the largest min(distance to entrance, distance to
    painting). Ties go to the larger sum of the two, then the lowest row, then
    the lowest column, so the answer never changes between runs.

    Parameters:
        grid: 2D array of Tile values.
        from_entrance: 2D array of distances from the entrance, or -1
        from_painting: 2D array of distances from the painting, or -1

    Returns:
        (row, col) of the furthest floor cell, or None if no floor cells are found.
    """
    best_cell, best_rank = None, None

    # For each floor cell, compute the distance to the entrance and painting,
    # and compare to the best so far.
    for row, col in np.argwhere(grid == Tile.FLOOR):
        d_entrance, d_painting = from_entrance[row, col], from_painting[row, col]

        if d_entrance < 0:
            continue

        # Get the rank of current cell. The rank is a tuple of:
        # (min distance to entrance or painting, sum of distances, -row, -col).
        rank = (min(d_entrance, d_painting), d_entrance + d_painting, -row, -col)

        if best_rank is None or rank > best_rank:
            best_cell, best_rank = (int(row), int(col)), rank

    return best_cell


def _only_cell(grid: np.ndarray, tile: Tile, name: str) -> tuple[int, int]:
    """
    Return the position of the single cell of this type, or raise.

    Parameters:
        grid: 2D array of Tile values.
        tile: The Tile type to find.
        name: Name of the tile type for error messages.

    Returns:
        (row, col) of the single cell of this type.
    """
    cells = np.argwhere(grid == tile)

    if len(cells) != 1:
        raise ValueError(f"a map needs exactly one {name}, found {len(cells)}")

    return int(cells[0][0]), int(cells[0][1])


def parse_map(text: str, painting_min_distance: int) -> GridMap:
    """
    Build a GridMap from map-file text, checking every map rule.

    Parameters:
        text: The map file text.
        painting_min_distance: Minimum distance from entrance to painting.

    Returns:
        A GridMap object representing the parsed map.
    """

    # Read the map text
    lines = [line.rstrip() for line in text.splitlines() if line.strip()]

    if not lines:
        raise ValueError("the map is empty")

    width, height = len(lines[0]), len(lines)

    if any(len(line) != width for line in lines):
        raise ValueError("map rows are not all the same length")

    if not (MIN_WIDTH <= width <= MAX_WIDTH and MIN_HEIGHT <= height <= MAX_HEIGHT):
        raise ValueError(f"a map must be 10x10 to 16x12, this one is {width}x{height}")

    # Create the grid array and fill it with tile values
    grid = np.empty((height, width), dtype=np.int8)

    for row, line in enumerate(lines):
        for col, char in enumerate(line):
            if char not in CHAR_TO_TILE:
                raise ValueError(f"unknown character {char!r} at row {row}, col {col}")
            grid[row, col] = CHAR_TO_TILE[char]

    # Make sure that there is only one entrance and one painting
    # Check that the entrance is on the edge of the map
    entrance = _only_cell(grid, Tile.ENTRANCE_EXIT, "entrance")

    if entrance[0] not in (0, height - 1) and entrance[1] not in (0, width - 1):
        raise ValueError(f"the entrance at {entrance} is not on the edge")

    painting = _only_cell(grid, Tile.PAINTING, "painting")

    # Make sure the painting is reachable from the entrance
    # and meets the minimum distance requirement
    from_entrance = bfs_distances(grid, entrance)
    painting_distance = int(from_entrance[painting])

    if painting_distance < 0:
        raise ValueError("the painting cannot be reached from the entrance")

    if painting_distance < painting_min_distance:
        raise ValueError(
            f"the painting is {painting_distance} steps from the entrance, "
            f"it must be at least {painting_min_distance}"
        )

    hall_alarms = tuple((int(r), int(c)) for r, c in np.argwhere(grid == Tile.ALARM))

    # Find the furthest floor cell from the painting
    guard_start = furthest_floor_cell(
        grid, from_entrance, bfs_distances(grid, painting)
    )

    if guard_start is None:
        raise ValueError("the map has no floor cells for the guard to start on")

    grid.flags.writeable = False

    return GridMap(grid, entrance, painting, (painting, *hall_alarms), guard_start)


def load_map(path: str | Path, painting_min_distance: int) -> GridMap:
    """
    Load a map file from disk.

    Parameters:
        path: Path to the map file.
        painting_min_distance: Minimum distance from entrance to painting.

    Returns:
        A GridMap object representing the parsed map.

    Raises:
        ValueError: If the map is invalid or does not meet the requirements.
        FileNotFoundError: If the map file is not found.
    """
    return parse_map(Path(path).read_text(), painting_min_distance)


def load_baseline_map(painting_min_distance: int) -> GridMap:
    """
    Load the fixed 10x10 baseline map that ships with the package.

    Parameters:
        painting_min_distance: Minimum distance from entrance to painting.

    Returns:
        A GridMap object representing the parsed baseline map.

    Raises:
        ValueError: If the map is invalid or does not meet the requirements.
        FileNotFoundError: If the baseline map file is not found.
    """

    text = resources.files("heist_env.maps").joinpath("baseline.txt").read_text()
    return parse_map(text, painting_min_distance)
