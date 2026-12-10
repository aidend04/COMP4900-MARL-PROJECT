"""
GridMap and the map rules: parsing and checking map files, BFS distances,
reachability, and the baseline map's fixed guard start.
"""

from collections import deque
from dataclasses import dataclass, replace
from functools import lru_cache
from importlib import resources
from pathlib import Path
from types import MappingProxyType
from typing import Optional, Sequence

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

# Tile type to map character, the inverse of CHAR_TO_TILE. PADDING has no
# character: padding is never written in a map file.
TILE_TO_CHAR = MappingProxyType({tile: char for char, tile in CHAR_TO_TILE.items()})

# Up, down, left, right as (row, col) steps.
MOVES = ((-1, 0), (1, 0), (0, -1), (0, 1))


@dataclass(frozen=True)
class GridMap:
    """
    A loaded map. Every position is (row, col).

    alarms lists every alarm, the painting's alarm first. The painting's alarm
    sits on the painting cell, which stays PAINTING in the grid.

    guard_start is set only on the baseline map. On every other map it is None,
    and the guard spawns at random at least D_min steps from the entrance.
    """

    grid: np.ndarray
    entrance: tuple[int, int]
    painting: tuple[int, int]
    alarms: tuple[tuple[int, int], ...]
    guard_start: Optional[tuple[int, int]] = None

    def __post_init__(self) -> None:
        """
        Check that the map has exactly one alarm on the painting cell, listed
        first. The loader always adds it; this check also covers maps built
        without the loader, such as the random map generator's.

        Raises:
            ValueError: If alarms is empty, its first entry is not the painting,
                or the painting appears in it more than once.
        """

        if not self.alarms:
            raise ValueError(
                "the map has no alarms, it must at least have the painting's alarm"
            )

        if self.alarms[0] != self.painting:
            raise ValueError(
                f"the painting's alarm is at {self.painting}, "
                f"but alarms[0] is {self.alarms[0]}"
            )

        elif self.painting in self.alarms[1:]:
            raise ValueError(
                f"the painting's alarm is at {self.painting}, "
                f"but it also appears more than once in alarms[1:]"
            )

    # Override == and hash so GridMap is comparable and hashable (np.ndarray is not).
    def _positions(self) -> tuple:
        """The fields besides the grid that make two maps equal."""
        return (self.entrance, self.painting, self.alarms, self.guard_start)

    def __eq__(self, other: object) -> bool:
        """Equal when the grids and every position match (numpy grids need it)."""
        if not isinstance(other, GridMap):
            return NotImplemented
        return (
            np.array_equal(self.grid, other.grid)
            and self._positions() == other._positions()
        )

    def __hash__(self) -> int:
        """Hash the grid's bytes and the positions, to match __eq__."""
        return hash((self.grid.shape, self.grid.tobytes(), self._positions()))

    @property
    def width(self) -> int:
        """The map's width in cells (unpadded)."""
        return self.grid.shape[1]

    @property
    def height(self) -> int:
        """The map's height in cells (unpadded)."""
        return self.grid.shape[0]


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


def all_walkable_reachable(grid: np.ndarray, from_entrance: np.ndarray) -> bool:
    """
    Return whether every walkable cell (floor, the entrance, the painting and
    hall alarms) can be reached from the entrance.

    Walls can cut off pockets of floor. The guard patrols one cell at a time,
    so it could never cover a cut-off floor cell, and no agent could ever get
    there either. parse_map rejects such a map, and the random map generator
    uses this to throw one away.

    Moved here from map_generator.py, where it was _all_floor_reachable and
    checked floor cells only. That was enough for the generator, which calls
    it before the painting and alarms are placed, but a map file can cut off a
    hall alarm or other walkable cell too. It lives here so parse_map can use
    it: map_generator.py imports this file, so the other way round would be a
    circular import.

    Parameters:
        grid: 2D array of Tile values.
        from_entrance: BFS distances from the entrance, or -1 if unreachable.

    Returns:
        True if no walkable cell has a distance of -1.
    """
    # is_walkable checks one tile at a time, so np.vectorize runs it on every
    # cell and gives back a True/False grid: True where a cell is walkable.
    # The map fails if any cell is both walkable and unreachable (-1).
    walkable = np.vectorize(is_walkable)(grid)
    return not np.any(walkable & (from_entrance < 0))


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


def map_to_text(grid: np.ndarray) -> str:
    """
    Write a grid as map-file text, the inverse of parse_map's reading step.

    The random map generator uses it to check its maps with parse_map, and it is
    handy for printing a map while debugging.

    Parameters:
        grid: 2D array of Tile values, with no PADDING cells.

    Returns:
        One line per row, one character per cell (see CHAR_TO_TILE), rows joined
        by newlines.

    Raises:
        ValueError: If a cell has no map character (ie. PADDING).
    """

    result = []

    for row in grid:
        line = ""
        for cell in row:
            if cell not in TILE_TO_CHAR:
                raise ValueError(f"unknown tile value {cell} in grid")

            line += TILE_TO_CHAR[cell]

        result.append(line)

    return "\n".join(result)


def parse_map(
    text: str,
    painting_min_distance: int,
    min_map_size: Sequence[int],
    max_map_size: Sequence[int],
    n_max_hall_alarms: int,
    alarm_radius_small: int,
    alarm_radius_large: int,
    alarm_radius_max_side: int,
    guard_spawn_min_distance: int,
) -> GridMap:
    """
    Build a GridMap from map-file text, checking every map rule.

    Parameters:
        text: The map file text.
        painting_min_distance: Minimum distance from entrance to painting.
        min_map_size: Smallest allowed (width, height).
        max_map_size: Largest allowed (width, height).
        n_max_hall_alarms: Maximum number of hall alarms allowed.
        alarm_radius_small, alarm_radius_large, alarm_radius_max_side: The
            config's zone radius keys, which give this map's zone radius
            through alarm_radius, for the zone-overlap check.
        guard_spawn_min_distance: D_min, the fewest BFS steps from the entrance
            to a cell the guard may spawn on. The map needs at least one.

    Returns:
        A GridMap object representing the parsed map.
    """

    # Read the map text. Blank lines are trimmed from the start and end only, so a
    # blank line between rows fails the row-length check instead of vanishing.
    lines = [line.rstrip() for line in text.splitlines()]

    while lines and not lines[0]:
        lines.pop(0)
    while lines and not lines[-1]:
        lines.pop()

    if not lines:
        raise ValueError("the map is empty")

    width, height = len(lines[0]), len(lines)

    if any(len(line) != width for line in lines):
        raise ValueError("map rows are not all the same length")

    # Check that the map is within the allowed size limits.
    (min_width, min_height), (max_width, max_height) = min_map_size, max_map_size

    if not (min_width <= width <= max_width and min_height <= height <= max_height):
        raise ValueError(
            f"a map must be {min_width}x{min_height} to {max_width}x{max_height}, "
            f"this one is {width}x{height}"
        )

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

    # Every walkable cell must be reachable too: walls may not cut off a
    # pocket that no agent could enter and the guard could never patrol.
    if not all_walkable_reachable(grid, from_entrance):
        raise ValueError("a walkable cell cannot be reached from the entrance")

    if painting_distance < painting_min_distance:
        raise ValueError(
            f"the painting is {painting_distance} steps from the entrance, "
            f"it must be at least {painting_min_distance}"
        )

    hall_alarms = tuple((int(r), int(c)) for r, c in np.argwhere(grid == Tile.ALARM))

    # A map has 0 to N_max hall alarms; the painting's alarm is not counted.
    if len(hall_alarms) > n_max_hall_alarms:
        raise ValueError(
            f"the map has {len(hall_alarms)} hall alarms, "
            f"it must have at most {n_max_hall_alarms}"
        )

    # No two alarm zones may share a cell, the painting's alarm included. This
    # uses the zone functions from alarms.py. They are imported here, inside
    # the function, not at the top of the file: alarms.py imports this file, so
    # a top-of-file import would go round in a circle. By the time parse_map
    # runs, both files are fully loaded, so importing here is safe.
    from heist_env.alarms import alarm_radius, alarm_zone, check_zones_disjoint

    # The zone radius depends on the map's size (r = 1 up to 12 wide, else 2).
    radius = alarm_radius(
        width,
        height,
        small=alarm_radius_small,
        large=alarm_radius_large,
        max_side=alarm_radius_max_side,
    )

    # One zone per alarm, the painting's first, in the same order as the
    # GridMap's alarm list. check_zones_disjoint raises the ValueError itself.
    zones = [alarm_zone(grid, alarm, radius) for alarm in (painting, *hall_alarms)]
    check_zones_disjoint(zones)

    # The guard needs at least one floor cell to spawn on, far enough from the
    # entrance. This uses guard_spawn_cells, imported here for the same
    # reason as the alarms import above: guard.py imports this file.
    from heist_env.guard import guard_spawn_cells

    # guard_spawn_cells gives an array with one (row, col) per spawn cell. Use
    # len() to see if it is empty: `not` on a numpy array with more than one
    # number raises an error instead of answering.
    spawn_cells = guard_spawn_cells(grid, from_entrance, guard_spawn_min_distance)
    if len(spawn_cells) == 0:
        raise ValueError(
            "the map has no guard spawn cell: no floor cell is at least "
            f"guard_spawn_min_distance = {guard_spawn_min_distance} steps from "
            "the entrance"
        )

    grid.flags.writeable = False

    return GridMap(grid, entrance, painting, (painting, *hall_alarms))


def load_map(
    path: str | Path,
    painting_min_distance: int,
    min_map_size: Sequence[int],
    max_map_size: Sequence[int],
    n_max_hall_alarms: int,
    alarm_radius_small: int,
    alarm_radius_large: int,
    alarm_radius_max_side: int,
    guard_spawn_min_distance: int,
) -> GridMap:
    """
    Load a map file from disk.

    Parameters:
        path: Path to the map file.
        painting_min_distance: Minimum distance from entrance to painting.
        min_map_size: Smallest allowed (width, height).
        max_map_size: Largest allowed (width, height).
        n_max_hall_alarms: Maximum number of hall alarms allowed.
        alarm_radius_small, alarm_radius_large, alarm_radius_max_side: The
            config's zone radius keys, which give this map's zone radius
            through alarm_radius, for the zone-overlap check.
        guard_spawn_min_distance: D_min, the fewest BFS steps from the entrance
            to a cell the guard may spawn on. The map needs at least one.

    Returns:
        A GridMap object representing the parsed map.

    Raises:
        ValueError: If the map is invalid or does not meet the requirements.
        FileNotFoundError: If the map file is not found.
    """
    # utf-8-sig reads the same on every platform
    text = Path(path).read_text(encoding="utf-8-sig")
    return parse_map(
        text,
        painting_min_distance,
        min_map_size,
        max_map_size,
        n_max_hall_alarms,
        alarm_radius_small,
        alarm_radius_large,
        alarm_radius_max_side,
        guard_spawn_min_distance,
    )


def load_baseline_map(
    painting_min_distance: int,
    min_map_size: Sequence[int],
    max_map_size: Sequence[int],
    n_max_hall_alarms: int,
    alarm_radius_small: int,
    alarm_radius_large: int,
    alarm_radius_max_side: int,
    guard_spawn_min_distance: int,
) -> GridMap:
    """
    Load the fixed 10x10 baseline map that ships with the package.

    The map is parsed once per set of limits and then reused, which is safe
    because a GridMap and its grid are read-only.

    Parameters:
        painting_min_distance: Minimum distance from entrance to painting.
        min_map_size: Smallest allowed (width, height).
        max_map_size: Largest allowed (width, height).
        n_max_hall_alarms: Maximum number of hall alarms allowed.
        alarm_radius_small, alarm_radius_large, alarm_radius_max_side: The
            config's zone radius keys, which give this map's zone radius
            through alarm_radius, for the zone-overlap check.
        guard_spawn_min_distance: D_min, the fewest BFS steps from the entrance
            to a cell the guard may spawn on. The map needs at least one.

    Returns:
        A GridMap object representing the parsed baseline map.

    Raises:
        ValueError: If the map is invalid or does not meet the requirements.
        FileNotFoundError: If the baseline map file is not found.
    """
    # Hydra passes lists, which cannot be cache keys, so turn them into tuples
    return _load_baseline_map(
        painting_min_distance,
        tuple(min_map_size),
        tuple(max_map_size),
        n_max_hall_alarms,
        alarm_radius_small,
        alarm_radius_large,
        alarm_radius_max_side,
        guard_spawn_min_distance,
    )


@lru_cache
def _load_baseline_map(
    painting_min_distance: int,
    min_map_size: tuple[int, int],
    max_map_size: tuple[int, int],
    n_max_hall_alarms: int,
    alarm_radius_small: int,
    alarm_radius_large: int,
    alarm_radius_max_side: int,
    guard_spawn_min_distance: int,
) -> GridMap:
    """load_baseline_map's cached body: its arguments must be hashable."""
    baseline = resources.files("heist_env.maps").joinpath("baseline.txt")
    text = baseline.read_text(encoding="utf-8-sig")
    grid_map = parse_map(
        text,
        painting_min_distance,
        min_map_size,
        max_map_size,
        n_max_hall_alarms,
        alarm_radius_small,
        alarm_radius_large,
        alarm_radius_max_side,
        guard_spawn_min_distance,
    )

    # Only the baseline map has a fixed guard start: the floor cell furthest from
    # both the entrance and the painting
    guard_start = furthest_floor_cell(
        grid_map.grid,
        bfs_distances(grid_map.grid, grid_map.entrance),
        bfs_distances(grid_map.grid, grid_map.painting),
    )

    if guard_start is None:
        raise ValueError("the map has no floor cells for the guard to start on")

    return replace(grid_map, guard_start=guard_start)
