"""The scripted guard: where it spawns at the start of an episode."""

import numpy as np

from heist_env.grid_map import GridMap
from heist_env.grid_map import bfs_distances
from heist_env.tiles import Tile


def guard_spawn_cells(
    grid: np.ndarray, from_entrance: np.ndarray, guard_spawn_min_distance: int
) -> np.ndarray:
    """
    Return every cell the guard may spawn on: a FLOOR cell at least
    guard_spawn_min_distance BFS steps from the entrance.

    Only FLOOR counts. The entrance, the painting and hall alarm cells are
    walkable but are not spawn cells, and neither is a floor cell the entrance
    cannot reach. The random map generator uses this to reject a map with no
    spawn cell, and spawn_guard uses it to pick one, so the rule lives here once.

    Parameters:
        grid: 2D array of Tile values.
        from_entrance: BFS distances from the entrance, or -1 if unreachable,
            from bfs_distances.
        guard_spawn_min_distance: D_min, the fewest BFS steps from the entrance.

    Returns:
        Array of shape (n, 2), one (row, col) per spawn cell in row-major order.
        Shape (0, 2) when there is none.
    """

    # Mask cells that are FLOOR and at least min distance from entrance
    mask = (grid == Tile.FLOOR) & (from_entrance >= guard_spawn_min_distance)

    return np.argwhere(mask)


def spawn_guard(
    rng: np.random.Generator, grid_map: GridMap, guard_spawn_min_distance: int
) -> tuple[int, int]:
    """
    Pick the guard's starting cell for a new episode.

    On the baseline map the guard always starts on grid_map.guard_start (the
    floor cell furthest from both the entrance and the painting). On every other
    map it spawns on a random spawn cell from guard_spawn_cells.

    Parameters:
        rng: The environment's random number generator.
        grid_map: The episode's map.
        guard_spawn_min_distance: D_min, the fewest BFS steps from the entrance.

    Returns:
        (row, col) of the guard's starting cell, as Python ints.

    Raises:
        ValueError: If the map has no fixed start and no spawn cell.
    """

    if grid_map.guard_start is not None:
        return grid_map.guard_start

    # Calculate BFS distances from the entrance
    from_entrance = bfs_distances(grid_map.grid, grid_map.entrance)
    spawn_cells = guard_spawn_cells(
        grid_map.grid, from_entrance, guard_spawn_min_distance
    )

    if len(spawn_cells) == 0:
        raise ValueError(
            "No cells on map meet guard_spawn_min_distance "
            f"requirement {guard_spawn_min_distance} steps from entrance."
        )

    # Pick a random spawn cell
    index = rng.integers(0, len(spawn_cells))
    row, col = spawn_cells[index]

    return int(row), int(col)
