"""The scripted guard: where it spawns at the start of an episode."""

import numpy as np

from heist_env.grid_map import GridMap
from heist_env.grid_map import bfs_distances  # noqa: F401 (remove with the TODO)
from heist_env.tiles import Tile  # noqa: F401 (remove with the TODO)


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
    # TODO (Ethan, Spawn Generation Logic):
    # 1. Build a boolean mask of cells that are FLOOR and whose distance is at
    #    least guard_spawn_min_distance. A distance of -1 (unreachable) is below
    #    any D_min in the tunable range (4 to 8), so the >= check drops it too.
    # 2. Return the positions of the True cells. _place_painting in
    #    map_generator.py does the same with np.argwhere, which also gives the
    #    (0, 2) shape when no cell matches.
    raise NotImplementedError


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
    # TODO (Ethan, Spawn Generation Logic):
    # 1. If grid_map.guard_start is set (the baseline map), return it and do not
    #    touch rng.
    # 2. Otherwise get the BFS distances from grid_map.entrance with
    #    bfs_distances, and the candidates with guard_spawn_cells.
    # 3. No candidates: raise ValueError naming guard_spawn_min_distance. A
    #    generated map always has one (generate_map rejects maps without), but a
    #    hand-made evaluation map might not.
    # 4. Pick one with rng.integers(0, len(candidates)) (the high end is
    #    excluded) and return it as a tuple of Python ints, like _place_painting.
    raise NotImplementedError
