"""Random training maps for the heist environment, one per seed."""

from typing import Optional, Sequence

import numpy as np

from heist_env.alarms import alarm_radius, alarm_zone, check_zones_disjoint
from heist_env.grid_map import GridMap, bfs_distances, map_to_text, parse_map
from heist_env.guard import guard_spawn_cells  # noqa: F401 (remove with the TODO)
from heist_env.tiles import Tile


def _random_size(
    rng: np.random.Generator,
    min_map_size: Sequence[int],
    max_map_size: Sequence[int],
) -> tuple[int, int]:
    """
    Draw a random map size, both bounds inclusive.

    Parameters:
        rng: The generator's random number generator.
        min_map_size: Smallest allowed (width, height).
        max_map_size: Largest allowed (width, height).

    Returns:
        (width, height) of the map.
    """
    # rng.integers excludes its high end, so add 1 to include the max size
    width = int(rng.integers(min_map_size[0], max_map_size[0] + 1))
    height = int(rng.integers(min_map_size[1], max_map_size[1] + 1))

    return width, height


def _walled_grid(width: int, height: int) -> np.ndarray:
    """
    Build a grid of floor with the outer ring set to walls.

    Parameters:
        width: Map width in cells.
        height: Map height in cells.

    Returns:
        2D array of Tile values, shape (height, width).
    """
    # Create the grid array, all floor
    grid = np.full((height, width), Tile.FLOOR, dtype=np.int8)

    # Set the outer ring to walls
    grid[0, :] = Tile.WALL
    grid[-1, :] = Tile.WALL
    grid[:, 0] = Tile.WALL
    grid[:, -1] = Tile.WALL

    return grid


def _add_interior_walls(
    rng: np.random.Generator, grid: np.ndarray, max_wall_density: float
) -> None:
    """
    Set a random share of the interior cells to walls, in place.

    Parameters:
        rng: The generator's random number generator.
        grid: 2D array of Tile values, changed in place.
        max_wall_density: Largest share of interior cells that can be wall.
    """
    height, width = grid.shape
    interior_cells = (height - 2) * (width - 2)

    # Random density between 0 and max_wall_density
    wall_density = rng.uniform(0, max_wall_density)

    # Number of walls to place based on density
    num_walls = int(interior_cells * wall_density)

    # Randomly select indices for walls
    wall_indices = rng.choice(interior_cells, size=num_walls, replace=False)

    # The interior is a view of grid, so setting its flat indices sets the walls
    interior = grid[1:-1, 1:-1]
    interior.flat[wall_indices] = Tile.WALL


def _place_entrance(
    rng: np.random.Generator, grid: np.ndarray
) -> Optional[tuple[int, int]]:
    """
    Put the entrance on a random border cell (not a corner) whose one inward
    neighbour is floor, in place.

    Parameters:
        rng: The generator's random number generator.
        grid: 2D array of Tile values, changed in place.

    Returns:
        (row, col) of the entrance, or None if no border cell neighbours floor.
    """
    height, width = grid.shape

    top_border = [(0, col) for col in range(1, width - 1) if grid[1, col] == Tile.FLOOR]
    bottom_border = [
        (height - 1, col)
        for col in range(1, width - 1)
        if grid[height - 2, col] == Tile.FLOOR
    ]
    left_border = [
        (row, 0) for row in range(1, height - 1) if grid[row, 1] == Tile.FLOOR
    ]
    right_border = [
        (row, width - 1)
        for row in range(1, height - 1)
        if grid[row, width - 2] == Tile.FLOOR
    ]

    # Choose a random cell from all the borders for the entrance
    valid_cells = top_border + bottom_border + left_border + right_border

    if not valid_cells:
        return None

    choice = rng.integers(0, len(valid_cells))
    entrance = valid_cells[choice]
    grid[entrance] = Tile.ENTRANCE_EXIT

    return entrance


def _all_floor_reachable(grid: np.ndarray, distances: np.ndarray) -> bool:
    """
    Return whether every floor cell can be reached from the entrance.

    Random interior walls can cut off pockets of floor. The guard patrols one
    cell at a time, so it could never cover a cut-off floor cell.

    Parameters:
        grid: 2D array of Tile values.
        distances: BFS distances from the entrance, or -1 if unreachable.

    Returns:
        True if no floor cell has a distance of -1.
    """
    return not np.any((grid == Tile.FLOOR) & (distances < 0))


def _place_painting(
    rng: np.random.Generator,
    grid: np.ndarray,
    distances: np.ndarray,
    painting_min_distance: int,
) -> Optional[tuple[int, int]]:
    """
    Put the painting on a random floor cell at least painting_min_distance BFS
    steps from the entrance, in place.

    Parameters:
        rng: The generator's random number generator.
        grid: 2D array of Tile values, changed in place.
        distances: BFS distances from the entrance, or -1 if unreachable.
        painting_min_distance: Minimum BFS steps from the entrance to the painting.

    Returns:
        (row, col) of the painting, or None if no cell is far enough.
    """
    painting_candidates = np.argwhere(
        (grid == Tile.FLOOR) & (distances >= painting_min_distance)
    )

    if len(painting_candidates) == 0:
        return None

    painting_choice = rng.integers(0, len(painting_candidates))
    row, col = painting_candidates[painting_choice]
    painting = (int(row), int(col))
    grid[painting] = Tile.PAINTING

    return painting


def _place_hall_alarms(
    rng: np.random.Generator,
    grid: np.ndarray,
    distances: np.ndarray,
    painting: tuple[int, int],
    radius: int,
    n_max_hall_alarms: int,
) -> None:
    """
    Put 0 to n_max_hall_alarms hall alarms on random reachable floor cells, in
    place, so that no two alarm zones share a cell (the painting's included).

    The candidates are tried in a random order. A cell whose zone is disjoint
    from the zones already placed gets an alarm, and a cell that overlaps one is
    skipped. If the candidates run out first, the map keeps the alarms placed so
    far.

    Parameters:
        rng: The generator's random number generator.
        grid: 2D array of Tile values, changed in place.
        distances: BFS distances from the entrance, or -1 if unreachable.
        painting: (row, col) of the painting, whose alarm is already on the map.
        radius: The zone radius r, from alarm_radius.
        n_max_hall_alarms: Most hall alarms on a map.
    """
    num_alarms = rng.integers(0, n_max_hall_alarms + 1)
    alarm_candidates = np.argwhere((grid == Tile.FLOOR) & (distances >= 0))

    # An ALARM cell is walkable and not a wall, so placing an alarm never
    # changes the zones already placed
    zones = [alarm_zone(grid, painting, radius)]

    for index in rng.permutation(len(alarm_candidates)):
        # The painting's zone is zones[0], so stop at num_alarms + 1 zones
        if len(zones) > num_alarms:
            break

        alarm = tuple(map(int, alarm_candidates[index]))
        zone = alarm_zone(grid, alarm, radius)

        try:
            check_zones_disjoint(zones + [zone])
        except ValueError:
            continue  # Overlaps a placed zone, try another cell

        grid[alarm] = Tile.ALARM
        zones.append(zone)


def _validate_map(
    grid: np.ndarray,
    *,
    painting_min_distance: int,
    min_map_size: Sequence[int],
    max_map_size: Sequence[int],
    n_max_hall_alarms: int,
    radius: int,
) -> GridMap:
    """
    Check a generated grid with the loader and the alarm-zone rule.

    Parameters:
        grid: 2D array of Tile values.
        painting_min_distance: Minimum BFS steps from the entrance to the painting.
        min_map_size: Smallest allowed (width, height).
        max_map_size: Largest allowed (width, height).
        n_max_hall_alarms: Most hall alarms on a map.
        radius: The zone radius r, from alarm_radius.

    Returns:
        The GridMap built by parse_map.

    Raises:
        ValueError: If the map breaks a map rule or two alarm zones overlap.
    """
    grid_map = parse_map(
        map_to_text(grid),
        painting_min_distance=painting_min_distance,
        min_map_size=min_map_size,
        max_map_size=max_map_size,
        n_max_hall_alarms=n_max_hall_alarms,
    )

    # Check alarm zones are disjoint
    zones = [alarm_zone(grid_map.grid, alarm, radius) for alarm in grid_map.alarms]

    # Raise ValueError if any two zones overlap
    check_zones_disjoint(zones)

    return grid_map


def generate_map(
    seed: int,
    *,
    painting_min_distance: int,
    min_map_size: Sequence[int],
    max_map_size: Sequence[int],
    n_max_hall_alarms: int,
    guard_spawn_min_distance: int,
    alarm_radius_small: int,
    alarm_radius_large: int,
    alarm_radius_max_side: int,
    max_wall_density: float,
    map_generation_attempts: int,
) -> GridMap:
    """
    Generate a random training map from a seed. The same seed always gives the
    same map.

    The map has a wall ring around the edge and random interior walls that cut
    off no floor cell from the entrance, one entrance on the border, one painting
    at least painting_min_distance BFS steps from the entrance, and 0 to
    n_max_hall_alarms hall alarms. No two alarm zones
    (the painting's included) share a cell. At least one floor cell is
    guard_spawn_min_distance BFS steps or more from the entrance, so the guard
    can spawn. A map that breaks any rule is thrown away and a new one is drawn,
    up to map_generation_attempts times.

    The keyword names match configs/env/heist.yaml, so the environment can pass
    the config keys straight in.

    Parameters:
        seed: The seed for this map.
        painting_min_distance: Minimum BFS steps from the entrance to the painting.
        min_map_size: Smallest allowed (width, height).
        max_map_size: Largest allowed (width, height).
        n_max_hall_alarms: Most hall alarms on a map.
        guard_spawn_min_distance: D_min, the fewest BFS steps from the entrance
            to a cell the guard can spawn on.
        alarm_radius_small: Zone radius when both sides are alarm_radius_max_side
            or less.
        alarm_radius_large: Zone radius for wider maps.
        alarm_radius_max_side: The largest side that still gets the small radius.
        max_wall_density: Largest share of interior cells that can be wall.
        map_generation_attempts: How many maps to draw before giving up.

    Returns:
        A GridMap with guard_start None, so the guard spawns at random.

    Raises:
        ValueError: If max_wall_density is not in [0, 1).
        RuntimeError: If no valid map was found in map_generation_attempts tries.
    """
    # A share of 1 or more would wall in the whole interior
    if not 0 <= max_wall_density < 1:
        raise ValueError(f"max_wall_density must be in [0, 1), got {max_wall_density}")

    # One rng for every attempt, so the seed alone decides the map
    rng = np.random.default_rng(seed)

    for _ in range(map_generation_attempts):
        # Draw a random size and build a walled grid with random interior walls
        width, height = _random_size(rng, min_map_size, max_map_size)
        grid = _walled_grid(width, height)
        _add_interior_walls(rng, grid, max_wall_density)

        # Place the entrance, painting, and hall alarms, then validate the map
        entrance = _place_entrance(rng, grid)
        if entrance is None:
            continue  # No valid entrance found, try again

        distances = bfs_distances(grid, entrance)
        if not _all_floor_reachable(grid, distances):
            continue  # Walls cut off some floor, try again

        painting = _place_painting(rng, grid, distances, painting_min_distance)
        if painting is None:
            continue  # No valid painting spot found, try again

        radius = alarm_radius(
            width,
            height,
            small=alarm_radius_small,
            large=alarm_radius_large,
            max_side=alarm_radius_max_side,
        )
        _place_hall_alarms(rng, grid, distances, painting, radius, n_max_hall_alarms)

        # TODO (Ethan, Spawn Generation Logic): reject a map with no guard spawn
        # cell, like the painting step above.
        # 1. Call guard_spawn_cells with grid, distances and
        #    guard_spawn_min_distance. distances is still right: the painting and
        #    the alarms sit on walkable cells, so they change no BFS distance.
        # 2. If it returns no cells, `continue` to draw a new map. This attempt
        #    still counts against map_generation_attempts.
        # It runs after the alarms on purpose: an alarm placed on the only far
        # floor cell takes that cell away (an ALARM cell is not FLOOR).

        try:
            return _validate_map(
                grid,
                painting_min_distance=painting_min_distance,
                min_map_size=min_map_size,
                max_map_size=max_map_size,
                n_max_hall_alarms=n_max_hall_alarms,
                radius=radius,
            )
        except ValueError:
            continue  # Invalid map, try again

    raise RuntimeError(
        f"Failed to generate a valid map after "
        f"{map_generation_attempts} attempts with seed {seed}."
    )
