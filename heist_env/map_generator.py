"""Random training maps for the heist environment, one per seed."""

from typing import Optional, Sequence

import numpy as np

from heist_env.alarms import alarm_radius, alarm_zone, check_zones_disjoint
from heist_env.grid_map import GridMap, bfs_distances, map_to_text, parse_map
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
    # Create the grid array and fill it with tile values
    grid = np.empty((height, width), dtype=np.int8)
    grid.fill(Tile.FLOOR)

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

    # Convert 1D indices to 2D coordinates and set them to walls
    for index in wall_indices:
        row = (index // (width - 2)) + 1
        col = (index % (width - 2)) + 1
        grid[row, col] = Tile.WALL


def _place_entrance(
    rng: np.random.Generator, grid: np.ndarray
) -> Optional[tuple[int, int]]:
    """
    Put the entrance on a random border cell (not a corner) that neighbours a
    floor cell, in place.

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


def _place_painting(
    rng: np.random.Generator,
    grid: np.ndarray,
    distances: np.ndarray,
    painting_min_distance: int,
) -> bool:
    """
    Put the painting on a random floor cell at least painting_min_distance BFS
    steps from the entrance, in place.

    Parameters:
        rng: The generator's random number generator.
        grid: 2D array of Tile values, changed in place.
        distances: BFS distances from the entrance, or -1 if unreachable.
        painting_min_distance: Minimum BFS steps from the entrance to the painting.

    Returns:
        True if the painting was placed, False if no cell is far enough.
    """
    height, width = grid.shape

    painting_candidates = [
        (row, col)
        for row in range(height)
        for col in range(width)
        if grid[row, col] == Tile.FLOOR and distances[row, col] >= painting_min_distance
    ]

    if not painting_candidates:
        return False

    painting_choice = rng.integers(0, len(painting_candidates))
    painting = painting_candidates[painting_choice]
    grid[painting] = Tile.PAINTING

    return True


def _place_hall_alarms(
    rng: np.random.Generator,
    grid: np.ndarray,
    distances: np.ndarray,
    n_max_hall_alarms: int,
) -> None:
    """
    Put 0 to n_max_hall_alarms hall alarms on random reachable floor cells, in
    place.

    Parameters:
        rng: The generator's random number generator.
        grid: 2D array of Tile values, changed in place.
        distances: BFS distances from the entrance, or -1 if unreachable.
        painting_min_distance: Minimum BFS steps from the entrance to an alarm.
        n_max_hall_alarms: Most hall alarms on a map.
    """
    height, width = grid.shape

    num_alarms = rng.integers(0, n_max_hall_alarms + 1)
    alarm_candidates = [
        (row, col)
        for row in range(height)
        for col in range(width)
        if grid[row, col] == Tile.FLOOR and distances[row, col] >= 0
    ]

    for _ in range(num_alarms):
        if not alarm_candidates:
            break  # No more valid candidates for alarms

        alarm_choice = rng.integers(0, len(alarm_candidates))
        alarm = alarm_candidates[alarm_choice]
        grid[alarm] = Tile.ALARM
        alarm_candidates.remove(alarm)


def _validate_map(
    grid: np.ndarray,
    *,
    painting_min_distance: int,
    min_map_size: Sequence[int],
    max_map_size: Sequence[int],
    n_max_hall_alarms: int,
    alarm_radius_small: int,
    alarm_radius_large: int,
    alarm_radius_max_side: int,
) -> GridMap:
    """
    Check a generated grid with the loader and the alarm-zone rule.

    Parameters:
        grid: 2D array of Tile values.
        painting_min_distance: Minimum BFS steps from the entrance to the painting.
        min_map_size: Smallest allowed (width, height).
        max_map_size: Largest allowed (width, height).
        n_max_hall_alarms: Most hall alarms on a map.
        alarm_radius_small: Zone radius when both sides are alarm_radius_max_side
            or less.
        alarm_radius_large: Zone radius for wider maps.
        alarm_radius_max_side: The largest side that still gets the small radius.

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
    radius = alarm_radius(
        grid_map.width,
        grid_map.height,
        small=alarm_radius_small,
        large=alarm_radius_large,
        max_side=alarm_radius_max_side,
    )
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
    alarm_radius_small: int,
    alarm_radius_large: int,
    alarm_radius_max_side: int,
    max_wall_density: float,
    map_generation_attempts: int,
) -> GridMap:
    """
    Generate a random training map from a seed. The same seed always gives the
    same map.

    The map has a wall ring around the edge and random interior walls, one
    entrance on the border, one painting at least painting_min_distance BFS steps
    from the entrance, and 0 to n_max_hall_alarms hall alarms. No two alarm zones
    (the painting's included) share a cell. A map that breaks any rule is thrown
    away and a new one is drawn, up to map_generation_attempts times.

    The keyword names match configs/env/heist.yaml, so the environment can pass
    the config keys straight in.

    Parameters:
        seed: The seed for this map.
        painting_min_distance: Minimum BFS steps from the entrance to the painting.
        min_map_size: Smallest allowed (width, height).
        max_map_size: Largest allowed (width, height).
        n_max_hall_alarms: Most hall alarms on a map.
        alarm_radius_small: Zone radius when both sides are alarm_radius_max_side
            or less.
        alarm_radius_large: Zone radius for wider maps.
        alarm_radius_max_side: The largest side that still gets the small radius.
        max_wall_density: Largest share of interior cells that can be wall.
        map_generation_attempts: How many maps to draw before giving up.

    Returns:
        A GridMap with guard_start None, so the guard spawns at random.

    Raises:
        RuntimeError: If no valid map was found in map_generation_attempts tries.
    """
    # One rng for every attempt, so the seed alone decides the map
    rng = np.random.default_rng(seed)

    for attempt in range(map_generation_attempts):
        # Draw a random size and build a walled grid with random interior walls
        width, height = _random_size(rng, min_map_size, max_map_size)
        grid = _walled_grid(width, height)
        _add_interior_walls(rng, grid, max_wall_density)

        # Place the entrance, painting, and hall alarms, then validate the map
        entrance = _place_entrance(rng, grid)
        if entrance is None:
            continue  # No valid entrance found, try again

        distances = bfs_distances(grid, entrance)

        if not _place_painting(rng, grid, distances, painting_min_distance):
            continue  # No valid painting spot found, try again

        _place_hall_alarms(rng, grid, distances, n_max_hall_alarms)

        try:
            return _validate_map(
                grid,
                painting_min_distance=painting_min_distance,
                min_map_size=min_map_size,
                max_map_size=max_map_size,
                n_max_hall_alarms=n_max_hall_alarms,
                alarm_radius_small=alarm_radius_small,
                alarm_radius_large=alarm_radius_large,
                alarm_radius_max_side=alarm_radius_max_side,
            )
        except ValueError as e:
            print(f"Attempt {attempt + 1}: Map validation failed with error: {e}")
            continue  # Invalid map, try again

    raise RuntimeError(
        f"Failed to generate a valid map after "
        f"{map_generation_attempts} attempts with seed {seed}."
    )


if __name__ == "__main__":
    # Example usage
    seed = 42
    painting_min_distance = 5
    min_map_size = (10, 10)
    max_map_size = (16, 12)
    n_max_hall_alarms = 3
    alarm_radius_small = 1
    alarm_radius_large = 2
    alarm_radius_max_side = 7
    max_wall_density = 0.2
    map_generation_attempts = 1000

    generated_map = generate_map(
        seed,
        painting_min_distance=painting_min_distance,
        min_map_size=min_map_size,
        max_map_size=max_map_size,
        n_max_hall_alarms=n_max_hall_alarms,
        alarm_radius_small=alarm_radius_small,
        alarm_radius_large=alarm_radius_large,
        alarm_radius_max_side=alarm_radius_max_side,
        max_wall_density=max_wall_density,
        map_generation_attempts=map_generation_attempts,
    )

    print("Generated Map:")
    print(map_to_text(generated_map.grid))
