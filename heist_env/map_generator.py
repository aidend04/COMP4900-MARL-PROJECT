"""Random training maps for the heist environment, one per seed."""

from typing import Optional, Sequence

import numpy as np

from heist_env.alarms import (
    alarm_radius,
    alarm_zone,
    check_zones_disjoint,
    is_avoidable,
)
from heist_env.grid_map import (
    GridMap,
    all_walkable_reachable,
    bfs_distances,
    map_to_text,
    parse_map,
)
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


def _place_painting(
    rng: np.random.Generator,
    grid: np.ndarray,
    from_entrance: np.ndarray,
    painting_min_distance: int,
) -> Optional[tuple[int, int]]:
    """
    Put the painting on a random floor cell at least painting_min_distance BFS
    steps from the entrance, in place.

    Parameters:
        rng: The generator's random number generator.
        grid: 2D array of Tile values, changed in place.
        from_entrance: BFS distances from the entrance, or -1 if unreachable.
        painting_min_distance: Minimum BFS steps from the entrance to the painting.

    Returns:
        (row, col) of the painting, or None if no cell is far enough.
    """
    painting_candidates = np.argwhere(
        (grid == Tile.FLOOR) & (from_entrance >= painting_min_distance)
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
    from_entrance: np.ndarray,
    painting: tuple[int, int],
    radius: int,
    n_max_hall_alarms: int,
    hall_alarm_cap: Optional[int],
    min_hall_alarms: int = 0,
    placed_alarms: Sequence[tuple[int, int]] = (),
) -> None:
    """
    Put 0 to n_max_hall_alarms hall alarms on random reachable floor cells, in
    place, so that no two alarm zones share a cell (the painting's included).
    With a hall_alarm_cap, the most is the cap, not n_max_hall_alarms.

    The candidates are tried in a random order. A cell whose zone is disjoint
    from the zones already placed gets an alarm, and a cell that overlaps one is
    skipped. If the candidates run out first, the map keeps the alarms placed so
    far.

    Parameters:
        rng: The generator's random number generator.
        grid: 2D array of Tile values, changed in place.
        from_entrance: BFS distances from the entrance, or -1 if unreachable.
        painting: (row, col) of the painting, whose alarm is already on the map.
        radius: The zone radius r, from alarm_radius.
        n_max_hall_alarms: Most hall alarms on a map.
        hall_alarm_cap: A lower limit on hall alarms for this run, or None for
            n_max_hall_alarms. generate_map has already checked its range.
        min_hall_alarms: The fewest hall alarms to draw, 0 or 1. 1 when the
            map must have an unavoidable hall alarm, so no attempt is spent
            on a map with none. The candidates can still run out first.
        placed_alarms: Hall alarms already on the grid (the unavoidable one
            _place_unavoidable_alarm put there). They count toward the number
            drawn, and every new zone must be disjoint from theirs too.
    """
    # One draw whether or not there is a cap, so with no cap a seed gives the
    # same map it gave before the cap existed.
    most_alarms = n_max_hall_alarms if hall_alarm_cap is None else hall_alarm_cap
    num_alarms = rng.integers(min_hall_alarms, most_alarms + 1)
    alarm_candidates = np.argwhere((grid == Tile.FLOOR) & (from_entrance >= 0))

    # An ALARM cell is walkable and not a wall, so placing an alarm never
    # changes the zones already placed
    zones = [alarm_zone(grid, painting, radius)]

    # TODO (Ethan, unavoidable-alarm chokepoint): add the zone of each cell in
    # placed_alarms to zones, after the painting's. Nothing else changes: the
    # loop below already stops once there are num_alarms + 1 zones, so a placed
    # alarm counts toward num_alarms, and the placed cell is ALARM, not FLOOR,
    # so alarm_candidates (built above) already leaves it out. With
    # placed_alarms empty the function must draw exactly what it drew before,
    # or every seed's map changes. (No NotImplementedError here: every random
    # map goes through this function, and the old tests must keep passing.)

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


def _unavoidable_alarm_cells(
    grid: np.ndarray,
    entrance: tuple[int, int],
    painting: tuple[int, int],
    from_entrance: np.ndarray,
    radius: int,
    min_entrance_distance: int,
) -> list[tuple[int, int]]:
    """
    Return every cell where a hall alarm would be unavoidable and set back
    from the entrance: a reachable floor cell whose zone every path from the
    entrance to the painting enters, whose zone does not share a cell with the
    painting's, and whose nearest zone cell is at least min_entrance_distance
    BFS steps from the entrance.

    Parameters:
        grid: 2D array of Tile values, with the entrance and painting placed
            and no hall alarms yet. Not changed.
        entrance: (row, col) of the entrance.
        painting: (row, col) of the painting.
        from_entrance: BFS distances from the entrance, or -1 if unreachable.
        radius: The zone radius r, from alarm_radius.
        min_entrance_distance: The fewest BFS steps from the entrance to any
            cell of the zone.

    Returns:
        The cells as (row, col), in row-major order, so the generator's rng
        alone decides which one is picked. Empty if there are none.
    """
    # TODO (Ethan, unavoidable-alarm chokepoint):
    # 1. Work out the painting's zone once, with alarm_zone.
    # 2. Take the candidate cells the same way _place_hall_alarms does:
    #    np.argwhere((grid == Tile.FLOOR) & (from_entrance >= 0)). argwhere is
    #    already row-major. Turn each into a tuple of plain ints.
    # 3. For each cell, build its zone with alarm_zone(grid, cell, radius).
    # 4. Skip it if the zone's nearest cell is too close: the smallest
    #    from_entrance over the zone's cells is below min_entrance_distance.
    #    Every zone cell is walkable and so reachable, so no -1 can appear.
    #    Do this check first: it is a few lookups, and is_avoidable runs a BFS.
    # 5. Skip it if check_zones_disjoint([painting_zone, zone]) raises
    #    ValueError, so the painting's alarm and this one never overlap.
    # 6. Skip it if is_avoidable(grid, entrance, painting, zone) is True.
    # 7. Keep the rest, in order, and return them.
    raise NotImplementedError


def _place_unavoidable_alarm(
    rng: np.random.Generator,
    grid: np.ndarray,
    entrance: tuple[int, int],
    painting: tuple[int, int],
    from_entrance: np.ndarray,
    radius: int,
    min_entrance_distance: int,
) -> Optional[tuple[int, int]]:
    """
    Put one unavoidable hall alarm on a random cell from
    _unavoidable_alarm_cells, in place.

    Parameters:
        rng: The generator's random number generator.
        grid: 2D array of Tile values, changed in place.
        entrance: (row, col) of the entrance.
        painting: (row, col) of the painting.
        from_entrance: BFS distances from the entrance, or -1 if unreachable.
        radius: The zone radius r, from alarm_radius.
        min_entrance_distance: The fewest BFS steps from the entrance to any
            cell of the zone.

    Returns:
        (row, col) of the alarm, or None if no cell qualifies (the layout must
        be redrawn).
    """
    # TODO (Ethan, unavoidable-alarm chokepoint):
    # 1. Get the cells from _unavoidable_alarm_cells.
    # 2. If there are none, return None without drawing from rng.
    # 3. Pick one with a single rng.integers(0, len(cells)) draw (the high end
    #    is excluded), as _place_painting does.
    # 4. Set that cell to Tile.ALARM and return it.
    raise NotImplementedError


def _has_unavoidable_hall_alarm(grid_map: GridMap, radius: int) -> bool:
    """
    Return whether at least one hall alarm on a map is unavoidable: no path
    from the entrance to the painting stays out of its zone. The painting's
    own alarm does not count.

    Parameters:
        grid_map: A map that passed _validate_map.
        radius: The zone radius r, from alarm_radius.

    Returns:
        True if some hall alarm is unavoidable.
    """
    for alarm in grid_map.alarms[1:]:
        zone = alarm_zone(grid_map.grid, alarm, radius)
        if not is_avoidable(grid_map.grid, grid_map.entrance, grid_map.painting, zone):
            return True
    return False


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
    guard_spawn_min_distance: int,
) -> GridMap:
    """
    Check a generated grid with the loader, which checks every map rule,
    including that no two alarm zones overlap.

    Parameters:
        grid: 2D array of Tile values.
        painting_min_distance: Minimum BFS steps from the entrance to the painting.
        min_map_size: Smallest allowed (width, height).
        max_map_size: Largest allowed (width, height).
        n_max_hall_alarms: Most hall alarms on a map.
        alarm_radius_small, alarm_radius_large, alarm_radius_max_side: The
            config's zone radius keys, passed on to parse_map.
        guard_spawn_min_distance: D_min, passed on to parse_map.

    Returns:
        The GridMap built by parse_map.

    Raises:
        ValueError: If the map breaks a map rule or two alarm zones overlap.
    """
    return parse_map(
        map_to_text(grid),
        painting_min_distance=painting_min_distance,
        min_map_size=min_map_size,
        max_map_size=max_map_size,
        n_max_hall_alarms=n_max_hall_alarms,
        alarm_radius_small=alarm_radius_small,
        alarm_radius_large=alarm_radius_large,
        alarm_radius_max_side=alarm_radius_max_side,
        guard_spawn_min_distance=guard_spawn_min_distance,
    )


def generate_map(
    seed: int,
    *,
    painting_min_distance: int,
    min_map_size: Sequence[int],
    max_map_size: Sequence[int],
    n_max_hall_alarms: int,
    hall_alarm_cap: Optional[int],
    unavoidable_alarm_share: Optional[float],
    unavoidable_alarm_min_entrance_distance: Optional[int],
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
    n_max_hall_alarms hall alarms (0 to hall_alarm_cap when a cap is set).
    No two alarm zones (the painting's included) share a cell. At least one
    floor cell is guard_spawn_min_distance BFS steps or more from the entrance,
    so the guard can spawn. A map that breaks any rule is thrown away and a new
    one is drawn, up to map_generation_attempts times.

    The keyword names match configs/env/heist.yaml, so the environment can pass
    the config keys straight in.

    Parameters:
        seed: The seed for this map.
        painting_min_distance: Minimum BFS steps from the entrance to the painting.
        min_map_size: Smallest allowed (width, height).
        max_map_size: Largest allowed (width, height).
        n_max_hall_alarms: Most hall alarms on a map.
        hall_alarm_cap: A lower limit on hall alarms for this run, from 0 to
            n_max_hall_alarms, or None for no cap. A curriculum stage uses it
            to train with fewer hall alarms while n_max_hall_alarms, which
            sets the length of the critics' true state, stays the same, so a
            checkpoint from that stage still loads in the next one.
        unavoidable_alarm_share: The chance, from 0 to 1, that the map must
            have at least one unavoidable hall alarm, or None for no
            requirement. One coin per call decides it, and attempts are
            redrawn until the map has one. For curriculum stages; with None
            every seed gives the same map as before the key existed.
        unavoidable_alarm_min_entrance_distance: Where a map that needs an
            unavoidable hall alarm gets it, or None to keep placing hall
            alarms at random and redrawing until one is unavoidable. A
            number, 1 or more, places it on purpose on a random cell whose
            zone is unavoidable and whose nearest cell is at least that many
            BFS steps from the entrance, and redraws a layout with no such
            cell. A map that does not need one is the same as with None.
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
        ValueError: If max_wall_density is not in [0, 1), hall_alarm_cap
            is not None and not from 0 to n_max_hall_alarms, or
            unavoidable_alarm_share is not None and not from 0 to 1, or above
            0 while no hall alarm is allowed (cap 0 or n_max_hall_alarms 0),
            or unavoidable_alarm_min_entrance_distance is not None and not an
            int of 1 or more, or is set while unavoidable_alarm_share is None
            or 0.
        RuntimeError: If no valid map was found in map_generation_attempts tries.
    """
    # A share of 1 or more would wall in the whole interior
    if not 0 <= max_wall_density < 1:
        raise ValueError(f"max_wall_density must be in [0, 1), got {max_wall_density}")

    # A cap above n_max_hall_alarms would otherwise put more hall alarms on
    # a map than the true state has queue slots for
    if hall_alarm_cap is not None and not (0 <= hall_alarm_cap <= n_max_hall_alarms):
        raise ValueError(
            f"hall_alarm_cap must be None or from 0 to n_max_hall_alarms "
            f"({n_max_hall_alarms}), got {hall_alarm_cap}"
        )

    if unavoidable_alarm_share is not None and not (0 <= unavoidable_alarm_share <= 1):
        raise ValueError(
            f"unavoidable_alarm_share must be None or from 0 to 1, got "
            f"{unavoidable_alarm_share}"
        )

    # No map could have an unavoidable hall alarm with none allowed, so the
    # generator would only run out of attempts
    most_hall_alarms = n_max_hall_alarms if hall_alarm_cap is None else hall_alarm_cap
    if unavoidable_alarm_share and most_hall_alarms == 0:
        raise ValueError(
            f"unavoidable_alarm_share must be 0 or None when no hall alarm is "
            f"allowed (hall_alarm_cap or n_max_hall_alarms is 0), got "
            f"{unavoidable_alarm_share}"
        )

    min_distance = unavoidable_alarm_min_entrance_distance
    if min_distance is not None:
        # bool is an int in Python, but True here is a mistake, not 1
        if isinstance(min_distance, bool) or not isinstance(min_distance, int):
            raise ValueError(
                f"unavoidable_alarm_min_entrance_distance must be None or an "
                f"int, got {min_distance!r}"
            )
        if min_distance < 1:
            raise ValueError(
                f"unavoidable_alarm_min_entrance_distance must be None or 1 or "
                f"more, got {min_distance}"
            )
        # With no share, no map needs an unavoidable alarm and the key would
        # do nothing: a stage that sets it has forgotten the share
        if not unavoidable_alarm_share:
            raise ValueError(
                f"unavoidable_alarm_min_entrance_distance needs "
                f"unavoidable_alarm_share above 0, got {unavoidable_alarm_share}"
            )

    # One rng for every attempt, so the seed alone decides the map
    rng = np.random.default_rng(seed)

    # With the share at None, draw nothing, so every seed gives the same map
    need_unavoidable = False
    if unavoidable_alarm_share is not None:
        need_unavoidable = bool(rng.random() < unavoidable_alarm_share)
    min_hall_alarms = 1 if need_unavoidable else 0

    for _ in range(map_generation_attempts):
        # Draw a random size and build a walled grid with random interior walls
        width, height = _random_size(rng, min_map_size, max_map_size)
        grid = _walled_grid(width, height)
        _add_interior_walls(rng, grid, max_wall_density)

        # Place the entrance, painting, and hall alarms, then validate the map
        entrance = _place_entrance(rng, grid)
        if entrance is None:
            continue  # No valid entrance found, try again

        from_entrance = bfs_distances(grid, entrance)
        if not all_walkable_reachable(grid, from_entrance):
            continue  # Walls cut off some walkable cells, try again

        painting = _place_painting(rng, grid, from_entrance, painting_min_distance)
        if painting is None:
            continue  # No valid painting spot found, try again

        radius = alarm_radius(
            width,
            height,
            small=alarm_radius_small,
            large=alarm_radius_large,
            max_side=alarm_radius_max_side,
        )
        # TODO (Ethan, unavoidable-alarm chokepoint): when need_unavoidable
        # and min_distance is not None, call _place_unavoidable_alarm here. If
        # it returns None, continue (redraw the layout). Otherwise pass
        # [that alarm] as placed_alarms below, so the other hall alarms are
        # disjoint from it and it counts toward the number drawn. In every
        # other case place nothing extra and draw nothing extra from rng, so
        # those maps stay the same as before. Keep the
        # _has_unavoidable_hall_alarm check below as it is: it costs one BFS
        # per hall alarm and would catch a mistake here.
        _place_hall_alarms(
            rng,
            grid,
            from_entrance,
            painting,
            radius,
            n_max_hall_alarms,
            hall_alarm_cap,
            min_hall_alarms=min_hall_alarms,
        )

        try:
            potential_map = _validate_map(
                grid,
                painting_min_distance=painting_min_distance,
                min_map_size=min_map_size,
                max_map_size=max_map_size,
                n_max_hall_alarms=n_max_hall_alarms,
                alarm_radius_small=alarm_radius_small,
                alarm_radius_large=alarm_radius_large,
                alarm_radius_max_side=alarm_radius_max_side,
                guard_spawn_min_distance=guard_spawn_min_distance,
            )
        except ValueError:
            continue  # Invalid map, try again

        if need_unavoidable and not _has_unavoidable_hall_alarm(potential_map, radius):
            continue  # Map has no unavoidable hall alarm, try again

        return potential_map

    raise RuntimeError(
        f"Failed to generate a valid map after "
        f"{map_generation_attempts} attempts with seed {seed}."
    )
