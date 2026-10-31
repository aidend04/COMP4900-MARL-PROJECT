"""Random training maps for the heist environment, one per seed."""

from typing import Sequence

import numpy as np

from heist_env.alarms import alarm_radius, alarm_zone, check_zones_disjoint
from heist_env.grid_map import GridMap, bfs_distances, map_to_text, parse_map
from heist_env.tiles import Tile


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
    # TODO (Ethan, Random Map): one rng for every attempt, so the seed alone
    # decides the map: rng = np.random.default_rng(seed). Then, per attempt:
    #   1. Width in [min_w, max_w] and height in [min_h, max_h], both inclusive
    #      (rng.integers excludes its high end). Sizes are (width, height); the
    #      grid is (height, width).
    #   2. A grid of Tile.FLOOR with the outer ring set to Tile.WALL.
    #   3. Interior walls: draw a density in [0, max_wall_density] and set that
    #      share of interior cells to Tile.WALL at random.
    #   4. Entrance: a random border cell, not a corner, whose one inward
    #      neighbour is floor. Set it to Tile.ENTRANCE_EXIT.
    #   5. bfs_distances from the entrance. Painting: a random Tile.FLOOR cell
    #      with distance >= painting_min_distance. None: next attempt.
    #   6. Hall alarms: k in [0, n_max_hall_alarms], each on a random reachable
    #      Tile.FLOOR cell, set to Tile.ALARM.
    #   7. Check it with the existing code: parse_map(map_to_text(grid), ...)
    #      checks size, entrance, painting and the hall-alarm count and builds
    #      the GridMap. Then alarm_radius(width, height, ...), alarm_zone for
    #      each of grid_map.alarms, and check_zones_disjoint.
    #      A ValueError from any of these means: next attempt.
    #   8. Return the GridMap from parse_map.
    # After map_generation_attempts failures, raise RuntimeError naming the seed.
    raise NotImplementedError
