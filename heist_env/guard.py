"""
The scripted guard: where it spawns, how it patrols, and how it searches when an
alarm goes off.
"""

from collections import deque
from collections.abc import Sequence

import numpy as np

from heist_env.grid_map import GridMap
from heist_env.grid_map import MOVES
from heist_env.grid_map import bfs_distances
from heist_env.tiles import Tile
from heist_env.tiles import is_walkable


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


def walkable_neighbours(
    grid: np.ndarray, position: tuple[int, int]
) -> list[tuple[int, int]]:
    """
    Return the walkable adjacent cells one step from position: up, down, left and right,
    in the order of MOVES.

    Walkable means floor, the entrance, the painting or a hall alarm cell, the
    same rule the agents move by. Walls, padding and cells off the grid are left
    out. Diagonal cells are never neighbours.

    Parameters:
        grid: 2D array of Tile values.
        position: (row, col) of the cell to look around.

    Returns:
        A list of (row, col) as Python ints, in MOVES order. Empty when every
        neighbour is blocked.
    """

    candidates = []
    for d_row, d_col in MOVES:
        adj_cell = (int(position[0] + d_row), int(position[1] + d_col))

        if (
            0 <= adj_cell[0] < grid.shape[0]
            and 0 <= adj_cell[1] < grid.shape[1]
            and is_walkable(grid[adj_cell])
        ):
            candidates.append(adj_cell)

    return candidates


def patrol_step(
    rng: np.random.Generator, grid: np.ndarray, position: tuple[int, int]
) -> tuple[int, int]:
    """
    Move the patrolling guard one cell, to a walkable neighbour picked uniformly
    at random.

    The guard never stays put while patrolling. Every floor cell of a valid map
    can be reached from the entrance, so over a long run this random walk visits
    every floor cell.

    Parameters:
        rng: The environment's random number generator.
        grid: 2D array of Tile values.
        position: (row, col) of the guard before the step.

    Returns:
        (row, col) of the guard after the step, as Python ints.

    Raises:
        ValueError: If position has no walkable neighbour.
    """

    cells = walkable_neighbours(grid, position)

    if len(cells) == 0:
        raise ValueError(f"Guard at {position} has no walkable neighbour.")

    index = rng.integers(0, len(cells))
    return cells[index]


def search_path(
    grid: np.ndarray, start: tuple[int, int], goal: tuple[int, int]
) -> list[tuple[int, int]]:
    """
    Return a BFS shortest path from start to goal, for the searching guard.

    When several shortest paths exist, each step takes the first neighbour in
    MOVES order (up, down, left, right) that keeps the path shortest, so the same
    grid, start and goal always give the same path.

    Parameters:
        grid: 2D array of Tile values.
        start: (row, col) of the guard.
        goal: (row, col) of the alarm it is heading for.

    Returns:
        The cells after start, in order, ending on goal, as Python ints. Its
        length is the BFS distance from start to goal. Empty when start is goal.

    Raises:
        ValueError: If goal is not walkable, or cannot be reached from start.
    """

    # in case start and goal are numpy ints, convert to Python ints for indexing
    start = int(start[0]), int(start[1])
    goal = int(goal[0]), int(goal[1])

    # A wall goal would still get distance 0, but no walkable neighbour leads
    # onto it, so the walk below would never end
    if not is_walkable(grid[goal]):
        raise ValueError(f"Goal {goal} is not walkable.")

    if start == goal:
        return []

    distances = bfs_distances(grid, goal)

    if distances[start] == -1:
        raise ValueError(f"Goal {goal} is unreachable from start {start}.")

    path = []
    curr = start

    while curr != goal:
        for cell in walkable_neighbours(grid, curr):
            if distances[cell] == distances[curr] - 1:
                path.append(cell)
                curr = cell
                break

    return path


def search_step(
    grid: np.ndarray,
    position: tuple[int, int],
    queue: deque[tuple[int, int]],
    pace_index: int,
    guard_search_pace: Sequence[int],
) -> tuple[list[tuple[int, int]], int]:
    """
    Move the searching guard one step along search_path toward the oldest alarm
    in the queue, at the search pace (1, 2, 1, 2, ... cells with the config
    values).

    The step moves guard_search_pace[pace_index] cells. Reaching an alarm removes
    it from the front of the queue, and any cells left in the step carry on
    toward the next queued alarm. An alarm the guard is already standing on is
    reached at once, without spending a cell. The step ends early when the queue
    empties. The pace carries on across queued alarms and goes back to the start
    of guard_search_pace only once the queue is empty.

    Adding alerts to the queue and going back to patrol belong to the caller.
    The caller also checks the guard's sight after each cell in the returned list.

    Parameters:
        grid: 2D array of Tile values.
        position: (row, col) of the guard before the step.
        queue: Alarm positions still to visit, oldest first. Reached alarms are
            removed from its front.
        pace_index: Index into guard_search_pace for this step: 0 for the first
            step after the queue was empty.
        guard_search_pace: Cells per step, repeated in order.

    Returns:
        The cells the guard moved through, in order, as Python ints; the last
        one is its new position (empty if it did not move). And the pace_index
        for the next step: the next index, wrapped round guard_search_pace, or 0
        when the queue is now empty.

    Raises:
        ValueError: If the queue is empty, or an alarm in it cannot be reached.
    """

    if not queue:
        raise ValueError("The queue is empty, there is nothing to search.")

    # Look up this step's cell budget in guard_search_pace at pace_index
    max_cells = guard_search_pace[pace_index]

    # Loop until the queue is empty or the budget is used up
    moved_cells = []
    while True:
        while queue and position == queue[0]:
            queue.popleft()  # visited

        if not queue or len(moved_cells) >= max_cells:
            break

        # Take the first cell of search_path toward the queue's front alarm
        path = search_path(grid, position, queue[0])

        next_cell = path[0]  # first cell in the path
        moved_cells.append(next_cell)
        position = next_cell

    # Return the recorded cells and the next pace_index
    if not queue:
        next_pace_index = 0
    else:
        next_pace_index = (pace_index + 1) % len(guard_search_pace)

    return moved_cells, next_pace_index


class Guard:
    """
    The scripted guard during an episode: where it is, the alarms it still has
    to reach, and where it is in the search pace.

    The guard patrols at random until it hears an alert. It then searches, going
    to each queued alarm in turn, oldest first, at the search pace. On reaching
    an alarm with an empty queue it goes back to patrol from that cell.

    The environment calls these in step order:
        reset: Guard(spawn_guard(...), guard_search_pace).
        stage 6: hear(alarms.alerts), then step(rng, grid). Check the guard's
            sight after each cell step returns.

    Attributes:
        position: (row, col) of the guard, as Python ints.
        queue: Alarm positions still to reach, oldest first. Each alarm is in it
            at most once, so it never holds more entries than the map has
            alarms (the true state has one queue slot per alarm).
        pace_index: Index into guard_search_pace for the next search step.
        guard_search_pace: Cells per search step, repeated in order.
    """

    def __init__(
        self, position: tuple[int, int], guard_search_pace: Sequence[int]
    ) -> None:
        """
        Place the guard on its starting cell, patrolling, with an empty queue.

        Parameters:
            position: (row, col) of the starting cell, from spawn_guard.
            guard_search_pace: Cells per search step, from the config.
        """

        self.position = (int(position[0]), int(position[1]))
        self.queue: deque[tuple[int, int]] = deque()
        self.pace_index = 0
        self.guard_search_pace = tuple(guard_search_pace)

    @property
    def searching(self) -> bool:
        """
        Whether the guard is searching: True while its queue holds an alarm.
        """

        return bool(self.queue)

    def hear(self, alerts: Sequence[tuple[int, int]]) -> None:
        """
        Add this step's alerts to the back of the queue, in the order they went
        off, so alarms are visited oldest first.

        An alarm that is already in the queue is not added again and keeps its
        place. An alarm the guard has already reached is no longer in the queue,
        so a new alert from it is added at the back.

        Parameters:
            alerts: Positions of the alarms that went off this step, oldest
                first, from Alarms.alerts.
        """

        # TODO (Ethan, Queue on Alarms for Search):
        #   1. Go through alerts in order.
        #   2. Turn each position into a tuple of Python ints, as __init__ does
        #      for position, so a numpy position still matches a queued one.
        #   3. Append it to self.queue only if it is not already in the queue.
        #      Gotcha: hear may get the same alarm twice in one call too.
        raise NotImplementedError

    def step(self, rng: np.random.Generator, grid: np.ndarray) -> list[tuple[int, int]]:
        """
        Move the guard for one environment step.

        While the queue holds an alarm, the guard searches: one search_step at
        the current pace. Otherwise it patrols: one patrol_step. A search step
        that reaches the last queued alarm ends on that alarm, so the guard goes
        back to patrol from that cell on the next step. A search step whose only
        alarm is under the guard reaches it without moving.

        Only patrolling uses rng, so a search replays the same way whatever rng
        holds.

        Parameters:
            rng: The environment's random number generator.
            grid: 2D array of Tile values.

        Returns:
            The cells the guard moved through, in order, as Python ints, for the
            sight checks. The last one is its new position. One cell when
            patrolling; 0, 1 or 2 with the config pace when searching.

        Raises:
            ValueError: If a queued alarm cannot be reached, or a patrolling
                guard has no walkable neighbour.
        """

        # TODO (Ethan, Queue on Alarms for Search):
        #   1. If searching: call search_step with self.queue, self.pace_index
        #      and self.guard_search_pace. It pops reached alarms off the queue
        #      itself. Store the pace index it returns in self.pace_index.
        #   2. Otherwise: call patrol_step with rng and wrap its cell in a list.
        #   3. If any cell was moved through, the last one is the new
        #      self.position.
        #   4. Return the cells.
        raise NotImplementedError
