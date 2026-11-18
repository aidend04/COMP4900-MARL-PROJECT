"""
The scripted guard: where it spawns, how it patrols, how it searches when an
alarm goes off, and which ground agents it sees.
"""

from collections import deque
from collections.abc import Mapping, Sequence
from typing import Optional

import numpy as np

from heist_env.agents import Agent
from heist_env.grid_map import GridMap, MOVES, bfs_distances
from heist_env.line_of_sight import has_line_of_sight
from heist_env.tiles import Tile, is_walkable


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
        patrol_move_probability: Chance a patrol step moves rather than stays.
        searching: True while the queue holds an alarm, False while patrolling.
    """

    def __init__(
        self,
        position: tuple[int, int],
        guard_search_pace: Sequence[int],
        patrol_move_probability: float = 1.0,
    ) -> None:
        """
        Place the guard on its starting cell, patrolling, with an empty queue.

        Parameters:
            position: (row, col) of the starting cell, from spawn_guard.
            guard_search_pace: Cells per search step, from the config.
            patrol_move_probability: Chance each patrol step moves rather than
                stays, from the config's guard_patrol_move_probability. 1 (the
                default) always moves. Searching ignores it.
        """

        self.position = (int(position[0]), int(position[1]))
        self.queue: deque[tuple[int, int]] = deque()
        self.pace_index = 0
        self.guard_search_pace = tuple(guard_search_pace)
        self.patrol_move_probability = patrol_move_probability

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

        for alert in alerts:
            alert_pos = (int(alert[0]), int(alert[1]))
            if alert_pos not in self.queue:
                self.queue.append(alert_pos)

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
            patrolling (its own cell when it stays); 0, 1 or 2 with the config
            pace when searching.

        Raises:
            ValueError: If a queued alarm cannot be reached, or a patrolling
                guard has no walkable neighbour.
        """

        if self.searching:
            moved_cells, next_pace_index = search_step(
                grid, self.position, self.queue, self.pace_index, self.guard_search_pace
            )
            self.pace_index = next_pace_index

        else:
            moved_cells = [
                patrol_step(rng, grid, self.position, self.patrol_move_probability)
            ]

        if moved_cells:
            self.position = moved_cells[-1]

        return moved_cells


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
    rng: np.random.Generator,
    grid: np.ndarray,
    position: tuple[int, int],
    move_probability: float = 1.0,
) -> tuple[int, int]:
    """
    Take one patrol step: pick a walkable neighbour uniformly at random, then
    move onto it with probability move_probability, or stay put otherwise.

    move_probability 1 always moves (the old patrol), and 0 always stays. At 1
    no stay-or-move number is drawn, so rng gives the same walk, and the same
    later maps, as before this option existed. For any value above 0, every
    floor cell of a valid map can be reached from the entrance, so over a long
    run this random walk visits every floor cell.

    Parameters:
        rng: The environment's random number generator.
        grid: 2D array of Tile values.
        position: (row, col) of the guard before the step.
        move_probability: Chance of moving this step, from 0 to 1, from the
            config's guard_patrol_move_probability.

    Returns:
        (row, col) of the guard after the step, as Python ints: the picked
        neighbour, or position itself when the guard stays.

    Raises:
        ValueError: If move_probability is outside 0 to 1, or position has no
            walkable neighbour.
    """

    # TODO (Ethan, guard stay-or-move card):
    #   1. Raise ValueError unless 0 <= move_probability <= 1. Check it before
    #      anything else, so a bad config fails on the first patrol step even on
    #      a cell with neighbours.
    #   2. Keep the existing neighbour check: walkable_neighbours, and raise
    #      ValueError if the list is empty (whatever move_probability is).
    #   3. Pick the neighbour exactly as before: rng.integers(0, len(cells))
    #      (the high end is excluded). Keep this draw first, so at 1 the stream
    #      of draws is unchanged.
    #   4. Only when move_probability < 1, draw rng.random() (in [0, 1)) and
    #      stay when it is >= move_probability. 0 then always stays, since
    #      rng.random() >= 0 every time. At 1, skip the draw entirely.
    #   5. Return the neighbour when moving. When staying, return position as a
    #      tuple of Python ints, since callers may pass numpy ints.
    raise NotImplementedError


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


def guard_sight(
    grid: np.ndarray, position: tuple[int, int], guard_sight_radius: int
) -> frozenset[tuple[int, int]]:
    """
    Return the cells the guard sees from position.

    Sight is the (2r+1) x (2r+1) square around the guard (3x3 with the config's
    r = 1), cut to the map, keeping only walkable cells the guard can see by the
    line-of-sight rule. Walls and padding are never in sight, since no agent can
    stand on them. Unlike an alarm zone, the entrance is in sight: it is only
    safe from alarms. The guard's own cell is always in sight.

    With r = 1 every cell in the square is next to the guard, so a wall can only
    hide a diagonal cell, when both cells beside the diagonal step are walls.

    Parameters:
        grid: 2D array of Tile values (the unpadded map).
        position: (row, col) of the guard.
        guard_sight_radius: The sight radius r, from the config.

    Returns:
        The (row, col) cells in sight, as Python ints.
    """

    row, col = int(position[0]), int(position[1])

    seen_cells = set()
    for d_row in range(-guard_sight_radius, guard_sight_radius + 1):
        for d_col in range(-guard_sight_radius, guard_sight_radius + 1):
            cell = (row + d_row, col + d_col)

            # Skip off-grid cells
            if not (0 <= cell[0] < grid.shape[0] and 0 <= cell[1] < grid.shape[1]):
                continue

            # Skip non-walkable cells
            if not is_walkable(grid[cell]):
                continue

            # Skip cells without line of sight (the entrance included)
            if not has_line_of_sight(grid, (row, col), cell):
                continue

            seen_cells.add(cell)

    return frozenset(seen_cells)


def caught_agents(
    grid: np.ndarray,
    guard_start: tuple[int, int],
    moved_cells: Sequence[tuple[int, int]],
    agent_positions: Mapping[Agent, Optional[Sequence[int]]],
    guard_sight_radius: int,
) -> list[Agent]:
    """
    Stages 6 and 7: return the ground agents the guard sees this step.

    Sight is checked from the guard's cell before it moves (after the agents'
    moves at stage 3), then after every cell it moves, so twice on a 2-cell
    step. A guard that does not move this step still checks from its cell. An
    agent in sight from any of those cells is caught, the hacker included. An
    agent that has left the grid after a safe exit is never caught.

    The environment ends the episode as a loss (rewards.caught, -1) when the
    list is not empty.

    Parameters:
        grid: 2D array of Tile values (the unpadded map).
        guard_start: (row, col) of the guard before it moved this step.
        moved_cells: The cells the guard moved through this step, in order, from
            Guard.step. Empty if it did not move.
        agent_positions: (row, col) of each ground agent by Agent, or None once
            that agent has exited.
        guard_sight_radius: The sight radius r, from the config.

    Returns:
        The caught agents in Agent order (thief, then hacker). Empty when nobody
        is caught.
    """

    cells_to_check = [guard_start] + list(moved_cells)

    # Work out the guard's sight from each cell once, shared by both agents
    sights = [guard_sight(grid, cell, guard_sight_radius) for cell in cells_to_check]
    caught = []

    for agent in sorted(agent_positions):
        agent_pos = agent_positions[agent]
        if agent_pos is None:
            continue

        agent_cell = (int(agent_pos[0]), int(agent_pos[1]))

        if any(agent_cell in sight for sight in sights):
            caught.append(agent)

    return caught
