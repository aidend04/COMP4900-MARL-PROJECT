"""Alarm zones and alarm states for the heist environment."""

from collections.abc import Sequence
from enum import IntEnum
from itertools import combinations
from typing import Optional

import numpy as np

from heist_env.grid_map import GridMap
from heist_env.line_of_sight import has_line_of_sight
from heist_env.tiles import Tile, is_walkable


class AlarmState(IntEnum):
    """
    The state of one alarm. See the alarm states table in CLAUDE.md.

    ARMED: the default. The thief entering the zone sets it off.
    ALERT: the alarm went off this step and the guard was notified. It goes
        back to ARMED when the next step starts.
    DISABLED: the hacker is holding it with HACK. It goes back to ARMED on
        RELEASE.
    """

    ARMED = 0
    ALERT = 1
    DISABLED = 2


# The painting's alarm is always first in the alarm list (grid_map.alarms), so
# Alarms.held == PAINTING_ALARM means the hacker holds the painting's alarm.
PAINTING_ALARM = 0


def alarm_radius(
    map_width: int,
    map_height: int,
    *,
    small: int,
    large: int,
    max_side: int,
) -> int:
    """
    Return the zone radius r for a map of this size.

    Parameters:
        map_width: Map width in cells (unpadded).
        map_height: Map height in cells (unpadded).
        small: The radius when both sides are max_side or less
            (alarm_radius_small in the config).
        large: The radius when either side is wider
            (alarm_radius_large).
        max_side: The largest side that still gets the small radius
            (alarm_radius_max_side).

    Returns:
        The zone radius r.
    """

    # The radius is small when both sides are max_side or less, and large
    # otherwise.
    if max(map_width, map_height) <= max_side:
        return small
    else:
        return large


def alarm_zone(
    grid: np.ndarray,
    alarm: Sequence[int],
    radius: int,
) -> frozenset[tuple[int, int]]:
    """
    Return the cells an alarm watches.

    The zone is the (2r+1) x (2r+1) square around the alarm, cut to the map,
    keeping only walkable cells the alarm can see (line-of-sight rule). Walls and
    padding are never in a zone, even when the line reaches them. The entrance is
    never in a zone either, so the agents never start inside one.

    Parameters:
        grid: 2D array of Tile values (the unpadded map).
        alarm: (row, col) of the alarm.
        radius: The zone radius r, from alarm_radius.

    Returns:
        The (row, col) cells of the zone. The alarm's own cell is always in it.
    """

    alarm_coverage = set()
    alarm_row, alarm_col = map(int, alarm)

    # loop over the square around the alarm, including the alarm's own cell
    for d_row in range(-radius, radius + 1):
        for d_col in range(-radius, radius + 1):
            cell = (alarm_row + d_row, alarm_col + d_col)

            # Skip if a cell is off the grid
            if not (0 <= cell[0] < grid.shape[0] and 0 <= cell[1] < grid.shape[1]):
                continue

            # Skip if a cell is not walkable
            if not is_walkable(grid[cell]):
                continue

            # Skip the entrance: agents start there, so it is always safe
            if grid[cell] == Tile.ENTRANCE_EXIT:
                continue

            # Skip if a cell is not in line of sight of the alarm
            if not has_line_of_sight(grid, alarm, cell):
                continue

            alarm_coverage.add(cell)

    # Return a frozenset so the zone is read-only: it is shared with action_masks
    # and the observations.
    return frozenset(alarm_coverage)


def check_zones_disjoint(zones: Sequence[frozenset[tuple[int, int]]]) -> None:
    """
    Check the map rule that no two alarm zones share a cell. Alarms calls this
    when it is built. The random map generator should call it too, and
    regenerate a map that fails.

    Parameters:
        zones: The cells of each alarm's zone, from alarm_zone.

    Raises:
        ValueError: If two zones share a cell.
    """
    # Overlap means 2 alarms share at least one cell
    # (the intersection of the two sets is not empty).
    for zone_a, zone_b in combinations(zones, 2):
        if zone_a & zone_b:
            raise ValueError("Alarm zones overlap.")


def is_avoidable(
    grid: np.ndarray,
    entrance: tuple[int, int],
    painting: tuple[int, int],
    zone: frozenset[tuple[int, int]],
) -> bool:
    """
    Return whether some path from the entrance to the painting never enters an
    alarm's zone, CLAUDE.md's meaning of "avoidable".

    Only hall alarms are asked about: the painting's own alarm is centred on
    the painting, so it is never avoidable. The entrance is never in a zone
    and zones never overlap, so the painting is never in a hall alarm's zone.

    Parameters:
        grid: 2D array of Tile values (the unpadded map). Not changed.
        entrance: (row, col) of the entrance.
        painting: (row, col) of the painting.
        zone: The cells of the alarm's zone, from alarm_zone.

    Returns:
        True if the painting can be reached without entering the zone.
    """
    # TODO (Ethan, unavoidable-alarm-share): in order:
    #   1. Copy the grid (the caller's grid must not change).
    #   2. Set every zone cell on the copy to Tile.WALL.
    #   3. bfs_distances(copy, entrance) (import it from heist_env.grid_map,
    #      next to GridMap).
    #   4. Return whether the painting's distance is not -1, as a plain bool
    #      (not np.bool_).
    raise NotImplementedError


class Alarms:
    """
    Every alarm on a map: its zone and its state.

    Indices follow grid_map.alarms, so index 0 is the painting's alarm and the
    hall alarms come after it. Zones never overlap, so a cell is in at most one
    zone and HACK and TRIP always act on exactly one alarm.

    The environment calls these in step order:
        stage 4: begin_step(), then hack(), release() or trip() for the hacker.
        stage 5: check_thief(thief_position).
        stage 6: the guard reads alerts.

    Attributes:
        positions: (row, col) of each alarm.
        zones: The cells of each alarm's zone. Pass this to action_masks as
            alarm_zones.
        states: The AlarmState of each alarm.
        alerts: Positions of the alarms that went off this step, oldest first,
            for the guard's queue. Cleared by begin_step.
        held: The index of the alarm the hacker is holding, or None (read-only).
            Pass holding = held is not None to action_masks and the
            observations, so the environment keeps no holding flag of its own.
    """

    def __init__(self, grid_map: GridMap, radius: int) -> None:
        """
        Build every alarm's zone and arm every alarm.

        Parameters:
            grid_map: The loaded map.
            radius: The zone radius r, from alarm_radius.

        Raises:
            ValueError: If two zones share a cell.
        """

        self.positions = grid_map.alarms
        self.zones = tuple(
            alarm_zone(grid_map.grid, alarm, radius) for alarm in self.positions
        )

        check_zones_disjoint(self.zones)

        self.states = [AlarmState.ARMED] * len(self.positions)
        self.alerts = []
        self._thief_caught = [False] * len(self.positions)

    def zone_at(self, cell: Sequence[int]) -> Optional[int]:
        """
        Find the alarm whose zone holds this cell, or None.

        Parameters:
            cell: (row, col) to look up.

        Returns:
            The index of the alarm whose zone contains this cell, or None if
            it is not in any zone.
        """
        cell = tuple(map(int, cell))

        for index, zone in enumerate(self.zones):
            if cell in zone:
                return index

        return None

    @property
    def held(self) -> Optional[int]:
        """
        The index of the alarm the hacker is holding (DISABLED), or None.

        Derived from states, so it can never disagree with them. The environment
        reads holding = alarms.held is not None, and calls release(alarms.held)
        on RELEASE.
        """
        for index, state in enumerate(self.states):
            if state == AlarmState.DISABLED:
                return index

        return None

    def begin_step(self) -> None:
        """
        Start a new step: every ALERT goes back to ARMED and alerts is cleared.
        Call before the hacker's HACK, RELEASE or TRIP (stage 4).
        """

        for index, state in enumerate(self.states):
            if state == AlarmState.ALERT:
                self.states[index] = AlarmState.ARMED

        self.alerts.clear()

    def hack(self, index: int) -> None:
        """
        HACK: disable this alarm, or keep holding it if it is already DISABLED.

        Parameters:
            index: The alarm the hacker is in the zone of (zone_at).

        Raises:
            ValueError: If the alarm is in ALERT (the mask should prevent this),
                or the hacker is already holding a different alarm.
        """

        # Check if the alarm is in ALERT state
        if self.states[index] == AlarmState.ALERT:
            raise ValueError("Cannot hack an alarm in ALERT state.")

        # The hacker can hold only one alarm at a time
        if self.held is not None and self.held != index:
            raise ValueError("The hacker is already holding another alarm.")

        # Set the alarm state to DISABLED
        self.states[index] = AlarmState.DISABLED

    def release(self, index: int) -> None:
        """
        RELEASE: re-arm a DISABLED alarm. If the thief is still inside, it goes
        off at this step's check_thief.

        Parameters:
            index: The alarm the hacker is holding.

        Raises:
            ValueError: If the alarm is not DISABLED.
        """

        # Check if the alarm is DISABLED
        if self.states[index] != AlarmState.DISABLED:
            raise ValueError("Alarm is not DISABLED.")

        # Set the alarm state back to ARMED
        # and clear the thief caught flag for check_thief
        self.states[index] = AlarmState.ARMED
        self._thief_caught[index] = False

    def trip(self, index: int) -> None:
        """
        TRIP: set off an ARMED alarm on purpose. The guard is notified; the TRIP
        itself costs no -0.125. A thief in the zone this step still pays it at
        check_thief.

        Parameters:
            index: The alarm the hacker is in the zone of (zone_at).

        Raises:
            ValueError: If the alarm is not ARMED.
        """

        # Check if the alarm is ARMED
        if self.states[index] != AlarmState.ARMED:
            raise ValueError("Alarm is not ARMED.")

        # Set the alarm to ALERT
        self.states[index] = AlarmState.ALERT

        # Add the alarm's position to alerts
        self.alerts.append(self.positions[index])

    def check_thief(self, thief_position: Optional[Sequence[int]]) -> int:
        """
        Stage 5: count a thief alert for every zone the thief is newly caught in.

        The thief is caught when it is in a zone that is ARMED or ALERT and it
        has not already been caught by that alarm on this visit. An ARMED alarm
        goes off and is queued for the guard. An ALERT alarm (a TRIP this step)
        is not queued again, but the thief still pays -0.125, so a TRIP cannot
        save the thief's penalty. Only the thief is checked: the hacker sets
        alarms off only through trip.

        Parameters:
            thief_position: (row, col) of the thief, or None once it has exited.

        Returns:
            The number of thief alerts, for -0.125 each.
        """

        alarms_triggered = 0
        cell = None if thief_position is None else tuple(map(int, thief_position))

        for index, zone in enumerate(self.zones):
            if cell not in zone:
                # Thief is outside the zone (or has exited), clear the flag.
                self._thief_caught[index] = False

            else:
                # Thief is inside the zone.
                if (
                    self.states[index] == AlarmState.ARMED
                    and not self._thief_caught[index]
                ):
                    # Alarm is ARMED and thief has not been caught yet.
                    self.states[index] = AlarmState.ALERT
                    self._thief_caught[index] = True

                    self.alerts.append(self.positions[index])

                    alarms_triggered += 1

                elif (
                    self.states[index] == AlarmState.ALERT
                    and not self._thief_caught[index]
                ):
                    # Alarm is ALERT from a TRIP this step. The thief still pays
                    # -0.125, but the guard was already notified by the TRIP.
                    self._thief_caught[index] = True

                    alarms_triggered += 1

        return alarms_triggered
