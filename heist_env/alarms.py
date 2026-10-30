"""Alarm zones and alarm states for the heist environment."""

from collections.abc import Sequence
from enum import IntEnum
from typing import Optional

import numpy as np

from heist_env.grid_map import GridMap
from heist_env.line_of_sight import has_line_of_sight
from heist_env.tiles import is_walkable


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
    padding are never in a zone, even when the line reaches them.

    Parameters:
        grid: 2D array of Tile values (the unpadded map).
        alarm: (row, col) of the alarm.
        radius: The zone radius r, from alarm_radius.

    Returns:
        The (row, col) cells of the zone. The alarm's own cell is always in it.
    """

    alarm_coverage = set()

    # loop over the square around the alarm, including the alarm's own cell
    for d_row in range(-radius, radius + 1):
        for d_col in range(-radius, radius + 1):
            alarm_row, alarm_col = alarm
            cell = (int(alarm_row) + d_row, int(alarm_col) + d_col)

            # Skip if a cell is off the grid
            if not (0 <= cell[0] < grid.shape[0] and 0 <= cell[1] < grid.shape[1]):
                continue

            # Skip if a cell is not walkable
            if not is_walkable(grid[cell]):
                continue

            # Skip if a cell is not in line of sight of the alarm
            if not has_line_of_sight(grid, alarm, cell):
                continue

            alarm_coverage.add(tuple(cell))

    # Return a frozenset so the caller can use it as a dict key or set element.
    return frozenset(alarm_coverage)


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

        # Check for any overlapping zones.
        # Overlap means 2 alarms share at least one cell.
        # (intersection of two sets is not empty)
        for zone_a in self.zones:
            for zone_b in self.zones:
                if zone_a is not zone_b and zone_a & zone_b:
                    raise ValueError("Alarm zones overlap.")

        self.states = [AlarmState.ARMED] * len(self.positions)
        self.alerts = []
        self.thief_caught_flags = [False] * len(self.positions)

    def zone_at(self, cell: Sequence[int]) -> Optional[int]:
        """
        Find the alarm whose zone holds this cell, or None.

        Parameters:
            cell: (row, col) to look up.

        Returns:
            The index of the alarm whose zone contains this cell, or None if
            it is not in any zone.
        """
        cell = tuple(cell)

        for index, zone in enumerate(self.zones):
            if cell in zone:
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
            ValueError: If the alarm is in ALERT (the mask should prevent this).
        """

        # Check if the alarm is in ALERT state
        if self.states[index] == AlarmState.ALERT:
            raise ValueError("Cannot hack an alarm in ALERT state.")

        # Set the alarm state to DISABLED
        # and clear the thief caught flag for check_thief
        self.states[index] = AlarmState.DISABLED
        self.thief_caught_flags[index] = False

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
        self.thief_caught_flags[index] = False

    def trip(self, index: int) -> None:
        """
        TRIP: set off an ARMED alarm on purpose. The guard is notified; there
        is no -0.25.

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
        Stage 5: set off every ARMED alarm the thief has newly entered.

        An alarm goes off when it is ARMED, the thief is in its zone, and the
        thief has not already been caught by it on this visit. Only the thief
        is checked: the hacker sets alarms off only through trip.

        Parameters:
            thief_position: (row, col) of the thief, or None once it has exited.

        Returns:
            The number of alarms the thief set off, for -0.25 each.
        """

        alarms_triggered = 0

        for index, zone in enumerate(self.zones):
            if thief_position is None or tuple(thief_position) not in zone:
                # Thief is outside the zone, clear the flag.
                self.thief_caught_flags[index] = False

            else:
                # Thief is inside the zone.
                if (
                    self.states[index] == AlarmState.ARMED
                    and not self.thief_caught_flags[index]
                ):
                    # Alarm is ARMED and thief has not been caught yet.
                    self.states[index] = AlarmState.ALERT
                    self.thief_caught_flags[index] = True

                    self.alerts.append(self.positions[index])

                    alarms_triggered += 1

                elif self.states[index] == AlarmState.ALERT:
                    # Alarm is ALERT, set the flag to prevent future alerts.
                    self.thief_caught_flags[index] = True

                elif self.states[index] == AlarmState.DISABLED:
                    # Alarm is DISABLED, remove the flag so that if the thief leaves
                    # and re-enters or if the alarm is re-armed
                    # with the thief still inside, it will go off at check_thief.
                    self.thief_caught_flags[index] = False
                    pass

        return alarms_triggered
