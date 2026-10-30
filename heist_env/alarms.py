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
    width: int, height: int, *, small: int, large: int, max_side: int
) -> int:
    """
    Return the zone radius r for a map of this size.

    Parameters:
        width: Map width in cells (unpadded).
        height: Map height in cells (unpadded).
        small: The radius when both sides are max_side or less
            (alarm_radius_small in the config).
        large: The radius when either side is wider (alarm_radius_large).
        max_side: The largest side that still gets the small radius
            (alarm_radius_max_side).

    Returns:
        The zone radius r.
    """
    # TODO (Ethan, Alarm Radius): small when both sides are max_side or less,
    # otherwise large. One comparison on max(width, height) is enough.
    raise NotImplementedError


def alarm_zone(
    grid: np.ndarray, alarm: Sequence[int], radius: int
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
    # TODO (Ethan, Alarm Radius): loop d_row and d_col over
    # range(-radius, radius + 1). Skip a cell if it is off the grid or not
    # walkable (is_walkable), and keep it only if has_line_of_sight from the
    # alarm passes. Return the kept cells as a frozenset of int tuples.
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
        # TODO (Ethan, Alarm Radius): build self.positions and self.zones (one
        # alarm_zone per alarm, in grid_map.alarms order) and raise ValueError
        # if any two zones share a cell (zone_a & zone_b is not empty).
        #
        # TODO (Ethan, Armed): self.states starts all ARMED and self.alerts
        # starts empty. Also keep one private flag per alarm, all False:
        # "the thief has already been caught by this alarm on this visit".
        raise NotImplementedError

    def zone_at(self, cell: Sequence[int]) -> Optional[int]:
        """
        Return the index of the alarm whose zone holds this cell, or None.

        Parameters:
            cell: (row, col) to look up.
        """
        # TODO (Ethan, Armed): zones never overlap, so the first match is the
        # only one. Convert cell to an int tuple first, like bresenham_line.
        raise NotImplementedError

    def begin_step(self) -> None:
        """
        Start a new step: every ALERT goes back to ARMED and alerts is cleared.
        Call before the hacker's HACK, RELEASE or TRIP (stage 4).
        """
        # TODO (Ethan, Alert)
        raise NotImplementedError

    def hack(self, index: int) -> None:
        """
        HACK: disable this alarm, or keep holding it if it is already DISABLED.

        Parameters:
            index: The alarm the hacker is in the zone of (zone_at).

        Raises:
            ValueError: If the alarm is in ALERT (the mask should prevent this).
        """
        # TODO (Ethan, Disabled)
        raise NotImplementedError

    def release(self, index: int) -> None:
        """
        RELEASE: re-arm a DISABLED alarm. If the thief is still inside, it goes
        off at this step's check_thief.

        Parameters:
            index: The alarm the hacker is holding.

        Raises:
            ValueError: If the alarm is not DISABLED.
        """
        # TODO (Ethan, Disabled): back to ARMED, and clear the thief flag so a
        # thief still inside sets it off at check_thief.
        raise NotImplementedError

    def trip(self, index: int) -> None:
        """
        TRIP: set off an ARMED alarm on purpose. The guard is notified; there
        is no -0.25.

        Parameters:
            index: The alarm the hacker is in the zone of (zone_at).

        Raises:
            ValueError: If the alarm is not ARMED.
        """
        # TODO (Ethan, Alert): ALERT, and add its position to alerts.
        raise NotImplementedError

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
        # TODO (Ethan, Armed, Alert): for each alarm:
        #   - thief outside the zone (or None): clear the flag.
        #   - thief inside, ARMED, flag clear: ALERT, add its position to
        #     alerts, set the flag, count it.
        #   - thief inside during ALERT (e.g. after a TRIP): set the flag, so
        #     there is no alert next step when it is ARMED again.
        #   - thief inside a DISABLED zone: leave the flag alone.
        raise NotImplementedError
