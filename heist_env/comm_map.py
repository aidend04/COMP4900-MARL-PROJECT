"""
The communicator's map and observation grid: the layout without alarms or
the guard, plus the alarms it has been told about and the guard's last
reported position.
"""

from typing import Optional, Sequence

import numpy as np

from heist_env.frame import frame_offset, pad_to_frame, to_frame
from heist_env.grid_map import GridMap
from heist_env.radio import Message
from heist_env.tiles import Tile

# The communicator's 7 observation channels, in the order CLAUDE.md fixes
# ("Observation layout", Communicator).
CHANNELS = (
    "wall",
    "exit",
    "painting",
    "known_alarm",
    "guard_last_reported",
    "thief",
    "hacker",
)


class CommunicatorMap:
    """
    The communicator's partial map for one episode.

    It starts with the layout only: walls, the exit and the painting. Alarms
    and the guard are unknown until a ground agent reports them. A delivered
    REPORT_ALARM marks that alarm, and a delivered REPORT_GUARD stores the
    guard's last position. Marks never fade: there are no staleness levels.

    Everything sits in the padded frame (max_map_size), so the communicator's
    observation is the same size on every map. The map is centred in the frame
    (see heist_env/frame.py). Every position passed in or stored here is in map
    coordinates; only to_channels shifts them into the frame.

    Attributes:
        layout: The map's grid centred in the padded frame, as Tile values.
        offset: (row offset, col offset) of the map's (0, 0) in the frame.
        known_alarms: The map positions of the alarms the communicator has been
            told about.
        guard_last_reported: The guard's last reported map position, or None if
            no position has been reported yet.
    """

    def __init__(self, layout: np.ndarray, offset: tuple[int, int]):
        """
        Parameters:
            layout: The map's grid centred in the padded frame, as Tile values.
            offset: (row offset, col offset) of the map's (0, 0) in the frame,
                from frame_offset.
        """
        self.layout = layout
        self.offset = offset
        self.known_alarms = set()
        self.guard_last_reported = None

    @classmethod
    def from_grid_map(
        cls, grid_map: GridMap, max_map_size: Sequence[int]
    ) -> "CommunicatorMap":
        """
        Build the communicator's starting map: walls, exit and painting only, no
        alarms and no guard.

        Parameters:
            grid_map: The episode's map.
            max_map_size: The padded frame as (width, height), from the config.

        Returns:
            A CommunicatorMap with nothing reported yet.
        """

        offset = frame_offset(grid_map.grid.shape, max_map_size)

        # Get the frame with grid padded, hide alarms and make it read-only
        frame = pad_to_frame(grid_map.grid, max_map_size).copy()

        frame[frame == Tile.ALARM] = Tile.FLOOR

        frame.setflags(write=False)

        return cls(frame, offset)

    def write_alarm(self, position: Optional[tuple[int, int]]) -> None:
        """
        Mark an alarm from a delivered REPORT_ALARM. A report with no position
        (nothing was visible) changes nothing.

        Parameters:
            position: (row, col) of the reported alarm, or None.
        """
        if position is not None:
            self.known_alarms.add(position)

    def write_guard(self, position: Optional[tuple[int, int]]) -> None:
        """
        Store the guard's position from a delivered REPORT_GUARD. A report with no
        position (the guard was not visible) keeps the previous position.

        Parameters:
            position: (row, col) of the reported guard, or None.
        """
        if position is not None:
            self.guard_last_reported = position

    def to_channels(
        self,
        thief_position: Optional[tuple[int, int]],
        hacker_position: Optional[tuple[int, int]],
    ) -> np.ndarray:
        """
        Turn the map into the communicator's observation channels.

        Parameters:
            thief_position: (row, col) of the thief in map coordinates, or None
                once it has exited.
            hacker_position: (row, col) of the hacker in map coordinates, or
                None once it has exited.

        Returns:
            A float32 array of shape (7, height, width): one 0/1 grid per name
            in CHANNELS, in that order.
        """
        channels = np.zeros((len(CHANNELS), *self.layout.shape), dtype=np.float32)
        channel = {name: i for i, name in enumerate(CHANNELS)}

        # Padding reads as wall, like the ground window and line of sight.
        # Every position below is in map coordinates, so to_frame shifts it
        # into the frame before indexing.
        channels[channel["wall"]] = np.isin(self.layout, [Tile.WALL, Tile.PADDING])
        channels[channel["exit"]] = self.layout == Tile.ENTRANCE_EXIT
        channels[channel["painting"]] = self.layout == Tile.PAINTING

        for alarm in self.known_alarms:
            channels[channel["known_alarm"]][to_frame(alarm, self.offset)] = 1.0

        if self.guard_last_reported is not None:
            guard = to_frame(self.guard_last_reported, self.offset)
            channels[channel["guard_last_reported"]][guard] = 1.0

        # An agent that has exited is off the grid, so its channel stays empty.
        if thief_position is not None:
            channels[channel["thief"]][to_frame(thief_position, self.offset)] = 1.0
        if hacker_position is not None:
            channels[channel["hacker"]][to_frame(hacker_position, self.offset)] = 1.0

        return channels

    def update_from_reports(
        self,
        reports: Sequence[tuple[Message, Optional[tuple[int, int]]]],
    ) -> None:
        """
        Write this step's delivered reports onto the map: a REPORT_ALARM with a
        position marks that alarm, and a REPORT_GUARD with a position becomes the
        guard's last reported position. Every other message changes nothing.

        The environment calls this after it has filled in the communicator's
        instructions for the step, so an instruction sent on the same step as a
        report still uses the map from the start of the step.

        Parameters:
            reports: What the communicator received on each line this step, as
                (message, position or None), thief line then hacker line.
        """
        for received_message, position in reports:
            # write_alarm and write_guard ignore a report with no position
            match received_message:
                case Message.REPORT_ALARM:
                    self.write_alarm(position)
                case Message.REPORT_GUARD:
                    self.write_guard(position)
