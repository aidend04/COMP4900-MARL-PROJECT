from typing import Optional, Sequence

import numpy as np

from heist_env.grid_map import GridMap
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
    The communicator's partial map for one episode (requirements 7.1 to 7.4).

    It starts with the layout only: walls, the exit and the painting. Alarms
    and the guard are unknown until a ground agent reports them. A delivered
    REPORT_ALARM marks that alarm, and a delivered REPORT_GUARD stores the
    guard's last position. Marks never fade: there are no staleness levels.

    Everything sits in the padded frame (max_map_size), so the communicator's
    observation is the same size on every map.

    Attributes:
        layout: The map's grid placed in the padded frame, as Tile values.
        known_alarms: The positions of the alarms the communicator has been told
            about.
        guard_last_reported: The guard's last reported position, or None if no
            position has been reported yet.
    """

    def __init__(self, layout: np.ndarray):
        """
        Parameters:
            layout: The map's grid placed in the padded frame, as Tile values.
        """
        self.layout = layout
        self.known_alarms = set()
        self.guard_last_reported = None

    @classmethod
    def from_grid_map(
        cls, grid_map: GridMap, max_map_size: Sequence[int]
    ) -> "CommunicatorMap":
        """
        Build the communicator's starting map: walls, exit and painting only, no
        alarms and no guard (card "Empty Map Generator", requirement 7.1).

        Parameters:
            grid_map: The episode's map.
            max_map_size: The padded frame as (width, height), from the config.

        Returns:
            A CommunicatorMap with nothing reported yet.
        """
        # The map sits in the top-left corner of the frame, so every (row, col)
        # is the same in the map and the frame. Still to confirm with Ethan.
        frame_width, frame_height = max_map_size
        frame = np.full((frame_height, frame_width), Tile.PADDING, dtype=np.int8)

        height, width = grid_map.grid.shape
        frame[:height, :width] = grid_map.grid

        # Hall alarms are ALARM cells in the grid, but the communicator must not
        # see them until they are reported (7.1).
        frame[frame == Tile.ALARM] = Tile.FLOOR

        frame.flags.writeable = False

        return cls(frame)

    def write_alarm(self, position: Optional[tuple[int, int]]) -> None:
        """
        Mark an alarm from a delivered REPORT_ALARM (card "Write", requirement
        7.2). A report with no position (nothing was visible) changes nothing.

        Parameters:
            position: (row, col) of the reported alarm, or None.
        """
        if position is not None:
            self.known_alarms.add(position)

    def write_guard(self, position: Optional[tuple[int, int]]) -> None:
        """
        Store the guard's position from a delivered REPORT_GUARD (card "Write",
        requirement 7.3). A report with no position (the guard was not visible)
        keeps the previous position.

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
        Turn the map into the communicator's observation channels (card "Read").

        Parameters:
            thief_position: (row, col) of the thief, or None once it has exited.
            hacker_position: (row, col) of the hacker, or None once it has
                exited.

        Returns:
            A float32 array of shape (7, height, width): one 0/1 grid per name
            in CHANNELS, in that order.
        """
        channels = np.zeros((len(CHANNELS), *self.layout.shape), dtype=np.float32)
        channel = {name: i for i, name in enumerate(CHANNELS)}

        # Padding reads as 0 in the wall channel. Still to confirm with Ethan
        # whether it should read as wall, like the ground window.
        channels[channel["wall"]] = self.layout == Tile.WALL
        channels[channel["exit"]] = self.layout == Tile.ENTRANCE_EXIT
        channels[channel["painting"]] = self.layout == Tile.PAINTING

        for alarm in self.known_alarms:
            channels[channel["known_alarm"]][alarm] = 1.0

        if self.guard_last_reported is not None:
            channels[channel["guard_last_reported"]][self.guard_last_reported] = 1.0

        # An agent that has exited is off the grid, so its channel stays empty.
        if thief_position is not None:
            channels[channel["thief"]][thief_position] = 1.0
        if hacker_position is not None:
            channels[channel["hacker"]][hacker_position] = 1.0

        return channels
