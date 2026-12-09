"""
The cell types a map grid holds, and which of them can be walked on.
"""

from enum import IntEnum
from types import MappingProxyType


class Tile(IntEnum):
    """
    Cell types. A map is a numpy integer grid of these values.

    The values are fixed and must never change, like the action and message
    IDs in CLAUDE.md. Saved maps and tests depend on them.

    ALARM marks hall alarms only. The painting's alarm sits on the painting
    cell, and that cell stays PAINTING. The painting's alarm is kept in the
    alarm list, not in the grid. To find every alarm, read an alarm list. Do
    not search the grid for ALARM cells, because that misses the painting's
    alarm.
    """

    FLOOR = 0
    WALL = 1
    ENTRANCE_EXIT = 2  # The single entrance, which is also the only exit.
    PAINTING = 3
    ALARM = 4
    PADDING = 5  # Fills smaller maps out to the 16x12 frame. Not walkable.


# Cells an agent or the guard can stand on. A move into any other cell (wall or padding)
# leaves the mover where it is.
WALKABLE_TILES = frozenset({Tile.FLOOR, Tile.ENTRANCE_EXIT, Tile.PAINTING, Tile.ALARM})

# A colour map that can be used to visualise a map.
# The colours are using hex codes in the format #RRGGBB.

GRID_COLOURS = MappingProxyType(
    {
        Tile.FLOOR: "#FFFFFF",  # white
        Tile.WALL: "#000000",  # black
        Tile.ENTRANCE_EXIT: "#73EA66",  # green
        Tile.PAINTING: "#3258DF",  # blue
        Tile.ALARM: "#E43232",  # red
        Tile.PADDING: "#4C4A4E",  # grey
    }
)

# The legend's label for each cell type. The renderer draws each label beside its
# colour from GRID_COLOURS.
TILE_NAMES = MappingProxyType(
    {
        Tile.FLOOR: "Floor",
        Tile.WALL: "Wall",
        Tile.ENTRANCE_EXIT: "Entrance/Exit",
        Tile.PAINTING: "Painting",
        Tile.ALARM: "Alarm",
        Tile.PADDING: "Padding",
    }
)


def is_walkable(tile: int) -> bool:
    """Return True if a cell of this type can be stood on."""
    return Tile(tile) in WALKABLE_TILES
