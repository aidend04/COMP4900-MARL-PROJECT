"""
The sizes and colours of everything the renderer draws. Drawing only: no agent
ever sees any of this.

The tile colours stay in GRID_COLOURS in heist_env/tiles.py. The zone shades
can't go there: they are keyed by AlarmState, and alarms.py already imports
tiles.py, so tiles.py importing alarms.py would be a circular import.
"""

from collections.abc import Sequence
from types import MappingProxyType

from PIL import ImageColor

from heist_env.alarms import AlarmState

# Side of one cell, in pixels.
CELL_PIXELS = 32

# Width of the panel right of the frame, in pixels.
PANEL_WIDTH = 176

# How a zone is shaded in each state: (colour, opacity). The tile colour still
# shows through, so a zone over the painting still looks blue.
ZONE_SHADES = MappingProxyType(
    {
        AlarmState.ARMED: ("#FFC300", 0.25),  # golden yellow: watching
        AlarmState.ALERT: ("#E43232", 0.25),  # stop red, like an alarm cell
        AlarmState.DISABLED: ("#1B7F3B", 0.25),  # dark green: held by the hacker
    }
)

# The legend's label for each zone state, drawn after the tile types.
ZONE_NAMES = MappingProxyType(
    {
        AlarmState.ARMED: "Zone: armed",
        AlarmState.ALERT: "Zone: alert",
        AlarmState.DISABLED: "Zone: disabled",
    }
)

# Each figure's letter and disc colour, in drawing order (the guard last, so
# it shows on top when it shares a cell).
FIGURES = MappingProxyType(
    {
        "thief": ("T", "#F4A261"),
        "hacker": ("H", "#2A9D8F"),
        "guard": ("G", "#1D3557"),
    }
)

# Width in pixels of the line around the cells the guard can see. It is drawn
# in the guard's colour.
SIGHT_LINE_WIDTH = 2

# The thin border drawn around every cell of the frame, so the grid's shape is
# easy to see (Ethan's review on #51). Light gray shows on white floor and on
# black walls alike.
GRID_LINE_COLOUR = "#D3D3D3"
GRID_LINE_WIDTH = 1

# Side of the small square drawn on the thief's disc while it carries the
# painting, as a share of the disc's radius. It is filled with the painting
# tile's blue. A share and not a fixed size, so the badge shrinks with the
# half-width disc when the thief shares a cell with the hacker: 10 pixels on a
# whole-cell disc, 4 on a half one.
CARRY_BADGE_SHARE = 0.7


def carry_badge_box(centre_x: float, centre_y: float, radius: float) -> list[float]:
    """
    Return the box of the carry badge on a disc: a square in the top-right
    corner of the disc's bounding box, CARRY_BADGE_SHARE of the radius on a
    side. The map's thief and the legend's thief both use this, so the legend
    shows the badge as it looks on the map.

    Parameters:
        centre_x: The disc's centre, in pixels from the left of the image.
        centre_y: The disc's centre, in pixels from the top of the image.
        radius: The disc's radius, in pixels.

    Returns:
        [left, top, right, bottom] in pixels, as Pillow's draw.rectangle takes.
    """
    side = CARRY_BADGE_SHARE * radius
    right = centre_x + radius
    top = centre_y - radius
    return [right - side, top, right, top + side]


def zone_fill(state: AlarmState) -> tuple[int, int, int, int]:
    """
    Return a zone state's shade as an (r, g, b, alpha) fill for Pillow. A
    Pillow ImageDraw made in "RGBA" mode lays this fill over what is already
    drawn, like tinted glass, so the tile colour still shows through.

    The map's zones and the legend's zone squares both use this, so the legend
    shows the colour a zone has on the map.

    Parameters:
        state: The zone's AlarmState, which picks the shade in ZONE_SHADES.

    Returns:
        (r, g, b, alpha), each from 0 to 255.
    """
    # Pillow wants opacity as a whole number from 0 (clear) to 255 (solid).
    colour, opacity = ZONE_SHADES[state]
    alpha = round(opacity * 255)
    return ImageColor.getrgb(colour) + (alpha,)


def image_size(
    max_map_size: Sequence[int], cell_pixels: int = CELL_PIXELS
) -> tuple[int, int]:
    """
    Return the whole image's (height, width) in pixels: the frame plus the
    panel. It is the same for every map, so every video frame matches.

    Parameters:
        max_map_size: The padded frame as (width, height), from the config.
        cell_pixels: Side of one cell, in pixels.

    Returns:
        (height, width) in pixels. 384 x 688 with the default config.
    """
    # The frame is one square per cell. The panel sits to its right, so it
    # makes the image wider but not taller.
    map_width, map_height = max_map_size
    width = map_width * cell_pixels + PANEL_WIDTH
    height = map_height * cell_pixels
    return (height, width)
