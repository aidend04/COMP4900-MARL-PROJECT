"""
Drawing the environment as an RGB image, for render() in rgb_array mode and the
codebase's episode videos (cards under "Renderer").

The image is the 16x12 padded frame, one square per cell, with a panel to its
right for the timer and the legend:

    +--------------------------------+----------+
    |                                | t 12/160 |
    |   the frame: tiles, alarm      | legend   |
    |   zones shaded by state, and   |  ...     |
    |   the agents' letters          |          |
    +--------------------------------+----------+

Positions are in map coordinates, as everywhere else; to_frame shifts them by
the centring offset before they are drawn. Text needs Pillow, which the
codebase already installs through imageio. Only this module imports it, and
HeistEnv imports this module only inside render(), so training without video
never needs Pillow.
"""

from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Optional

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from heist_env.alarms import Alarms, AlarmState
from heist_env.frame import frame_offset, pad_to_frame, to_frame
from heist_env.guard import guard_sight
from heist_env.tiles import GRID_COLOURS, TILE_NAMES, Tile

# Imports go one way: alarms, frame, guard, tiles <- render. Nothing imports
# render except HeistEnv.render.

# Side of one cell, in pixels. Drawing only: no agent ever sees this.
CELL_PIXELS = 32

# Width of the panel right of the frame, in pixels.
PANEL_WIDTH = 176

# How a zone is shaded in each state: (colour, opacity). The tile colour still
# shows through, so a zone over the painting still looks blue.
ZONE_SHADES = MappingProxyType(
    {
        AlarmState.ARMED: ("#E43232", 0.25),  # red, like an alarm cell
        AlarmState.ALERT: ("#FF9F1C", 0.55),  # orange: just went off
        AlarmState.DISABLED: ("#9B5DE5", 0.35),  # purple: held by the hacker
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


def hex_to_rgb(colour: str) -> tuple[int, int, int]:
    """
    Turn a "#RRGGBB" colour, as in GRID_COLOURS, into an (r, g, b) tuple of
    ints from 0 to 255.

    Parameters:
        colour: The colour as "#RRGGBB".

    Returns:
        (r, g, b).
    """
    # Drop the "#", then read each two-digit hex pair as a number (base 16).
    colour = colour.lstrip("#")
    red = int(colour[0:2], 16)
    green = int(colour[2:4], 16)
    blue = int(colour[4:6], 16)
    return (red, green, blue)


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


def draw_grid(
    grid: np.ndarray, max_map_size: Sequence[int], cell_pixels: int = CELL_PIXELS
) -> np.ndarray:
    """
    Draw the padded frame's tiles, one cell_pixels square per cell, in their
    GRID_COLOURS (card "Display Grid"). The map sits at its centring offset and
    padding is drawn in the padding colour.

    Parameters:
        grid: The episode's map grid, as Tile values (unpadded).
        max_map_size: The padded frame as (width, height), from the config.
        cell_pixels: Side of one cell, in pixels.

    Returns:
        A uint8 array of shape (frame height * cell_pixels, frame width *
        cell_pixels, 3).
    """
    # Put the map in the middle of the 16x12 frame, with padding around it.
    frame = pad_to_frame(grid, max_map_size)

    # Start with one pixel per cell. Paint every cell of each tile type in that
    # tile's colour at once, instead of looping over cells.
    frame_height, frame_width = frame.shape
    image = np.zeros((frame_height, frame_width, 3), dtype=np.uint8)
    for tile, colour in GRID_COLOURS.items():
        rgb_colour = hex_to_rgb(colour)
        image[frame == tile] = rgb_colour

    # Blow each pixel up into a cell_pixels x cell_pixels square: repeat every
    # row, then every column.
    image = np.repeat(image, cell_pixels, axis=0)
    image = np.repeat(image, cell_pixels, axis=1)
    return image


def tint(pixels: np.ndarray, state: AlarmState) -> np.ndarray:
    """
    Mix a zone state's shade into some pixels, like laying tinted glass over
    them: (1 - opacity) * pixels + opacity * shade. Opacity 0 keeps the pixels,
    opacity 1 is pure shade.

    The map's zones and the legend's zone swatches both use this, so the legend
    shows exactly the colour a zone has on the map.

    Parameters:
        pixels: An array of RGB colours, any shape ending in 3.
        state: The zone's AlarmState, which picks the shade in ZONE_SHADES.

    Returns:
        A uint8 array of the same shape.
    """
    colour, opacity = ZONE_SHADES[state]
    shade = np.array(hex_to_rgb(colour), dtype=np.float32)
    blended = (1 - opacity) * pixels.astype(np.float32) + opacity * shade
    return blended.astype(np.uint8)


def shade_zones(
    image: np.ndarray,
    alarms: Alarms,
    offset: Sequence[int],
    cell_pixels: int = CELL_PIXELS,
) -> None:
    """
    Shade every cell of each alarm's zone in the colour for its state, with
    tint (card "Alarm state and episode video"). Changes image in place.

    The alarm's own cell is left as it is, so the painting stays blue and a
    hall alarm stays red, the colours the legend shows for them.

    Parameters:
        image: The frame from draw_grid. Changed in place.
        alarms: The episode's Alarms, for the zones and their states.
        offset: (row offset, col offset) of the map in the frame, from
            frame_offset.
        cell_pixels: Side of one cell, in pixels.
    """
    # Go through every alarm. Its state picks the shade: red when armed,
    # orange on alert, purple while the hacker holds it.
    for position, zone, state in zip(alarms.positions, alarms.zones, alarms.states):
        for cell in zone:
            # Leave the alarm's own cell alone so its tile colour stays true.
            if cell == position:
                continue

            # Find the cell's square of pixels in the image. The map is centred
            # in the frame, so shift the cell by the offset first.
            row, col = to_frame(cell, offset)
            rows = slice(row * cell_pixels, (row + 1) * cell_pixels)
            cols = slice(col * cell_pixels, (col + 1) * cell_pixels)

            # Lay the state's tinted glass over that square.
            image[rows, cols] = tint(image[rows, cols], state)


def draw_sight(
    draw: ImageDraw.ImageDraw,
    cells: frozenset[tuple[int, int]],
    offset: Sequence[int],
    cell_pixels: int = CELL_PIXELS,
) -> None:
    """
    Draw a line in the guard's colour around the outside edge of the cells the
    guard can see, so a video shows why an agent was caught. The cells come
    from guard_sight, the same rule the catch check uses.

    Only the outside edge is drawn: a side of a seen cell gets a line when the
    cell on the other side of it is not seen. Cells keep their own colours, so
    the outline never clashes with the zone tints underneath.

    Parameters:
        draw: A Pillow ImageDraw on the whole image. Changed in place.
        cells: The (row, col) map cells the guard sees, from guard_sight.
        offset: (row offset, col offset) of the map in the frame.
        cell_pixels: Side of one cell, in pixels.
    """
    # The outline is drawn in the guard's own colour.
    colour = FIGURES["guard"][1]

    for cell in cells:
        # Find this cell's square in the image. The map is centred in the
        # frame, so shift the cell by the offset first.
        row, col = to_frame(cell, offset)
        left = col * cell_pixels
        top = row * cell_pixels
        right = left + cell_pixels
        bottom = top + cell_pixels

        # Each side of the square, paired with the cell on the other side of
        # it (in map coordinates): above, below, to the left, to the right.
        sides = [
            ((cell[0] - 1, cell[1]), [(left, top), (right, top)]),
            ((cell[0] + 1, cell[1]), [(left, bottom), (right, bottom)]),
            ((cell[0], cell[1] - 1), [(left, top), (left, bottom)]),
            ((cell[0], cell[1] + 1), [(right, top), (right, bottom)]),
        ]

        # Draw a side only where the guard's view ends: the cell beyond it is
        # not seen. Sides between two seen cells stay blank, so only the outer
        # edge of the whole area gets a line.
        for neighbour, (start, end) in sides:
            if neighbour not in cells:
                draw.line([start, end], fill=colour, width=SIGHT_LINE_WIDTH)


def draw_figures(
    draw: ImageDraw.ImageDraw,
    positions: Mapping[str, Optional[tuple[int, int]]],
    offset: Sequence[int],
    show_letters: bool,
    cell_pixels: int = CELL_PIXELS,
) -> None:
    """
    Draw the thief, the hacker and the guard as discs in their cells, each with
    its letter from FIGURES when show_letters is on (card "Agent Lettering").
    A figure whose position is None (an agent that has exited) is not drawn.

    When the thief and the hacker share a cell (they both start on the
    entrance), each gets a half-width disc, the thief on the left and the
    hacker on the right, so neither hides the other.

    Parameters:
        draw: A Pillow ImageDraw on the whole image. Changed in place.
        positions: (row, col) of each figure in FIGURES, keyed by its name, or
            None.
        offset: (row offset, col offset) of the map in the frame.
        show_letters: Whether to write T, H and G on the discs.
        cell_pixels: Side of one cell, in pixels.
    """
    font = ImageFont.load_default()

    # Which part of its cell each figure gets, from its left edge to its right
    # edge as a fraction of the cell. Normally the whole cell; when the thief
    # and the hacker stand on the same cell, they split it in half.
    thief, hacker = positions.get("thief"), positions.get("hacker")
    halves = {}
    if thief is not None and thief == hacker:
        halves = {"thief": (0.0, 0.5), "hacker": (0.5, 1.0)}

    # Draw the thief, then the hacker, then the guard. The guard goes last so
    # it sits on top if it shares a cell with an agent.
    for figure, (letter, colour) in FIGURES.items():
        # An agent that has left the grid has no position, so skip it.
        position = positions.get(figure)
        if position is None:
            continue

        # Find the figure's cell in the image (shifted into the frame), then
        # the middle of its part of the cell.
        row, col = to_frame(position, offset)
        start, end = halves.get(figure, (0.0, 1.0))
        centre_x = (col + (start + end) / 2) * cell_pixels
        centre_y = (row + 0.5) * cell_pixels

        # A coloured disc a little narrower than its part of the cell.
        radius = (end - start) * cell_pixels / 2 - 2
        box = (
            centre_x - radius,
            centre_y - radius,
            centre_x + radius,
            centre_y + radius,
        )
        draw.ellipse(box, fill=colour)

        # Write T, H or G in the middle of the disc, unless letters are
        # turned off. anchor="mm" centres the text on that point.
        if show_letters:
            draw.text(
                (centre_x, centre_y), letter, fill="white", anchor="mm", font=font
            )


def draw_panel(
    draw: ImageDraw.ImageDraw,
    left: int,
    t: int,
    t_max: int,
) -> None:
    """
    Draw the panel right of the frame: the timer "t / T_max" at the top
    (card "Display a Timer"), then the legend (card "Map Legend"): a colour
    square and label for each tile type in TILE_NAMES and each zone state in
    ZONE_NAMES, then a lettered disc for the thief, the hacker and the guard,
    and last an outlined square for the guard's sight.

    Parameters:
        draw: A Pillow ImageDraw on the whole image. Changed in place.
        left: The panel's left edge in pixels (the frame's width).
        t: The current step.
        t_max: The episode's time limit, T_max.
    """
    font = ImageFont.load_default()

    # The timer at the top of the panel: which step this is, out of T_max.
    draw.text((left + 8, 8), f"time step = {t} / {t_max}", fill="black", font=font)

    # The legend's squares: every tile type, then every zone state, each as a
    # (colour, label) pair. A zone's square is its shade over a floor tile,
    # tinted the same way as on the map, so the two colours match.
    floor = np.array(hex_to_rgb(GRID_COLOURS[Tile.FLOOR]), dtype=np.uint8)
    squares = [(GRID_COLOURS[tile], name) for tile, name in TILE_NAMES.items()]
    squares += [
        (tuple(int(c) for c in tint(floor, state)), name)
        for state, name in ZONE_NAMES.items()
    ]

    # One row per square, 22 pixels apart, starting under the timer: a small
    # colour square with a black border, and its label to the right.
    for i, (colour, name) in enumerate(squares):
        y = 32 + i * 22
        draw.rectangle([left + 8, y, left + 22, y + 14], fill=colour, outline="black")
        draw.text((left + 30, y), name, fill="black", font=font)

    # Then the thief, hacker and guard: a small disc in each one's colour with
    # its letter, drawn like the figures on the map, and its name.
    for i, (figure, (letter, colour)) in enumerate(FIGURES.items()):
        y = 32 + (len(squares) + i) * 22
        draw.ellipse([left + 6, y - 2, left + 24, y + 16], fill=colour)
        draw.text((left + 15, y + 7), letter, fill="white", anchor="mm", font=font)
        draw.text((left + 30, y), figure.capitalize(), fill="black", font=font)

    # Last, the guard's sight: an empty square with an outline like the one
    # drawn around the seen cells on the map.
    y = 32 + (len(squares) + len(FIGURES)) * 22
    guard_colour = FIGURES["guard"][1]
    draw.rectangle(
        [left + 8, y, left + 22, y + 14],
        fill="white",
        outline=guard_colour,
        width=SIGHT_LINE_WIDTH,
    )
    draw.text((left + 30, y), "Guard sight", fill="black", font=font)


def render_frame(
    grid: np.ndarray,
    alarms: Alarms,
    thief_position: Optional[tuple[int, int]],
    hacker_position: Optional[tuple[int, int]],
    guard_position: Optional[tuple[int, int]],
    t: int,
    t_max: int,
    max_map_size: Sequence[int],
    show_letters: bool,
    guard_sight_radius: int,
) -> np.ndarray:
    """
    Draw one whole image: the tiles, the zones by state, the guard's sight,
    the figures, then the panel. This is what HeistEnv.render returns.

    Parameters:
        grid: The episode's map grid, as Tile values (unpadded).
        alarms: The episode's Alarms.
        thief_position: (row, col) of the thief, or None once it has exited.
        hacker_position: (row, col) of the hacker, or None once it has exited.
        guard_position: (row, col) of the guard.
        t: The current step.
        t_max: The episode's time limit, T_max.
        max_map_size: The padded frame as (width, height), from the config.
        show_letters: Whether to write T, H and G on the figures
            (render_letters in the config).
        guard_sight_radius: The guard's sight radius r, from the config, for
            the outline of the cells it sees.

    Returns:
        A uint8 array of shape image_size(max_map_size) + (3,).
    """
    # How far the map is shifted to sit in the middle of the frame.
    offset = frame_offset(grid.shape, max_map_size)

    # The map's tiles, with the alarm zones tinted by state on top.
    frame = draw_grid(grid, max_map_size)
    shade_zones(frame, alarms, offset)

    # A white canvas the size of the whole image. The map goes on the left;
    # the right part stays white for the panel.
    height, width = image_size(max_map_size)
    canvas = np.full((height, width, 3), 255, dtype=np.uint8)
    canvas[: frame.shape[0], : frame.shape[1], :] = frame

    # numpy can't draw text or circles, so hand the canvas to Pillow for the
    # rest.
    image = Image.fromarray(canvas)
    draw = ImageDraw.Draw(image)

    # The outline of what the guard can see, drawn before the figures so the
    # discs sit on top of it. guard_sight is the catch check's own rule.
    if guard_position is not None:
        sight = guard_sight(grid, guard_position, guard_sight_radius)
        draw_sight(draw, sight, offset)

    # The agents and the guard on the map, then the timer and legend in the
    # panel, which starts where the map ends.
    positions = {
        "thief": thief_position,
        "hacker": hacker_position,
        "guard": guard_position,
    }
    draw_figures(draw, positions, offset, show_letters)
    left = max_map_size[0] * CELL_PIXELS
    draw_panel(draw, left, t, t_max)

    # Back to a numpy array, which is what the video recorder saves.
    return np.asarray(image)
