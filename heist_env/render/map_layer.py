"""
Drawing the frame part of the image: the tiles, the alarm zones by state, the
outline of what the guard sees, and the thief, hacker and guard.
"""

from collections.abc import Mapping, Sequence
from typing import Optional

import numpy as np
from PIL import ImageColor, ImageDraw, ImageFont

from heist_env.alarms import Alarms
from heist_env.frame import pad_to_frame, to_frame
from heist_env.render.style import (
    CELL_PIXELS,
    FIGURES,
    GRID_LINE_COLOUR,
    GRID_LINE_WIDTH,
    SIGHT_LINE_WIDTH,
    carry_badge_box,
    zone_fill,
)
from heist_env.tiles import GRID_COLOURS, Tile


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
    # tile's colour at once, instead of looping over cells. Pillow's getrgb
    # turns "#RRGGBB" into (r, g, b).
    frame_height, frame_width = frame.shape
    image = np.zeros((frame_height, frame_width, 3), dtype=np.uint8)
    for tile, colour in GRID_COLOURS.items():
        image[frame == tile] = ImageColor.getrgb(colour)

    # Blow each pixel up into a cell_pixels x cell_pixels square: repeat every
    # row, then every column.
    image = np.repeat(image, cell_pixels, axis=0)
    image = np.repeat(image, cell_pixels, axis=1)
    return image


def shade_zones(
    draw: ImageDraw.ImageDraw,
    alarms: Alarms,
    offset: Sequence[int],
    cell_pixels: int = CELL_PIXELS,
) -> None:
    """
    Shade every cell of each alarm's zone in the colour for its state (card
    "Alarm state and episode video").

    The alarm's own cell is left as it is, so the painting stays blue and a
    hall alarm stays red, the colours the legend shows for them.

    Parameters:
        draw: A Pillow ImageDraw on the whole image, made in "RGBA" mode so
            the shade is laid over the tiles instead of covering them.
            Changed in place.
        alarms: The episode's Alarms, for the zones and their states.
        offset: (row offset, col offset) of the map in the frame, from
            frame_offset.
        cell_pixels: Side of one cell, in pixels.
    """
    # Go through every alarm. Its state picks the shade: yellow when armed,
    # red on alert, green while the hacker holds it.
    for position, zone, state in zip(alarms.positions, alarms.zones, alarms.states):
        fill = zone_fill(state)
        for cell in zone:
            # Leave the alarm's own cell alone so its tile colour stays true.
            if cell == position:
                continue

            # Find the cell's square of pixels in the image. The map is centred
            # in the frame, so shift the cell by the offset first.
            row, col = to_frame(cell, offset)
            left = col * cell_pixels
            top = row * cell_pixels

            # Lay the state's tinted glass over that square. Pillow's rectangle
            # includes its last pixel, hence the - 1.
            box = [left, top, left + cell_pixels - 1, top + cell_pixels - 1]
            draw.rectangle(box, fill=fill)


def draw_grid_lines(
    draw: ImageDraw.ImageDraw,
    max_map_size: Sequence[int],
    cell_pixels: int = CELL_PIXELS,
) -> None:
    """
    Draw a GRID_LINE_WIDTH line in GRID_LINE_COLOUR along every cell edge of
    the frame, padding included, so each cell has a thin border and the grid's
    shape is easy to see.

    It is drawn after the zone shades, so the tint doesn't recolour the lines,
    and before the guard's sight and the figures, which go on top.

    Parameters:
        draw: A Pillow ImageDraw on the whole image. Changed in place.
        max_map_size: The padded frame as (width, height), from the config.
        cell_pixels: Side of one cell, in pixels.
    """
    # The frame's size in pixels: one cell_pixels square per cell.
    frame_width = max_map_size[0] * cell_pixels
    frame_height = max_map_size[1] * cell_pixels

    # One vertical line on the left edge of every column, plus one more for the
    # right edge of the last column. That last one would be one pixel past the
    # frame, in the panel, so min() pulls it back to the frame's last pixel.
    for col in range(max_map_size[0] + 1):
        x = min(col * cell_pixels, frame_width - 1)
        draw.line(
            [(x, 0), (x, frame_height - 1)],
            fill=GRID_LINE_COLOUR,
            width=GRID_LINE_WIDTH,
        )

    # The same for the rows: a horizontal line on the top edge of every row,
    # plus one for the bottom edge of the last row.
    for row in range(max_map_size[1] + 1):
        y = min(row * cell_pixels, frame_height - 1)
        draw.line(
            [(0, y), (frame_width - 1, y)],
            fill=GRID_LINE_COLOUR,
            width=GRID_LINE_WIDTH,
        )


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
    thief_carrying: bool = False,
) -> None:
    """
    Draw the thief, the hacker and the guard as discs in their cells, each with
    its letter from FIGURES when show_letters is on (card "Agent Lettering").
    A figure whose position is None (an agent that has exited) is not drawn.

    While the thief carries the painting, its disc gets a small square in the
    painting's blue in its top-right corner (carry_badge_box), so a video shows
    when the steal happened.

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
        thief_carrying: Whether the thief carries the painting, which adds
            the badge to its disc.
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

        # While the thief carries the painting, a small blue square in the
        # top-right corner of its disc. Drawn before the letter, so the letter
        # stays on top where they touch on a half-width disc.
        if figure == "thief" and thief_carrying:
            draw.rectangle(
                carry_badge_box(centre_x, centre_y, radius),
                fill=GRID_COLOURS[Tile.PAINTING],
                outline="black",
            )

        # Write T, H or G in the middle of the disc, unless letters are
        # turned off. anchor="mm" centres the text on that point.
        if show_letters:
            draw.text(
                (centre_x, centre_y), letter, fill="white", anchor="mm", font=font
            )
