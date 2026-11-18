"""
Drawing the panel right of the frame: the timer and the legend.
"""

from PIL import ImageDraw, ImageFont

from heist_env.render.style import (
    FIGURES,
    SIGHT_LINE_WIDTH,
    ZONE_NAMES,
    carry_badge_box,
    zone_fill,
)
from heist_env.tiles import GRID_COLOURS, TILE_NAMES, Tile

# Top of the legend's first row, and the distance between rows, in pixels.
LEGEND_TOP = 32
ROW_HEIGHT = 22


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
    then the thief's disc with the carry badge, and last an outlined square
    for the guard's sight.

    Parameters:
        draw: A Pillow ImageDraw on the whole image, made in "RGBA" mode so
            the zone squares are tinted the same way as on the map. Changed in
            place.
        left: The panel's left edge in pixels (the frame's width).
        t: The current step.
        t_max: The episode's time limit, T_max.
    """
    font = ImageFont.load_default()

    # The timer at the top of the panel: which step this is, out of T_max.
    draw.text((left + 8, 8), f"time step = {t} / {t_max}", fill="black", font=font)

    # One legend row per item, ROW_HEIGHT pixels apart, starting under the
    # timer. Each row has a small symbol and its label to the right.
    def row_top(row: int) -> int:
        return LEGEND_TOP + row * ROW_HEIGHT

    def square(row: int) -> list[int]:
        y = row_top(row)
        return [left + 8, y, left + 22, y + 14]

    def label(row: int, name: str) -> None:
        draw.text((left + 30, row_top(row)), name, fill="black", font=font)

    row = 0

    # Every tile type: a square in its colour with a black border.
    for tile, name in TILE_NAMES.items():
        draw.rectangle(square(row), fill=GRID_COLOURS[tile], outline="black")
        label(row, name)
        row += 1

    # Every zone state: a floor square with the zone's shade laid over it, the
    # same way shade_zones does it on the map, so the two colours match.
    for state, name in ZONE_NAMES.items():
        draw.rectangle(square(row), fill=GRID_COLOURS[Tile.FLOOR])
        draw.rectangle(square(row), fill=zone_fill(state), outline="black")
        label(row, name)
        row += 1

    # The thief, hacker and guard: a small disc in each one's colour with its
    # letter, drawn like the figures on the map, and its name.
    def disc(row: int, letter: str, colour: str) -> None:
        y = row_top(row)
        draw.ellipse([left + 6, y - 2, left + 24, y + 16], fill=colour)
        draw.text((left + 15, y + 7), letter, fill="white", anchor="mm", font=font)

    for figure, (letter, colour) in FIGURES.items():
        disc(row, letter, colour)
        label(row, figure.capitalize())
        row += 1

    # The thief carrying the painting: its disc with the carry badge, drawn by
    # the same carry_badge_box as on the map. The disc above has its centre at
    # (left + 15, y + 7) and a radius of 9.
    letter, colour = FIGURES["thief"]
    disc(row, letter, colour)
    draw.rectangle(
        carry_badge_box(left + 15, row_top(row) + 7, 9),
        fill=GRID_COLOURS[Tile.PAINTING],
        outline="black",
    )
    label(row, "Thief + painting")
    row += 1

    # Last, the guard's sight: an empty square with an outline like the one
    # drawn around the seen cells on the map.
    draw.rectangle(
        square(row),
        fill="white",
        outline=FIGURES["guard"][1],
        width=SIGHT_LINE_WIDTH,
    )
    label(row, "Guard sight")
