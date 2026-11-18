"""
Putting the layers together into the one image HeistEnv.render returns.
"""

from collections.abc import Sequence
from typing import Optional

import numpy as np
from PIL import Image, ImageDraw

from heist_env.alarms import Alarms
from heist_env.frame import frame_offset
from heist_env.guard import guard_sight
from heist_env.render.map_layer import (
    draw_figures,
    draw_grid,
    draw_sight,
    shade_zones,
    draw_grid_lines,
)
from heist_env.render.panel import draw_panel
from heist_env.render.style import CELL_PIXELS, image_size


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
    thief_carrying: bool = False,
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
        thief_carrying: Whether the thief carries the painting, which draws
            the carry badge on its disc. Last and False by default, so calls
            from before the steal badge still work.

    Returns:
        A uint8 array of shape image_size(max_map_size) + (3,).
    """
    # How far the map is shifted to sit in the middle of the frame.
    offset = frame_offset(grid.shape, max_map_size)

    # A white canvas the size of the whole image, with the map's tiles on the
    # left. The right part stays white for the panel.
    frame = draw_grid(grid, max_map_size)
    height, width = image_size(max_map_size)
    canvas = np.full((height, width, 3), 255, dtype=np.uint8)
    canvas[: frame.shape[0], : frame.shape[1], :] = frame

    # numpy can't draw text or circles, so hand the canvas to Pillow for the
    # rest. "RGBA" mode lets a fill be see-through, which the zone shades
    # need; solid colours draw as normal.
    image = Image.fromarray(canvas)
    draw = ImageDraw.Draw(image, "RGBA")

    # The alarm zones, tinted by state over the tiles.
    shade_zones(draw, alarms, offset)

    # A thin gray border around every cell, so the grid's shape is easy to
    # see. After the zone shades, so the tint doesn't recolour the lines;
    # before the guard's sight and the figures, which go on top of them.
    draw_grid_lines(draw, max_map_size)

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
    draw_figures(draw, positions, offset, show_letters, thief_carrying=thief_carrying)
    left = max_map_size[0] * CELL_PIXELS
    draw_panel(draw, left, t, t_max)

    # Back to a numpy array, which is what the video recorder saves.
    return np.asarray(image)
