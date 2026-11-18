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
the centring offset before they are drawn. Drawing needs Pillow, which the
codebase already installs through imageio. Only this package imports it, and
HeistEnv imports this package only inside render(), so training without video
never needs Pillow.

The code is split into four modules; import from here, not from them, so
callers don't depend on the split:
    style: the sizes and colours of everything drawn, and image_size.
    map_layer: the frame: tiles, zones, grid lines, the guard's sight and the
        figures.
    panel: the timer and the legend right of the frame.
    image: render_frame, which puts the layers together.

Imports go one way: style <- map_layer, panel <- image. Nothing outside the
package imports it except HeistEnv.render.
"""

from heist_env.render.image import render_frame
from heist_env.render.map_layer import (
    draw_figures,
    draw_grid,
    draw_grid_lines,
    draw_sight,
    shade_zones,
)
from heist_env.render.panel import draw_panel
from heist_env.render.style import (
    CARRY_BADGE_SHARE,
    CELL_PIXELS,
    FIGURES,
    GRID_LINE_COLOUR,
    GRID_LINE_WIDTH,
    PANEL_WIDTH,
    SIGHT_LINE_WIDTH,
    ZONE_NAMES,
    ZONE_SHADES,
    carry_badge_box,
    image_size,
    zone_fill,
)

__all__ = [
    "CARRY_BADGE_SHARE",
    "CELL_PIXELS",
    "FIGURES",
    "GRID_LINE_COLOUR",
    "GRID_LINE_WIDTH",
    "PANEL_WIDTH",
    "SIGHT_LINE_WIDTH",
    "ZONE_NAMES",
    "ZONE_SHADES",
    "carry_badge_box",
    "draw_figures",
    "draw_grid",
    "draw_grid_lines",
    "draw_panel",
    "draw_sight",
    "image_size",
    "render_frame",
    "shade_zones",
    "zone_fill",
]
