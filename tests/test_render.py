import gymnasium as gym
import numpy as np
import pytest
from limits import GEN_KWARGS, LIMITS
from PIL import Image, ImageColor, ImageDraw
from sample_map import ENTRANCE, HALL_ALARM, MAP, PAINTING

from heist_env.alarms import PAINTING_ALARM, Alarms, AlarmState
from heist_env.comm_map import CHANNELS, CommunicatorMap
from heist_env.frame import frame_offset, pad_to_frame, to_frame
from heist_env.grid_map import parse_map
from heist_env.guard import guard_sight
from heist_env.map_generator import generate_map
from heist_env.render import (
    CELL_PIXELS,
    FIGURES,
    GRID_LINE_COLOUR,
    PANEL_WIDTH,
    SIGHT_LINE_WIDTH,
    ZONE_NAMES,
    ZONE_SHADES,
    carry_badge_box,
    draw_grid,
    draw_grid_lines,
    image_size,
    render_frame,
    shade_zones,
    zone_fill,
)
from heist_env.tiles import GRID_COLOURS, TILE_NAMES, Tile

# The padded frame from configs/env/heist.yaml, as (width, height).
FRAME = (16, 12)

# The sample 10x10 map sits at (1, 3) in the frame.
SMALL = frame_offset((10, 10), FRAME)

# The guard's sight radius from the config.
SIGHT = 1

# The frame part of the image ends here; the panel starts.
FRAME_WIDTH_PIXELS = FRAME[0] * CELL_PIXELS


def rgb(colour):
    """
    Return a "#RRGGBB" colour as a uint8 array, to compare with pixels.
    """
    return np.array(ImageColor.getrgb(colour), dtype=np.uint8)


def shaded(colour, state):
    """
    Return what a cell of this colour should look like under a zone's shade:
    (1 - opacity) * colour + opacity * shade, as floats. Pillow rounds to whole
    numbers, so compare with close().
    """
    shade, opacity = ZONE_SHADES[state]
    return (1 - opacity) * rgb(colour) + opacity * rgb(shade)


def close(pixels, expected):
    """
    Return True if every pixel is within 1 of the expected colour, the most
    Pillow's rounding can move it.
    """
    return np.abs(pixels.astype(np.float64) - expected).max() <= 1


def draw_zones(grid, alarms):
    """
    Return the sample map's tiles with its zones shaded, drawn the way
    render_frame does it: through a Pillow ImageDraw in "RGBA" mode.
    """
    image = Image.fromarray(draw_grid(grid, FRAME))
    shade_zones(ImageDraw.Draw(image, "RGBA"), alarms, SMALL)
    return np.asarray(image)


def square(image, frame_cell):
    """
    Return the pixels of one frame cell's square in an image.
    """
    row, col = frame_cell
    return image[
        row * CELL_PIXELS : (row + 1) * CELL_PIXELS,
        col * CELL_PIXELS : (col + 1) * CELL_PIXELS,
    ]


def disc_pixel(image, frame_cell, left=0.0, right=1.0):
    """
    Return a pixel inside the disc drawn on part of a frame cell (left to
    right, as fractions of the cell): a quarter of the disc's width left of
    its middle, so it misses the letter.
    """
    row, col = frame_cell
    width = (right - left) * CELL_PIXELS
    x = int(col * CELL_PIXELS + left * CELL_PIXELS + width / 2 - width / 4)
    y = row * CELL_PIXELS + CELL_PIXELS // 2
    return image[y, x]


@pytest.fixture
def sample():
    """
    Fixture for the sample 10x10 map and its alarms, all ARMED. Alarm 0 is the
    painting's, alarm 1 the hall alarm at (3, 3).
    """
    grid_map = parse_map("\n".join(MAP), **LIMITS)
    return grid_map, Alarms(grid_map, radius=1)


def frame_of(
    sample, thief=None, hacker=None, guard=None, t=0, letters=False, carrying=False
):
    """
    Return render_frame on the sample map. Letters are off by default, so a
    disc's colour can be read anywhere inside it.
    """
    grid_map, alarms = sample
    return render_frame(
        grid_map.grid,
        alarms,
        thief,
        hacker,
        guard,
        t,
        147,
        FRAME,
        letters,
        SIGHT,
        thief_carrying=carrying,
    )


def badge_pixel(image, frame_cell):
    """
    Return the pixel in the middle of the carry badge on a whole-cell disc,
    worked out the way draw_figures places it.
    """
    row, col = frame_cell
    radius = CELL_PIXELS / 2 - 2
    left, top, right, bottom = carry_badge_box(
        (col + 0.5) * CELL_PIXELS, (row + 0.5) * CELL_PIXELS, radius
    )
    return image[int((top + bottom) / 2), int((left + right) / 2)]


# Colours and size


@pytest.mark.parametrize(
    "state, colour",
    [
        (AlarmState.ARMED, (255, 195, 0)),
        (AlarmState.ALERT, (228, 50, 50)),
        (AlarmState.DISABLED, (27, 127, 59)),
    ],
)
def test_zone_fill_is_the_shade_at_a_quarter_opacity(state, colour):
    """
    Test the zone colours: golden yellow when armed, stop red on alert, dark
    green while held, each at opacity 0.25 (64 out of 255 for Pillow).
    """
    assert zone_fill(state) == colour + (64,)


def test_every_zone_state_has_its_own_colour():
    """
    Test that the three states look different on a floor cell, so a video
    shows each one.
    """
    floor = GRID_COLOURS[Tile.FLOOR]
    looks = [tuple(np.round(shaded(floor, state))) for state in AlarmState]

    assert len(set(looks)) == len(AlarmState)


def test_a_disabled_zone_is_not_mistaken_for_the_entrance():
    """
    Test that a held zone's green is far from the entrance's green (more than
    40 in some channel), so the two can't be confused.
    """
    held = shaded(GRID_COLOURS[Tile.FLOOR], AlarmState.DISABLED)
    entrance = rgb(GRID_COLOURS[Tile.ENTRANCE_EXIT])

    assert np.abs(held - entrance).max() > 40


def test_image_is_the_frame_plus_the_panel():
    """
    Test that the image is the 16x12 frame of 32-pixel cells plus the panel to
    its right: 384 x 688 with the default config.
    """
    assert image_size(FRAME) == (12 * CELL_PIXELS, 16 * CELL_PIXELS + PANEL_WIDTH)
    assert image_size(FRAME) == (384, 688)


@pytest.mark.parametrize("seed", range(5))
def test_image_size_is_the_same_on_every_map(seed):
    """
    Test that maps of different sizes all give images of the same size, so
    every frame of a video matches.
    """
    grid_map = generate_map(seed, **GEN_KWARGS)
    alarms = Alarms(grid_map, radius=1 if max(grid_map.grid.shape) <= 12 else 2)

    image = render_frame(
        grid_map.grid, alarms, None, None, None, 0, 1, FRAME, True, SIGHT
    )

    assert image.shape == image_size(FRAME) + (3,)
    assert image.dtype == np.uint8


# The grid


def test_every_cell_is_a_square_of_its_tile_colour(sample):
    """
    Test that each frame cell is a full square in its tile's colour, padding
    included, so the map is drawn centred in the frame.
    """
    grid_map, _ = sample
    frame = pad_to_frame(grid_map.grid, FRAME)

    image = draw_grid(grid_map.grid, FRAME)

    assert image.shape == (12 * CELL_PIXELS, 16 * CELL_PIXELS, 3)
    for (row, col), tile in np.ndenumerate(frame):
        assert (square(image, (row, col)) == rgb(GRID_COLOURS[tile])).all()


def test_the_small_map_is_centred_in_padding(sample):
    """
    Test that the 10x10 map's top-left cell lands on frame cell (1, 3), with
    padding in the cells before it.
    """
    grid_map, _ = sample
    image = draw_grid(grid_map.grid, FRAME)
    padding = rgb(GRID_COLOURS[Tile.PADDING])

    assert (square(image, (0, 3)) == padding).all()
    assert (square(image, (1, 2)) == padding).all()
    assert (square(image, (1, 3)) == rgb(GRID_COLOURS[Tile.WALL])).all()
    assert (
        square(image, to_frame(ENTRANCE, SMALL))
        == rgb(GRID_COLOURS[Tile.ENTRANCE_EXIT])
    ).all()


# Alarm zones


@pytest.mark.parametrize(
    "act, state",
    [
        (None, AlarmState.ARMED),
        ("trip", AlarmState.ALERT),
        ("hack", AlarmState.DISABLED),
    ],
)
def test_a_zone_is_tinted_for_its_state(sample, act, state):
    """
    Test that every floor cell of the hall alarm's zone is floor tinted in the
    shade for the alarm's state.
    """
    grid_map, alarms = sample
    if act:
        getattr(alarms, act)(1)

    image = draw_zones(grid_map.grid, alarms)

    expected = shaded(GRID_COLOURS[Tile.FLOOR], state)
    for cell in alarms.zones[1] - {HALL_ALARM}:
        assert close(square(image, to_frame(cell, SMALL)), expected), cell


def test_the_alarms_own_cell_keeps_its_colour(sample):
    """
    Test that the painting and the hall alarm cell are not tinted, so they keep
    the colours the legend shows.
    """
    grid_map, alarms = sample

    image = draw_zones(grid_map.grid, alarms)

    assert (
        square(image, to_frame(PAINTING, SMALL)) == rgb(GRID_COLOURS[Tile.PAINTING])
    ).all()
    assert (
        square(image, to_frame(HALL_ALARM, SMALL)) == rgb(GRID_COLOURS[Tile.ALARM])
    ).all()


def test_cells_outside_every_zone_are_not_tinted(sample):
    """
    Test that shading only changes zone cells.
    """
    grid_map, alarms = sample
    before = draw_grid(grid_map.grid, FRAME)

    image = draw_zones(grid_map.grid, alarms)

    in_zone = {to_frame(cell, SMALL) for zone in alarms.zones for cell in zone}
    for row in range(12):
        for col in range(16):
            if (row, col) not in in_zone:
                assert (square(image, (row, col)) == square(before, (row, col))).all()


# Grid lines

FRAME_HEIGHT_PIXELS = FRAME[1] * CELL_PIXELS


def test_every_cell_edge_is_a_grid_line(sample):
    """
    Test that every cell of the frame, padding and walls included, has a light
    gray line along its left and top edges, and the frame has one along its
    right and bottom edges, over the zone tints too.
    """
    gray = rgb(GRID_LINE_COLOUR)
    image = frame_of(sample)

    for row in range(FRAME[1]):
        for col in range(FRAME[0]):
            top, left = row * CELL_PIXELS, col * CELL_PIXELS
            middle = CELL_PIXELS // 2
            assert (image[top, left + middle] == gray).all(), (row, col)
            assert (image[top + middle, left] == gray).all(), (row, col)
    assert (image[:FRAME_HEIGHT_PIXELS, FRAME_WIDTH_PIXELS - 1] == gray).all()
    assert (image[FRAME_HEIGHT_PIXELS - 1, :FRAME_WIDTH_PIXELS] == gray).all()


def test_grid_lines_leave_the_inside_of_each_cell(sample):
    """
    Test that the lines are one pixel wide: just inside each line, the cell
    keeps its own tile colour. Zone cells are skipped, since they are tinted.
    """
    grid_map, alarms = sample
    frame = pad_to_frame(grid_map.grid, FRAME)
    tinted = {to_frame(cell, SMALL) for zone in alarms.zones for cell in zone}
    image = frame_of(sample)

    for (row, col), tile in np.ndenumerate(frame):
        if (row, col) in tinted:
            continue
        inside = image[row * CELL_PIXELS + 1, col * CELL_PIXELS + 1]
        assert (inside == rgb(GRID_COLOURS[tile])).all(), (row, col)


def test_grid_lines_stay_out_of_the_panel(sample):
    """
    Test that the lines stop at the frame: the panel's first column of pixels
    stays white.
    """
    image = frame_of(sample)

    assert (image[:, FRAME_WIDTH_PIXELS] == 255).all()


def test_the_sight_outline_goes_over_the_grid_lines(sample):
    """
    Test the drawing order: the guard's sight outline runs along grid lines,
    and is drawn after them, so it shows in the guard's colour, not gray.
    """
    guard = (5, 5)
    image = frame_of(sample, guard=guard)

    # The guard sees the cell above it, whose top edge is the outline's top.
    row, col = to_frame((guard[0] - 1, guard[1]), SMALL)
    edge = image[row * CELL_PIXELS, col * CELL_PIXELS + CELL_PIXELS // 2]
    assert (edge == rgb(FIGURES["guard"][1])).all()


# Figures


@pytest.mark.parametrize("figure", ["thief", "hacker", "guard"])
def test_each_figure_is_a_disc_on_its_cell(sample, figure):
    """
    Test that each figure is drawn in its colour on its own frame cell.
    """
    position = (5, 5)

    image = frame_of(sample, **{figure: position})

    colour = rgb(FIGURES[figure][1])
    assert (disc_pixel(image, to_frame(position, SMALL)) == colour).all()


def test_an_exited_agent_is_not_drawn(sample):
    """
    Test that agents with no position (exited) draw nothing anywhere: the
    frame is exactly the tiles, the shaded zones and the grid lines.
    """
    grid_map, alarms = sample
    expected = Image.fromarray(draw_zones(grid_map.grid, alarms))
    draw_grid_lines(ImageDraw.Draw(expected, "RGBA"), FRAME)
    expected = np.asarray(expected)

    image = frame_of(sample, thief=None, hacker=None, guard=None)

    assert np.array_equal(image[:, :FRAME_WIDTH_PIXELS], expected)


def test_agents_on_one_cell_split_it(sample):
    """
    Test that when the thief and the hacker share a cell (as at the start),
    the thief is drawn in the left half and the hacker in the right, so both
    show.
    """
    image = frame_of(sample, thief=ENTRANCE, hacker=ENTRANCE)

    cell = to_frame(ENTRANCE, SMALL)
    thief = disc_pixel(image, cell, 0.0, 0.5)
    hacker = disc_pixel(image, cell, 0.5, 1.0)
    assert (thief == rgb(FIGURES["thief"][1])).all()
    assert (hacker == rgb(FIGURES["hacker"][1])).all()


def test_agents_on_different_cells_use_the_whole_cell(sample):
    """
    Test that the split only happens on a shared cell: apart, each agent's
    disc covers the middle of its cell.
    """
    image = frame_of(sample, thief=(4, 4), hacker=(4, 5))

    for name, position in (("thief", (4, 4)), ("hacker", (4, 5))):
        row, col = to_frame(position, SMALL)
        middle = image[row * CELL_PIXELS + 16, col * CELL_PIXELS + 16]
        assert (middle == rgb(FIGURES[name][1])).all(), name


def test_the_guard_is_drawn_on_top(sample):
    """
    Test that when the guard shares a cell with both agents, its disc is the
    one on top.
    """
    image = frame_of(sample, thief=(4, 5), hacker=(4, 5), guard=(4, 5))

    row, col = to_frame((4, 5), SMALL)
    middle = image[row * CELL_PIXELS + 16, col * CELL_PIXELS + 16]
    assert (middle == rgb(FIGURES["guard"][1])).all()


def test_letters_only_change_the_figure_cells(sample):
    """
    Test that turning letters on only changes pixels in the figures' cells, and
    every pixel it changes gets lighter (white text on a dark disc; Pillow
    smooths the edges, so they are near-white rather than pure white).
    """
    positions = dict(thief=(2, 2), hacker=(5, 5), guard=(7, 3))

    plain = frame_of(sample, **positions, letters=False)
    lettered = frame_of(sample, **positions, letters=True)

    changed = (plain != lettered).any(axis=2)
    ys, xs = np.nonzero(changed)
    cells = {(int(y) // CELL_PIXELS, int(x) // CELL_PIXELS) for y, x in zip(ys, xs)}
    assert cells == {to_frame(p, SMALL) for p in positions.values()}
    brightness = lettered.astype(int).sum(axis=2) - plain.astype(int).sum(axis=2)
    assert (brightness[changed] > 0).all()


# The carry badge


def test_a_carrying_thief_gets_the_badge(sample):
    """
    Test that while the thief carries the painting, its disc has a square in
    the painting's blue in the top-right corner, and before the steal that
    spot is the thief's own colour.
    """
    position = (5, 5)
    cell = to_frame(position, SMALL)

    before = frame_of(sample, thief=position, carrying=False)
    after = frame_of(sample, thief=position, carrying=True)

    assert (badge_pixel(before, cell) == rgb(FIGURES["thief"][1])).all()
    assert (badge_pixel(after, cell) == rgb(GRID_COLOURS[Tile.PAINTING])).all()


def test_the_badge_only_changes_the_thiefs_cell(sample):
    """
    Test that carrying only changes pixels in the thief's cell: the hacker,
    the guard and the rest of the frame look the same, and so does the panel.
    """
    positions = dict(thief=(2, 2), hacker=(5, 5), guard=(7, 3))

    plain = frame_of(sample, **positions, letters=True)
    carrying = frame_of(sample, **positions, letters=True, carrying=True)

    ys, xs = np.nonzero((plain != carrying).any(axis=2))
    cells = {(int(y) // CELL_PIXELS, int(x) // CELL_PIXELS) for y, x in zip(ys, xs)}
    assert cells == {to_frame(positions["thief"], SMALL)}


def test_the_badge_stays_on_the_thiefs_half_of_a_shared_cell(sample):
    """
    Test that when the thief and the hacker share a cell, the badge shrinks
    with the thief's half-width disc: it changes only the thief's (left) half,
    covers under a third of the thief's disc (a whole-cell badge would hide
    most of it), the hacker's half keeps its colour, and the badge is still
    painted blue.
    """
    plain = frame_of(sample, thief=ENTRANCE, hacker=ENTRANCE)
    carrying = frame_of(sample, thief=ENTRANCE, hacker=ENTRANCE, carrying=True)

    row, col = to_frame(ENTRANCE, SMALL)
    before = square(plain, (row, col))
    cell = square(carrying, (row, col))
    changed = (before != cell).any(axis=2)
    _, xs = np.nonzero(changed)
    assert changed.any()
    assert xs.max() < CELL_PIXELS // 2
    thief_disc = (before == rgb(FIGURES["thief"][1])).all(axis=2)
    assert changed.sum() < thief_disc.sum() / 3
    painting = rgb(GRID_COLOURS[Tile.PAINTING])
    assert (cell[changed] == painting).all(axis=1).any()
    hacker = disc_pixel(carrying, (row, col), 0.5, 1.0)
    assert (hacker == rgb(FIGURES["hacker"][1])).all()


def test_an_exited_thief_draws_no_badge(sample):
    """
    Test that once the thief has exited with the painting (no position),
    carrying draws nothing: the frame is the same as with carrying off.
    """
    plain = frame_of(sample, thief=None, hacker=(5, 5))
    carrying = frame_of(sample, thief=None, hacker=(5, 5), carrying=True)

    assert np.array_equal(plain, carrying)


@pytest.mark.parametrize("seed", range(10))
def test_figures_line_up_with_the_communicators_grid(seed):
    """
    Test on random maps of many sizes that a figure is drawn on the frame cell
    the communicator's grid marks for it, so the renderer uses the same
    centring as the observations.
    """
    grid_map = generate_map(seed, **GEN_KWARGS)
    alarms = Alarms(grid_map, radius=1 if max(grid_map.grid.shape) <= 12 else 2)
    comm = CommunicatorMap.from_grid_map(grid_map, max_map_size=FRAME)
    marked = comm.to_channels(None, grid_map.painting)[CHANNELS.index("hacker")]
    (row,), (col,) = np.nonzero(marked)

    image = render_frame(
        grid_map.grid, alarms, None, grid_map.painting, None, 0, 1, FRAME, False, SIGHT
    )

    assert (disc_pixel(image, (row, col)) == rgb(FIGURES["hacker"][1])).all()
    corner = image[row * CELL_PIXELS + 1, col * CELL_PIXELS + 1]
    assert (corner == rgb(GRID_COLOURS[Tile.PAINTING])).all()


# The guard's sight


def side_midpoints(frame_cell):
    """
    Return the pixel in the middle of each side of a frame cell's square, as
    {(d_row, d_col): (y, x)}, keyed by the step to the cell on that side.
    """
    row, col = frame_cell
    top, left = row * CELL_PIXELS, col * CELL_PIXELS
    middle = CELL_PIXELS // 2
    return {
        (-1, 0): (top, left + middle),
        (1, 0): (top + CELL_PIXELS, left + middle),
        (0, -1): (top + middle, left),
        (0, 1): (top + middle, left + CELL_PIXELS),
    }


def assert_outline_matches_sight(image, grid, guard, offset, radius):
    """
    Assert that every side of every cell the guard sees is outlined in the
    guard's colour exactly when the cell beyond it is not seen.
    """
    seen = guard_sight(grid, guard, radius)
    colour = rgb(FIGURES["guard"][1])
    for cell in seen:
        for (d_row, d_col), (y, x) in side_midpoints(to_frame(cell, offset)).items():
            beyond = (cell[0] + d_row, cell[1] + d_col)
            outlined = (image[y, x] == colour).all()
            assert outlined == (beyond not in seen), (cell, beyond)


@pytest.mark.parametrize(
    "guard",
    [(5, 5), (8, 1), (1, 1), (4, 4)],
    ids=["open floor", "corner", "next to the entrance", "on the hall alarm's zone"],
)
def test_the_outline_traces_what_the_guard_sees(sample, guard):
    """
    Test on the sample map that the outline runs around the outside of the
    guard's sight and nowhere inside it, including where walls cut it short.
    """
    grid_map, _ = sample

    image = frame_of(sample, guard=guard)

    assert_outline_matches_sight(image, grid_map.grid, guard, SMALL, SIGHT)


@pytest.mark.parametrize("seed", range(5))
def test_the_outline_matches_guard_sight_on_random_maps(seed):
    """
    Test on random maps of different sizes, with interior walls, that the
    outline is drawn from guard_sight, the catch check's own rule.
    """
    grid_map = generate_map(seed, **GEN_KWARGS)
    alarms = Alarms(grid_map, radius=1 if max(grid_map.grid.shape) <= 12 else 2)
    offset = frame_offset(grid_map.grid.shape, FRAME)
    floor = list(zip(*np.nonzero(grid_map.grid == Tile.FLOOR)))
    guard = tuple(int(v) for v in floor[len(floor) // 2])

    image = render_frame(
        grid_map.grid, alarms, None, None, guard, 0, 1, FRAME, False, SIGHT
    )

    assert_outline_matches_sight(image, grid_map.grid, guard, offset, SIGHT)


@pytest.mark.parametrize("radius", [0, 1, 2])
def test_the_outline_follows_the_sight_radius(sample, radius):
    """
    Test that the outline uses the sight radius it is given (the config's
    guard_sight_radius): 0 is the guard's own cell, 2 a 5x5 square.
    """
    grid_map, alarms = sample
    guard = (5, 5)

    image = render_frame(
        grid_map.grid, alarms, None, None, guard, 0, 1, FRAME, False, radius
    )

    assert_outline_matches_sight(image, grid_map.grid, guard, SMALL, radius)


def test_no_guard_draws_no_outline(sample):
    """
    Test that without a guard nothing is outlined: no pixel in the frame has
    the guard's colour.
    """
    image = frame_of(sample, thief=(2, 2), hacker=(5, 5))

    frame = image[:, :FRAME_WIDTH_PIXELS]
    assert not (frame == rgb(FIGURES["guard"][1])).all(axis=2).any()


# The panel


def test_the_timer_only_changes_the_panel(sample):
    """
    Test that a different time step changes the panel and leaves the frame
    alone.
    """
    early = frame_of(sample, t=0)
    late = frame_of(sample, t=146)

    assert np.array_equal(early[:, :FRAME_WIDTH_PIXELS], late[:, :FRAME_WIDTH_PIXELS])
    assert not np.array_equal(
        early[:, FRAME_WIDTH_PIXELS:], late[:, FRAME_WIDTH_PIXELS:]
    )


def legend_swatch(image, row):
    """
    Return the middle pixel of the legend's square or disc on a given row.
    """
    return image[32 + row * 22 + 7, FRAME_WIDTH_PIXELS + 15]


def test_legend_tile_squares_match_the_map(sample):
    """
    Test that each tile type's legend square is that tile's map colour.
    """
    image = frame_of(sample)

    for row, tile in enumerate(TILE_NAMES):
        assert (legend_swatch(image, row) == rgb(GRID_COLOURS[tile])).all(), tile


@pytest.mark.parametrize(
    "act, state",
    [
        (None, AlarmState.ARMED),
        ("trip", AlarmState.ALERT),
        ("hack", AlarmState.DISABLED),
    ],
)
def test_legend_zone_squares_match_the_map(sample, act, state):
    """
    Test that each zone state's legend square is exactly the colour a floor
    cell in that zone has on the map, not the shade at full strength.
    """
    _, alarms = sample
    if act:
        getattr(alarms, act)(1)
    zone_cell = (HALL_ALARM[0], HALL_ALARM[1] + 1)
    assert zone_cell in alarms.zones[1]

    image = frame_of(sample)

    row = len(TILE_NAMES) + list(ZONE_NAMES).index(state)
    on_map = square(image, to_frame(zone_cell, SMALL))[4, 4]
    assert (legend_swatch(image, row) == on_map).all()
    assert close(on_map, shaded(GRID_COLOURS[Tile.FLOOR], state))


def test_legend_ends_with_the_guard_sight_outline(sample):
    """
    Test that the legend's last row is an empty square outlined in the
    guard's colour, like the outline on the map.
    """
    image = frame_of(sample)
    # After the tiles, the zones, the figures and the carrying thief.
    row = len(TILE_NAMES) + len(ZONE_NAMES) + len(FIGURES) + 1
    top = 32 + row * 22

    border = image[top + 7, FRAME_WIDTH_PIXELS + 8]
    inside = image[top + 7, FRAME_WIDTH_PIXELS + 15]
    assert (border == rgb(FIGURES["guard"][1])).all()
    assert (inside == 255).all()
    assert SIGHT_LINE_WIDTH == 2


def test_legend_shows_the_figures(sample):
    """
    Test that the legend ends with a disc for the thief, the hacker and the
    guard, in their map colours.
    """
    image = frame_of(sample)

    for i, (figure, (_, colour)) in enumerate(FIGURES.items()):
        row = len(TILE_NAMES) + len(ZONE_NAMES) + i
        pixel = image[32 + row * 22 + 7, FRAME_WIDTH_PIXELS + 10]
        assert (pixel == rgb(colour)).all(), figure


def legend_row(image, row):
    """
    Return the pixels of one legend row's symbol: the disc's box, from 2
    above the row's top to 16 below, 6 to 24 right of the panel's edge.
    """
    top = 32 + row * 22
    return image[top - 2 : top + 17, FRAME_WIDTH_PIXELS + 6 : FRAME_WIDTH_PIXELS + 25]


def test_legend_shows_the_carrying_thief(sample):
    """
    Test that the row after the figures is the thief's disc with the carry
    badge (the painting's blue), while the plain thief row has no blue. Holds
    whether or not the thief is carrying on the map.
    """
    first_figure = len(TILE_NAMES) + len(ZONE_NAMES)
    carry_row = first_figure + len(FIGURES)
    thief, painting = rgb(FIGURES["thief"][1]), rgb(GRID_COLOURS[Tile.PAINTING])

    for carrying in (False, True):
        image = frame_of(sample, carrying=carrying)

        symbol = legend_row(image, carry_row)
        assert (symbol == thief).all(axis=2).any()
        assert (symbol == painting).all(axis=2).any()
        plain = legend_row(image, first_figure)
        assert not (plain == painting).all(axis=2).any()


# HeistEnv.render


def test_render_without_a_render_mode_returns_none(make_env):
    """
    Test that with no render_mode (training without video) render returns
    None.
    """
    env = make_env().unwrapped
    env.reset(seed=0)

    assert env.render() is None


def test_render_returns_the_current_frame(make_env):
    """
    Test that in rgb_array mode render returns the frame for the episode's
    real state: the size from image_size, and both agents split on the
    entrance at the start.
    """
    env = make_env(render_mode="rgb_array").unwrapped
    env.reset(seed=0)

    image = env.render()

    assert image.shape == image_size(FRAME) + (3,)
    assert image.dtype == np.uint8
    offset = frame_offset(env.grid_map.grid.shape, FRAME)
    entrance = to_frame(env.grid_map.entrance, offset)
    assert (disc_pixel(image, entrance, 0.0, 0.5) == rgb(FIGURES["thief"][1])).all()


def test_render_follows_the_episode(make_env):
    """
    Test that render shows each new step: the frame after a step differs from
    the one before (at least the time step changes).
    """
    env = make_env(render_mode="rgb_array").unwrapped
    env.reset(seed=0)
    before = env.render()

    env.step([4, 4, 0])  # thief STAY, hacker STAY, communicator SILENT

    assert not np.array_equal(before, env.render())


def test_render_letters_comes_from_the_config(make_env):
    """
    Test that render_letters in the config turns the letters on and off.
    """
    images = []
    for letters in (True, False):
        env = make_env(render_mode="rgb_array", render_letters=letters).unwrapped
        env.reset(seed=0)
        images.append(env.render())

    assert not np.array_equal(*images)


def test_render_draws_each_agent_and_the_guard_where_they_are(make_env):
    """
    Test that render reads each figure's own position: with the thief moved
    to the painting, the thief, the hacker (still on the entrance) and the
    guard are each drawn on their own cells.
    """
    env = make_env(render_mode="rgb_array", render_letters=False).unwrapped
    env.reset(seed=0)
    env.thief_position = env.grid_map.painting

    image = env.render()

    offset = frame_offset(env.grid_map.grid.shape, FRAME)
    cells = {
        "thief": env.grid_map.painting,
        "hacker": env.grid_map.entrance,
        "guard": env.guard.position,
    }
    for name, position in cells.items():
        pixel = disc_pixel(image, to_frame(position, offset))
        assert (pixel == rgb(FIGURES[name][1])).all(), name


def test_render_skips_an_agent_that_has_exited(make_env):
    """
    Test that once the thief has exited, render no longer draws it: the
    entrance shows only the hacker, across the whole cell.
    """
    env = make_env(render_mode="rgb_array", render_letters=False).unwrapped
    env.reset(seed=0)
    env.thief_exited = True

    image = env.render()

    offset = frame_offset(env.grid_map.grid.shape, FRAME)
    row, col = to_frame(env.grid_map.entrance, offset)
    middle = image[row * CELL_PIXELS + 16, col * CELL_PIXELS + 16]
    assert (middle == rgb(FIGURES["hacker"][1])).all()


def test_render_shows_the_badge_after_a_steal(make_env):
    """
    Test that render reads the env's carrying flag: with the thief on the
    painting there is no badge, and after its STEAL the badge is drawn.
    """
    env = make_env(render_mode="rgb_array", render_letters=False).unwrapped
    env.reset(seed=0)
    env.thief_position = env.grid_map.painting
    offset = frame_offset(env.grid_map.grid.shape, FRAME)
    cell = to_frame(env.grid_map.painting, offset)

    assert (badge_pixel(env.render(), cell) == rgb(FIGURES["thief"][1])).all()

    env.alarms.hack(PAINTING_ALARM)  # STEAL needs the painting's alarm held
    env.step([5, 4, 0])  # thief STEAL, hacker STAY, communicator SILENT

    assert env.thief_carrying_painting
    assert env.guard.position != env.grid_map.painting
    painting = rgb(GRID_COLOURS[Tile.PAINTING])
    assert (badge_pixel(env.render(), cell) == painting).all()


# Videos through the codebase (change 10.7)


class NoMasks(gym.Wrapper):
    """
    Drop info["action_mask"] at reset. The codebase's record_episodes turns
    the masks into one tensor, which needs them all the same length; padding
    them is a separate change, and these tests only need the reset path.
    """

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        info.pop("action_mask")
        return obs, info


class NoModel:
    """
    Stands in for the trained network. With one timestep, record_episodes
    only resets and records the first frame, so it never asks for actions.
    """

    def init_actor_hiddens(self, batch_size):
        return None

    def init_hiddens(self, batch_size):
        return None


@pytest.mark.parametrize("algorithm", ["ac", "dqn"])
def test_codebase_videos_play_at_render_fps(make_env, monkeypatch, tmp_path, algorithm):
    """
    Test that the codebase's own record_episodes (A2C/PPO in ac, QMIX in dqn)
    saves the video at the environment's render_fps, 4, not the recorder's
    default of 30, and that the frames it saves are this renderer's images.
    """
    pytest.importorskip("torch")
    pytest.importorskip("hydra")
    train = pytest.importorskip(f"marlbase.{algorithm}.train")
    video = pytest.importorskip("marlbase.utils.video")

    # Catch what the recorder hands to imageio instead of writing a file.
    saved = {}

    def mimsave(path, frames, fps):
        saved.update(path=path, frames=frames, fps=fps)

    monkeypatch.setattr(video.imageio, "mimsave", mimsave)

    env = NoMasks(make_env(render_mode="rgb_array"))
    extra = {"epsilon": 0.0} if algorithm == "dqn" else {}
    path = tmp_path / "videos" / "step-0.mp4"
    train.record_episodes(env, NoModel(), 1, path, "cpu", **extra)

    assert saved["path"] == str(path)
    assert saved["fps"] == env.unwrapped.metadata["render_fps"] == 4
    assert len(saved["frames"]) == 1
    assert saved["frames"][0].shape == image_size(FRAME) + (3,)
