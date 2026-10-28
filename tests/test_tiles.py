import numpy as np

import pytest

from heist_env.tiles import GRID_COLOURS, TILE_NAMES, Tile, is_walkable


def rgb(hex_colour):
    """Split a #RRGGBB string into (red, green, blue) integers."""
    return tuple(int(hex_colour[i : i + 2], 16) for i in (1, 3, 5))


def test_there_are_exactly_six_tile_types_with_fixed_values():
    assert {t.name: t.value for t in Tile} == {
        "FLOOR": 0,
        "WALL": 1,
        "ENTRANCE_EXIT": 2,
        "PAINTING": 3,
        "ALARM": 4,
        "PADDING": 5,
    }


def test_tiles_work_in_an_integer_grid():
    grid = np.full((12, 16), Tile.PADDING, dtype=np.int8)
    grid[0, 0] = Tile.ENTRANCE_EXIT
    assert grid[0, 0] == Tile.ENTRANCE_EXIT
    assert Tile(grid[1, 1]) is Tile.PADDING


def test_every_tile_has_a_colour_and_a_legend_name():
    assert set(GRID_COLOURS) == set(Tile)
    assert set(TILE_NAMES) == set(Tile)


def test_legend_names():
    assert TILE_NAMES == {
        Tile.FLOOR: "Floor",
        Tile.WALL: "Wall",
        Tile.ENTRANCE_EXIT: "Entrance/Exit",
        Tile.PAINTING: "Painting",
        Tile.ALARM: "Alarm",
        Tile.PADDING: "Padding",
    }


def test_floor_is_white_and_wall_is_black():
    assert rgb(GRID_COLOURS[Tile.FLOOR]) == (255, 255, 255)
    assert rgb(GRID_COLOURS[Tile.WALL]) == (0, 0, 0)


# The spec names a colour, not a shade, so each test checks that the named
# channel is the strongest one.
@pytest.mark.parametrize(
    "tile, channel",
    [(Tile.ALARM, 0), (Tile.ENTRANCE_EXIT, 1), (Tile.PAINTING, 2)],
    ids=["alarm-red", "entrance-green", "painting-blue"],
)
def test_coloured_tiles_match_the_spec(tile, channel):
    colour = rgb(GRID_COLOURS[tile])
    others = [c for i, c in enumerate(colour) if i != channel]
    assert colour[channel] > max(others)


def test_padding_colour_differs_from_wall():
    assert GRID_COLOURS[Tile.PADDING].upper() != GRID_COLOURS[Tile.WALL].upper()


def test_only_wall_and_padding_are_not_walkable():
    not_walkable = {t for t in Tile if not is_walkable(t)}
    assert not_walkable == {Tile.WALL, Tile.PADDING}


def test_is_walkable_accepts_grid_values():
    grid = np.array([[Tile.FLOOR, Tile.WALL]], dtype=np.int8)
    assert is_walkable(grid[0, 0])
    assert not is_walkable(grid[0, 1])


@pytest.mark.parametrize(
    "mapping", [GRID_COLOURS, TILE_NAMES], ids=["colours", "names"]
)
def test_colour_and_name_maps_are_read_only(mapping):
    with pytest.raises(TypeError):
        mapping[Tile.FLOOR] = "changed"
