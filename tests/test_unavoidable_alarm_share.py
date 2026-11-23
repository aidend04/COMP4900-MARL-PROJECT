"""
Tests for the unavoidable-alarm share (unavoidable_alarm_share in
configs/env/heist.yaml) and for is_avoidable.

A hall alarm is unavoidable when every path from the entrance to the painting
enters its zone (CLAUDE.md's meaning of "avoidable", negated). Only about 16% of
random maps have one by chance, and only an unavoidable alarm teaches the
hacker to hold, so a curriculum stage can ask for a share of maps that must
have one. With the key at null, every seed gives exactly the map it gave
before the key existed.

Avoidability is worked out here with a separate BFS (avoidable_by_hand), so
the generator tests do not trust is_avoidable to check itself.
"""

import hashlib
from collections import deque
from importlib import resources

import numpy as np
import pytest
from limits import GEN_KWARGS, LIMITS

from heist_env import map_generator
from heist_env.alarms import alarm_radius, alarm_zone, is_avoidable
from heist_env.grid_map import CHAR_TO_TILE, load_map, map_to_text, parse_map
from heist_env.map_generator import generate_map
from heist_env.observations import true_state_size
from heist_env.tiles import Tile, is_walkable

# The done-when for the card: with share 1.0, 1,000 random maps all have an
# unavoidable hall alarm and all pass the map rules.
SEEDS = range(1000)

# The share tests use the attempts the key's comment asks for.
SHARE_KWARGS = dict(GEN_KWARGS, map_generation_attempts=1000)

# sha256 of the maps seeds 0 to 199 gave on main before this key existed
# (map_to_text of each grid, each followed by a blank line), with no cap and
# with cap 1. With the share at null, the generator must give the same maps.
MAIN_DIGESTS = {
    None: "b4ff5a9c6733181e82ca7ac69cfe09b4058587feea5bcf8f1e793183bad87ab2",
    1: "b5e8155258de621575ea1ceafbd5c946a01ee2c7f2a6747bce65fdd89e6c5759",
}

# What each evaluation map's name says about its hall alarms: True for an
# avoidable alarm, False for an unavoidable one.
EVAL_MAPS = {
    "eval_no_alarms": [],
    "eval_one_alarm_avoidable": [True],
    "eval_one_alarm_unavoidable": [False],
    "eval_one_alarm_unavoidable_large": [False],
    "eval_two_alarms_avoidable": [True, True],
    "eval_two_alarms_unavoidable": [False, False],
}


def grid_from_text(text):
    """
    Build a grid of any size from map characters, without the loader's map
    rules, for small hand-made cases.

    Parameters:
        text: One line per row, one character per cell (see CHAR_TO_TILE).

    Returns:
        2D array of Tile values.
    """
    rows = text.strip().splitlines()
    return np.array(
        [[CHAR_TO_TILE[char] for char in row] for row in rows], dtype=np.int8
    )


def find(grid, tile):
    """
    Return the (row, col) of the only cell holding a tile.

    Parameters:
        grid: 2D array of Tile values.
        tile: The Tile to find.
    """
    (cell,) = np.argwhere(grid == tile)
    return tuple(map(int, cell))


def avoidable_by_hand(grid, entrance, painting, zone):
    """
    Return whether the painting can be reached from the entrance without
    entering the zone, by a BFS written here, separate from is_avoidable.

    Parameters:
        grid: 2D array of Tile values.
        entrance: (row, col) of the entrance.
        painting: (row, col) of the painting.
        zone: The zone's cells.
    """
    seen = {entrance}
    queue = deque([entrance])
    height, width = grid.shape

    while queue:
        row, col = queue.popleft()
        if (row, col) == painting:
            return True

        for d_row, d_col in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            cell = (row + d_row, col + d_col)
            if not (0 <= cell[0] < height and 0 <= cell[1] < width):
                continue
            if cell in seen or cell in zone or not is_walkable(grid[cell]):
                continue
            seen.add(cell)
            queue.append(cell)

    return False


def zones_of_hall_alarms(grid_map):
    """
    Return the zone of each hall alarm on a map (the painting's left out).

    Parameters:
        grid_map: A loaded or generated map.
    """
    height, width = grid_map.grid.shape
    radius = alarm_radius(
        width,
        height,
        small=LIMITS["alarm_radius_small"],
        large=LIMITS["alarm_radius_large"],
        max_side=LIMITS["alarm_radius_max_side"],
    )
    return [alarm_zone(grid_map.grid, alarm, radius) for alarm in grid_map.alarms[1:]]


def has_unavoidable_hall_alarm(grid_map):
    """
    Return whether a map has a hall alarm every entrance-to-painting path
    enters, worked out with avoidable_by_hand.

    Parameters:
        grid_map: A loaded or generated map.
    """
    return any(
        not avoidable_by_hand(grid_map.grid, grid_map.entrance, grid_map.painting, z)
        for z in zones_of_hall_alarms(grid_map)
    )


def maps_digest(seeds, **overrides):
    """
    Return the sha256 of the maps the seeds generate, in MAIN_DIGESTS' format.

    Parameters:
        seeds: The seeds to generate.
        overrides: The generate_map arguments that differ from GEN_KWARGS.
    """
    kwargs = dict(GEN_KWARGS, **overrides)
    digest = hashlib.sha256()
    for seed in seeds:
        digest.update(map_to_text(generate_map(seed, **kwargs).grid).encode())
        digest.update(b"\n\n")
    return digest.hexdigest()


@pytest.fixture(scope="module")
def maps_at_share_one():
    """
    Fixture for the maps SEEDS generate with the share at 1.0, built once.
    """
    kwargs = dict(SHARE_KWARGS, unavoidable_alarm_share=1.0)
    return [generate_map(seed, **kwargs) for seed in SEEDS]


# is_avoidable on hand-made grids.

# A corridor alarm: the only way down is through the gap the alarm sits in.
CORRIDOR = """
#E#####
#.....#
###A###
#....P#
#######
"""

# An open-room alarm: the room is wide enough to walk around its 3x3 zone.
OPEN_ROOM = """
#E#####
#.....#
#.....#
#..A..#
#.....#
#.....#
#....P#
#######
"""

# The alarm guards a dead end the path never needs.
DEAD_END = """
#E######
#.....P#
####.###
#A.....#
########
"""


@pytest.mark.parametrize(
    "text, expected",
    [(CORRIDOR, False), (OPEN_ROOM, True), (DEAD_END, True)],
    ids=["corridor", "open_room", "dead_end"],
)
def test_is_avoidable_on_hand_made_grids(text, expected):
    """
    Test is_avoidable against small grids with a known answer: an alarm in a
    one-cell gap is unavoidable, one in an open room or a side passage is not.

    Parameters:
        text: The grid.
        expected: Whether its alarm is avoidable.
    """
    grid = grid_from_text(text)
    alarm = find(grid, Tile.ALARM)
    zone = alarm_zone(grid, alarm, 1)

    result = is_avoidable(
        grid, find(grid, Tile.ENTRANCE_EXIT), find(grid, Tile.PAINTING), zone
    )

    assert result is expected


def test_is_avoidable_with_an_empty_zone_is_true():
    """
    Test that with nothing blocked the answer is just reachability: a map
    that passes the BFS-path rule always has an avoidable empty zone.
    """
    grid = grid_from_text(CORRIDOR)

    assert is_avoidable(
        grid, find(grid, Tile.ENTRANCE_EXIT), find(grid, Tile.PAINTING), frozenset()
    )


def test_a_larger_zone_can_make_an_alarm_unavoidable():
    """
    Test that the zone passed in decides the answer, not a fixed radius: in a
    room 3 cells wide the r = 1 zone of a wall-side alarm leaves a way round,
    and the r = 2 zone does not.
    """
    grid = grid_from_text("""
#E###
#...#
#...#
#...#
#A..#
#...#
#...#
#..P#
#####
""")
    entrance, painting = find(grid, Tile.ENTRANCE_EXIT), find(grid, Tile.PAINTING)
    alarm = find(grid, Tile.ALARM)

    assert is_avoidable(grid, entrance, painting, alarm_zone(grid, alarm, 1))
    assert not is_avoidable(grid, entrance, painting, alarm_zone(grid, alarm, 2))


def test_is_avoidable_leaves_the_grid_unchanged():
    """
    Test that is_avoidable walls in the zone on a copy, not on the caller's
    grid, which the environment and the generator keep using.
    """
    grid = grid_from_text(CORRIDOR)
    before = grid.copy()
    zone = alarm_zone(grid, find(grid, Tile.ALARM), 1)

    is_avoidable(grid, find(grid, Tile.ENTRANCE_EXIT), find(grid, Tile.PAINTING), zone)

    np.testing.assert_array_equal(grid, before)


@pytest.mark.parametrize("name, expected", EVAL_MAPS.items())
def test_each_evaluation_map_matches_its_name(name, expected):
    """
    Test that each evaluation map's hall alarms are avoidable or unavoidable
    as its name says. Research question 1 is measured on the unavoidable
    ones, and nothing else checks the names.

    Parameters:
        name: The map file's name.
        expected: For each hall alarm, True if its name says avoidable.
    """
    map_file = resources.files("heist_env.maps").joinpath(f"{name}.txt")
    with resources.as_file(map_file) as path:
        grid_map = load_map(path, **LIMITS)

    result = [
        is_avoidable(grid_map.grid, grid_map.entrance, grid_map.painting, zone)
        for zone in zones_of_hall_alarms(grid_map)
    ]

    assert result == expected


# The generator with the share at null.


def test_the_default_is_null():
    """
    Test that the shared generator arguments, which mirror the config, leave
    the share at null, so every other test runs the generator as the final
    runs will.
    """
    assert GEN_KWARGS["unavoidable_alarm_share"] is None


@pytest.mark.parametrize("cap", MAIN_DIGESTS)
def test_null_gives_the_same_maps_as_main(cap):
    """
    Test that with the share at null, seeds 0 to 199 give exactly the maps
    they gave before the key existed, with no cap and with cap 1. A coin drawn
    with the key at null, or a changed hall-alarm draw, would shift every
    later draw and change the maps.

    Parameters:
        cap: The hall-alarm cap.
    """
    assert maps_digest(range(200), hall_alarm_cap=cap) == MAIN_DIGESTS[cap]


# The generator with a share set.


def test_share_one_gives_every_map_an_unavoidable_hall_alarm(maps_at_share_one):
    """
    Test the card's done-when: with the share at 1.0, all 1,000 maps have at
    least one unavoidable hall alarm.
    """
    missing = [
        seed
        for seed, grid_map in zip(SEEDS, maps_at_share_one)
        if not has_unavoidable_hall_alarm(grid_map)
    ]

    assert missing == []


def test_share_one_maps_pass_every_map_rule(maps_at_share_one):
    """
    Test the card's done-when: every map made with the share at 1.0 loads
    again through the loader, which checks every map rule, and gives the same
    map.
    """
    for grid_map in maps_at_share_one:
        reloaded = parse_map(map_to_text(grid_map.grid), **LIMITS)
        assert reloaded == grid_map


def test_share_one_respects_the_cap():
    """
    Test that asking for an unavoidable alarm never adds hall alarms above
    the cap: with cap 1 every map has exactly one hall alarm.
    """
    kwargs = dict(SHARE_KWARGS, unavoidable_alarm_share=1.0, hall_alarm_cap=1)

    for seed in range(200):
        assert len(generate_map(seed, **kwargs).alarms) == 2


@pytest.mark.parametrize("cap", [None, 1])
def test_share_half_gives_about_half_plus_the_chance_share(cap):
    """
    Test that with the share at 0.5 the share of maps with an unavoidable hall
    alarm is near 0.5 + 0.5 * p, where p is the share with the key at null:
    "no" maps can still have one by chance. With cap 1 most attempts on a
    "yes" map are rejected, so a coin per attempt instead of per map would
    pull this far below the target. Fixed seeds, so it cannot flake.

    Measured with a reference implementation: 0.54 against a target of 0.58
    (no cap) and 0.50 against 0.55 (cap 1); a coin per attempt gives 0.32 and
    0.21. The tolerance of 0.1 allows another way of drawing the coin.

    Parameters:
        cap: The hall-alarm cap.
    """
    seeds = range(500)
    null_kwargs = dict(SHARE_KWARGS, hall_alarm_cap=cap)
    half_kwargs = dict(null_kwargs, unavoidable_alarm_share=0.5)

    by_chance = np.mean(
        [has_unavoidable_hall_alarm(generate_map(s, **null_kwargs)) for s in seeds]
    )
    at_half = np.mean(
        [has_unavoidable_hall_alarm(generate_map(s, **half_kwargs)) for s in seeds]
    )

    target = 0.5 + 0.5 * by_chance
    assert abs(at_half - target) < 0.1


def test_share_zero_needs_nothing():
    """
    Test that a share of 0 is valid even with no hall alarms allowed, and
    gives such maps, since no map is required to have one.
    """
    kwargs = dict(GEN_KWARGS, unavoidable_alarm_share=0.0, hall_alarm_cap=0)

    for seed in range(20):
        assert len(generate_map(seed, **kwargs).alarms) == 1


def test_the_same_seed_gives_the_same_map_with_a_share():
    """
    Test that the generator stays deterministic with the share set, with
    numpy's global random state changed in between.
    """
    kwargs = dict(SHARE_KWARGS, unavoidable_alarm_share=0.5)

    for seed in range(30):
        first = generate_map(seed, **kwargs)
        np.random.seed(seed + 1)
        np.random.random(10)
        assert generate_map(seed, **kwargs) == first


def test_a_yes_map_never_draws_zero_hall_alarms(monkeypatch):
    """
    Test that a map that needs an unavoidable alarm asks _place_hall_alarms
    for at least one, so no attempt is spent on a map with none, while a map
    with the share at null still asks for 0.
    """
    minimums = []
    place = map_generator._place_hall_alarms

    def spy(*args, **kwargs):
        minimums.append(kwargs.get("min_hall_alarms", args[7] if len(args) > 7 else 0))
        return place(*args, **kwargs)

    monkeypatch.setattr(map_generator, "_place_hall_alarms", spy)

    generate_map(0, **dict(SHARE_KWARGS, unavoidable_alarm_share=1.0))
    assert minimums and set(minimums) == {1}

    minimums.clear()
    generate_map(0, **GEN_KWARGS)
    assert set(minimums) == {0}


def test_place_hall_alarms_with_a_minimum_of_one_places_one():
    """
    Test _place_hall_alarms on its own: on an open grid with room for every
    zone, a minimum of 1 always gives at least one hall alarm.
    """
    for seed in range(100):
        rng = np.random.default_rng(seed)
        grid = map_generator._walled_grid(16, 12)
        grid[0, 1] = Tile.ENTRANCE_EXIT
        painting = (10, 14)
        grid[painting] = Tile.PAINTING
        from_entrance = np.where(grid == Tile.WALL, -1, 1)

        map_generator._place_hall_alarms(
            rng, grid, from_entrance, painting, 2, 2, None, min_hall_alarms=1
        )

        assert np.count_nonzero(grid == Tile.ALARM) >= 1


@pytest.mark.parametrize("share", [-0.1, 1.1])
def test_a_share_outside_its_range_raises(share):
    """
    Test that a share below 0 or above 1 raises ValueError naming the key.

    Parameters:
        share: An invalid share.
    """
    kwargs = dict(GEN_KWARGS, unavoidable_alarm_share=share)

    with pytest.raises(ValueError, match="unavoidable_alarm_share"):
        generate_map(0, **kwargs)


@pytest.mark.parametrize(
    "overrides",
    [dict(hall_alarm_cap=0), dict(n_max_hall_alarms=0)],
    ids=["cap_0", "n_max_0"],
)
def test_a_share_with_no_hall_alarms_allowed_raises(overrides):
    """
    Test that a share above 0 raises when no hall alarm is allowed, since no
    map could have an unavoidable one and the generator would only run out of
    attempts.

    Parameters:
        overrides: Settings that allow no hall alarm.
    """
    kwargs = dict(GEN_KWARGS, unavoidable_alarm_share=0.5, **overrides)

    with pytest.raises(ValueError, match="unavoidable_alarm_share"):
        generate_map(0, **kwargs)


@pytest.mark.parametrize("share", [0.0, 1.0])
def test_the_ends_of_the_range_are_valid(share):
    """
    Test that 0 and 1 are both accepted.

    Parameters:
        share: An end of the range.
    """
    generate_map(0, **dict(SHARE_KWARGS, unavoidable_alarm_share=share))


# The environment.


def test_the_environment_passes_the_share_to_the_generator(make_env):
    """
    Test that the environment's random maps obey the share: at 1.0, every
    episode's map has an unavoidable hall alarm.
    """
    env = make_env(map=None, unavoidable_alarm_share=1.0, map_generation_attempts=1000)

    for seed in range(30):
        env.reset(seed=seed)
        assert has_unavoidable_hall_alarm(env.unwrapped.grid_map)


def test_a_map_file_ignores_the_share(make_env):
    """
    Test that the share applies to random maps only: a map file with no hall
    alarms still loads with the share at 1.0.
    """
    env = make_env(map="eval_no_alarms", unavoidable_alarm_share=1.0)
    env.reset(seed=0)

    assert len(env.unwrapped.grid_map.alarms) == 1


@pytest.mark.parametrize("share", [None, 0.5, 1.0])
def test_the_true_state_keeps_its_length(make_env, env_kwargs, share):
    """
    Test that the true state is as long with any share as with none (2,370
    with the default config), so a checkpoint from a stage that sets it loads
    in the next stage.

    Parameters:
        share: The unavoidable-alarm share, or None.
    """
    expected = true_state_size(
        env_kwargs["max_map_size"], env_kwargs["n_max_hall_alarms"]
    )
    env = make_env(
        map=None, unavoidable_alarm_share=share, map_generation_attempts=1000
    )

    _, info = env.reset(seed=0)
    assert info["state"].shape == (expected,) == (2370,)

    _, _, _, _, info = env.step([4, 4, 0])
    assert info["state"].shape == (expected,)


def test_a_bad_share_fails_on_the_first_random_map(make_env):
    """
    Test that the environment does not hide a share outside its range: the
    first reset on random maps raises ValueError.
    """
    env = make_env(map=None, unavoidable_alarm_share=1.5)

    with pytest.raises(ValueError, match="unavoidable_alarm_share"):
        env.reset(seed=0)
