"""
Tests for placing the unavoidable hall alarm away from the entrance
(unavoidable_alarm_min_entrance_distance in configs/env/heist.yaml).

With only unavoidable_alarm_share, 87% of the unavoidable alarms on random maps
cover the cell next to the entrance, while the evaluation maps put theirs at
chokepoints 3 to 8 steps in. With this key set, a map that needs an unavoidable
alarm gets one on purpose: on a random cell whose zone every entrance-to-
painting path enters and whose nearest zone cell is at least that many BFS
steps from the entrance. With the key at null, every seed gives exactly the map
it gave before the key existed.

Avoidability and distances are worked out here with separate BFS searches
(avoidable_by_hand and distances_by_hand), so the generator tests do not trust
is_avoidable or bfs_distances to check themselves.
"""

import hashlib
from collections import deque

import numpy as np
import pytest
from limits import GEN_KWARGS, LIMITS
from test_unavoidable_alarm_share import avoidable_by_hand, zones_of_hall_alarms

from heist_env import map_generator
from heist_env.alarms import alarm_radius, alarm_zone
from heist_env.grid_map import bfs_distances, map_to_text, parse_map
from heist_env.map_generator import generate_map
from heist_env.observations import true_state_size
from heist_env.tiles import Tile, is_walkable

KEY = "unavoidable_alarm_min_entrance_distance"

# The distance the task asks to check, and the attempts the share's key
# comment asks for.
DISTANCE = 3
SHARE_KWARGS = dict(GEN_KWARGS, map_generation_attempts=1000)
PLACED_KWARGS = dict(SHARE_KWARGS, unavoidable_alarm_share=1.0, **{KEY: DISTANCE})

# The done-when: with share 1.0 and distance 3, every map's unavoidable alarm
# zone is at least 3 steps from the entrance.
SEEDS = range(300)

# sha256 of the maps seeds 0 to 199 gave on PR #104's branch with the share at
# 0.5 and no distance key (map_to_text of each grid, each followed by a blank
# line), with no cap and with cap 1. With the key at null, the generator must
# give the same maps. The share's own tests check the share at null.
SHARE_HALF_DIGESTS = {
    None: "b3aaba540522b5e772a5d6fd767804db836af2c18b7cfa8031ad726e2c3268ca",
    1: "62bd4f70fe41fe46a6655abe472c46bd4ff1ca43326fab110b9f7eee50ec69b8",
}


def distances_by_hand(grid, start):
    """
    Return the BFS steps from start to every walkable cell, by a BFS written
    here, separate from bfs_distances.

    Parameters:
        grid: 2D array of Tile values.
        start: (row, col) to measure from.

    Returns:
        A dict from (row, col) to steps, for the reachable cells only.
    """
    steps = {start: 0}
    queue = deque([start])
    height, width = grid.shape

    while queue:
        row, col = queue.popleft()
        for d_row, d_col in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            cell = (row + d_row, col + d_col)
            if not (0 <= cell[0] < height and 0 <= cell[1] < width):
                continue
            if cell in steps or not is_walkable(grid[cell]):
                continue
            steps[cell] = steps[(row, col)] + 1
            queue.append(cell)

    return steps


def radius_of(grid):
    """
    Return the zone radius r for a grid, from the config's radius keys.

    Parameters:
        grid: 2D array of Tile values.
    """
    height, width = grid.shape
    return alarm_radius(
        width,
        height,
        small=LIMITS["alarm_radius_small"],
        large=LIMITS["alarm_radius_large"],
        max_side=LIMITS["alarm_radius_max_side"],
    )


def far_unavoidable_zones(grid_map, min_distance):
    """
    Return the zones of the hall alarms on a map that are unavoidable and whose
    nearest cell is at least min_distance steps from the entrance, worked out
    by hand.

    Parameters:
        grid_map: A loaded or generated map.
        min_distance: The fewest steps from the entrance to any zone cell.
    """
    steps = distances_by_hand(grid_map.grid, grid_map.entrance)
    return [
        zone
        for zone in zones_of_hall_alarms(grid_map)
        if min(steps[cell] for cell in zone) >= min_distance
        and not avoidable_by_hand(
            grid_map.grid, grid_map.entrance, grid_map.painting, zone
        )
    ]


def cells_by_hand(grid, entrance, painting, min_distance):
    """
    Return, in row-major order, every reachable floor cell where a hall alarm
    would be unavoidable, disjoint from the painting's zone and at least
    min_distance steps from the entrance: the answer _unavoidable_alarm_cells
    must give, worked out here.

    Parameters:
        grid: 2D array of Tile values with no hall alarms.
        entrance: (row, col) of the entrance.
        painting: (row, col) of the painting.
        min_distance: The fewest steps from the entrance to any zone cell.
    """
    radius = radius_of(grid)
    steps = distances_by_hand(grid, entrance)
    painting_zone = alarm_zone(grid, painting, radius)
    cells = []

    for row, col in np.ndindex(grid.shape):
        if grid[row, col] != Tile.FLOOR or (row, col) not in steps:
            continue
        zone = alarm_zone(grid, (row, col), radius)
        if zone & painting_zone:
            continue
        if min(steps[cell] for cell in zone) < min_distance:
            continue
        if avoidable_by_hand(grid, entrance, painting, zone):
            continue
        cells.append((row, col))

    return cells


def maps_digest(seeds, **overrides):
    """
    Return the sha256 of the maps the seeds generate, in SHARE_HALF_DIGESTS'
    format.

    Parameters:
        seeds: The seeds to generate.
        overrides: The generate_map arguments that differ from SHARE_KWARGS.
    """
    kwargs = dict(SHARE_KWARGS, **overrides)
    digest = hashlib.sha256()
    for seed in seeds:
        digest.update(map_to_text(generate_map(seed, **kwargs).grid).encode())
        digest.update(b"\n\n")
    return digest.hexdigest()


def coin_says_yes(seed, share):
    """
    Return whether a seed's map must have an unavoidable hall alarm: the
    generator's first draw is the share's coin.

    Parameters:
        seed: The map's seed.
        share: The unavoidable-alarm share.
    """
    return bool(np.random.default_rng(seed).random() < share)


@pytest.fixture(scope="module")
def placed_maps():
    """
    Fixture for the maps SEEDS generate with the share at 1.0 and distance 3,
    built once.
    """
    return [generate_map(seed, **PLACED_KWARGS) for seed in SEEDS]


@pytest.fixture(scope="module")
def layouts():
    """
    Fixture for 40 random layouts with an entrance and a painting and no hall
    alarms (cap 0), for the helper tests.
    """
    kwargs = dict(GEN_KWARGS, hall_alarm_cap=0)
    return [generate_map(seed, **kwargs) for seed in range(40)]


# The key at null.


def test_the_default_is_null():
    """
    Test that the shared generator arguments, which mirror the config, leave
    the key at null.
    """
    assert GEN_KWARGS[KEY] is None


@pytest.mark.parametrize("cap", SHARE_HALF_DIGESTS)
def test_null_gives_the_same_maps_as_the_share_alone(cap):
    """
    Test that with the key at null and the share at 0.5, seeds 0 to 199 give
    exactly the maps they gave before the key existed, with no cap and with
    cap 1. An extra draw, or a changed hall-alarm placement with nothing
    placed, would shift every later draw and change the maps.

    Parameters:
        cap: The hall-alarm cap.
    """
    digest = maps_digest(range(200), hall_alarm_cap=cap, unavoidable_alarm_share=0.5)

    assert digest == SHARE_HALF_DIGESTS[cap]


def test_a_map_that_needs_no_alarm_is_unchanged():
    """
    Test that the key only changes maps that need an unavoidable alarm: at
    share 0.5, every seed whose coin says no gives the same map with distance
    3 as with null.
    """
    share = 0.5
    null_kwargs = dict(SHARE_KWARGS, unavoidable_alarm_share=share)
    set_kwargs = dict(null_kwargs, **{KEY: DISTANCE})
    no_seeds = [seed for seed in range(100) if not coin_says_yes(seed, share)]

    assert len(no_seeds) > 30
    for seed in no_seeds:
        assert generate_map(seed, **set_kwargs) == generate_map(seed, **null_kwargs)


# The generator with the key set.


def test_every_map_has_a_far_unavoidable_alarm(placed_maps):
    """
    Test the done-when: with the share at 1.0 and distance 3, every map has a
    hall alarm whose zone every entrance-to-painting path enters and whose
    nearest cell is at least 3 steps from the entrance.
    """
    missing = [
        seed
        for seed, grid_map in zip(SEEDS, placed_maps)
        if not far_unavoidable_zones(grid_map, DISTANCE)
    ]

    assert missing == []


def test_placed_maps_pass_every_map_rule(placed_maps):
    """
    Test that every map made with the key set loads again through the loader,
    which checks every map rule (zones disjoint included), and gives the same
    map.
    """
    for grid_map in placed_maps:
        assert parse_map(map_to_text(grid_map.grid), **LIMITS) == grid_map


def test_placed_maps_keep_the_hall_alarm_limit(placed_maps):
    """
    Test that the placed alarm counts toward the limit: every map has 1 to
    n_max_hall_alarms hall alarms, and some have more than one, so the other
    hall alarms are still placed.
    """
    counts = [len(grid_map.alarms) - 1 for grid_map in placed_maps]

    assert set(counts) <= set(range(1, LIMITS["n_max_hall_alarms"] + 1))
    assert max(counts) > 1


def test_placed_alarms_are_spread_out(placed_maps):
    """
    Test that the alarm is picked among the qualifying cells, not always the
    nearest one: the nearest zone cell's distance takes several values. A
    fixed pick (the first cell in row order, say) would cluster them.
    """
    nearest = []
    for grid_map in placed_maps:
        steps = distances_by_hand(grid_map.grid, grid_map.entrance)
        zone = far_unavoidable_zones(grid_map, DISTANCE)[0]
        nearest.append(min(steps[cell] for cell in zone))

    assert len(set(nearest)) >= 4
    assert np.median(nearest) > DISTANCE


@pytest.mark.parametrize("distance", [1, 5])
def test_other_distances_hold(distance):
    """
    Test the rule at another distance: 1, the smallest allowed, and 5.

    Parameters:
        distance: The key's value.
    """
    kwargs = dict(PLACED_KWARGS, **{KEY: distance})

    for seed in range(50):
        assert far_unavoidable_zones(generate_map(seed, **kwargs), distance)


def test_cap_one_gives_just_the_placed_alarm():
    """
    Test that with cap 1 every map has exactly one hall alarm, and it is the
    far unavoidable one.
    """
    kwargs = dict(PLACED_KWARGS, hall_alarm_cap=1)

    for seed in range(100):
        grid_map = generate_map(seed, **kwargs)
        assert len(grid_map.alarms) == 2
        assert len(far_unavoidable_zones(grid_map, DISTANCE)) == 1


def test_the_final_check_never_rejects_a_placed_map(monkeypatch):
    """
    Test that a placed alarm is always unavoidable: the generator's last
    check, _has_unavoidable_hall_alarm, never returns False, so maps are only
    redrawn for a layout with no qualifying cell or a broken map rule, not
    because the placement got the rule wrong.
    """
    results = []
    check = map_generator._has_unavoidable_hall_alarm

    def spy(*args, **kwargs):
        result = check(*args, **kwargs)
        results.append(result)
        return result

    monkeypatch.setattr(map_generator, "_has_unavoidable_hall_alarm", spy)

    for seed in range(50):
        generate_map(seed, **PLACED_KWARGS)

    assert results and all(results)


def test_the_same_seed_gives_the_same_map():
    """
    Test that the generator stays deterministic with the key set, with numpy's
    global random state changed in between.
    """
    kwargs = dict(PLACED_KWARGS, unavoidable_alarm_share=0.5)

    for seed in range(30):
        first = generate_map(seed, **kwargs)
        np.random.seed(seed + 1)
        np.random.random(10)
        assert generate_map(seed, **kwargs) == first


def test_an_unreachable_distance_runs_out_of_attempts():
    """
    Test that a distance no zone can reach fails with the generator's
    RuntimeError instead of hanging: no map is 100 steps deep.
    """
    kwargs = dict(PLACED_KWARGS, map_generation_attempts=5, **{KEY: 100})

    with pytest.raises(RuntimeError):
        generate_map(0, **kwargs)


# The helpers on their own.


def test_unavoidable_alarm_cells_match_a_hand_search(layouts):
    """
    Test _unavoidable_alarm_cells against a search written here, on 40 random
    layouts at distances 1 and 3: the same cells, in row-major order.
    """
    for grid_map in layouts:
        grid = grid_map.grid
        from_entrance = bfs_distances(grid, grid_map.entrance)
        for distance in (1, DISTANCE):
            result = map_generator._unavoidable_alarm_cells(
                grid,
                grid_map.entrance,
                grid_map.painting,
                from_entrance,
                radius_of(grid),
                distance,
            )
            expected = cells_by_hand(
                grid, grid_map.entrance, grid_map.painting, distance
            )
            assert result == expected


def test_unavoidable_alarm_cells_leave_the_grid_unchanged(layouts):
    """
    Test that the scan reads the grid without changing it.
    """
    grid_map = layouts[0]
    grid = grid_map.grid.copy()

    map_generator._unavoidable_alarm_cells(
        grid,
        grid_map.entrance,
        grid_map.painting,
        bfs_distances(grid, grid_map.entrance),
        radius_of(grid),
        DISTANCE,
    )

    np.testing.assert_array_equal(grid, grid_map.grid)


def test_place_unavoidable_alarm_places_a_listed_cell(layouts):
    """
    Test that _place_unavoidable_alarm sets exactly one cell to ALARM, a cell
    _unavoidable_alarm_cells lists, and returns it.
    """
    placed_any = False
    for seed, grid_map in enumerate(layouts):
        grid = grid_map.grid.copy()
        args = (
            grid_map.entrance,
            grid_map.painting,
            bfs_distances(grid, grid_map.entrance),
            radius_of(grid),
            DISTANCE,
        )
        cells = map_generator._unavoidable_alarm_cells(grid, *args)

        alarm = map_generator._place_unavoidable_alarm(
            np.random.default_rng(seed), grid, *args
        )

        if not cells:
            assert alarm is None
            continue
        placed_any = True
        assert alarm in cells
        assert grid[alarm] == Tile.ALARM
        assert np.count_nonzero(grid != grid_map.grid) == 1

    assert placed_any


def test_place_unavoidable_alarm_draws_nothing_when_no_cell_qualifies(layouts):
    """
    Test that a layout with no qualifying cell returns None, leaves the grid
    as it was, and draws nothing from the rng.
    """
    grid_map = layouts[0]
    grid = grid_map.grid.copy()
    rng = np.random.default_rng(0)
    state = rng.bit_generator.state

    alarm = map_generator._place_unavoidable_alarm(
        rng,
        grid,
        grid_map.entrance,
        grid_map.painting,
        bfs_distances(grid, grid_map.entrance),
        radius_of(grid),
        100,
    )

    assert alarm is None
    np.testing.assert_array_equal(grid, grid_map.grid)
    assert rng.bit_generator.state == state


def test_place_hall_alarms_counts_and_avoids_a_placed_alarm():
    """
    Test _place_hall_alarms with an alarm already placed: with cap 1 it adds
    none, and with no cap every alarm it adds has a zone disjoint from the
    placed one's.
    """
    for seed in range(50):
        for cap in (1, None):
            rng = np.random.default_rng(seed)
            grid = map_generator._walled_grid(16, 12)
            grid[0, 1] = Tile.ENTRANCE_EXIT
            painting = (10, 14)
            grid[painting] = Tile.PAINTING
            placed = (5, 7)
            grid[placed] = Tile.ALARM
            from_entrance = np.where(grid == Tile.WALL, -1, 1)

            map_generator._place_hall_alarms(
                rng,
                grid,
                from_entrance,
                painting,
                2,
                2,
                cap,
                min_hall_alarms=1,
                placed_alarms=[placed],
            )

            alarms = [tuple(map(int, cell)) for cell in np.argwhere(grid == Tile.ALARM)]
            assert placed in alarms
            if cap == 1:
                assert alarms == [placed]
            placed_zone = alarm_zone(grid, placed, 2)
            for alarm in alarms:
                if alarm != placed:
                    assert not alarm_zone(grid, alarm, 2) & placed_zone


# Range errors.


@pytest.mark.parametrize("value", [0, -1, 2.5, "3", True])
def test_a_bad_distance_raises(value):
    """
    Test that a distance that is not an int of 1 or more raises ValueError
    naming the key. True is refused although bool is an int in Python.

    Parameters:
        value: An invalid distance.
    """
    kwargs = dict(PLACED_KWARGS, **{KEY: value})

    with pytest.raises(ValueError, match=KEY):
        generate_map(0, **kwargs)


@pytest.mark.parametrize("share", [None, 0.0])
def test_a_distance_without_a_share_raises(share):
    """
    Test that setting the distance with the share at null or 0 raises
    ValueError naming the key: no map would need an unavoidable alarm, so the
    key would do nothing, and a stage that sets it has forgotten the share.

    Parameters:
        share: A share that asks for nothing.
    """
    kwargs = dict(PLACED_KWARGS, unavoidable_alarm_share=share)

    with pytest.raises(ValueError, match=KEY):
        generate_map(0, **kwargs)


def test_the_smallest_distance_is_valid():
    """
    Test that 1 is accepted.
    """
    generate_map(0, **dict(PLACED_KWARGS, **{KEY: 1}))


# The environment.


def test_the_environment_passes_the_key_to_the_generator(make_env):
    """
    Test that the environment's random maps obey the key: at share 1.0 and
    distance 3, every episode's map has a far unavoidable hall alarm.
    """
    env = make_env(
        map=None,
        unavoidable_alarm_share=1.0,
        map_generation_attempts=1000,
        **{KEY: DISTANCE},
    )

    for seed in range(20):
        env.reset(seed=seed)
        assert far_unavoidable_zones(env.unwrapped.grid_map, DISTANCE)


def test_a_map_file_ignores_the_key(make_env):
    """
    Test that the key applies to random maps only: a map file with no hall
    alarms still loads with it set.
    """
    env = make_env(map="eval_no_alarms", unavoidable_alarm_share=1.0, **{KEY: 3})
    env.reset(seed=0)

    assert len(env.unwrapped.grid_map.alarms) == 1


@pytest.mark.parametrize("distance", [None, DISTANCE])
def test_the_true_state_keeps_its_length(make_env, env_kwargs, distance):
    """
    Test that the true state is as long with the key set as with null (2,370
    with the default config), so a checkpoint from a stage that sets it loads
    in the next stage.

    Parameters:
        distance: The key's value, or None.
    """
    expected = true_state_size(
        env_kwargs["max_map_size"], env_kwargs["n_max_hall_alarms"]
    )
    env = make_env(
        map=None,
        unavoidable_alarm_share=1.0,
        map_generation_attempts=1000,
        **{KEY: distance},
    )

    _, info = env.reset(seed=0)
    assert info["state"].shape == (expected,) == (2370,)

    _, _, _, _, info = env.step([4, 4, 0])
    assert info["state"].shape == (expected,)


def test_a_bad_distance_fails_on_the_first_random_map(make_env):
    """
    Test that the environment does not hide a bad value: the first reset on
    random maps raises ValueError.
    """
    env = make_env(map=None, unavoidable_alarm_share=1.0, **{KEY: 0})

    with pytest.raises(ValueError, match=KEY):
        env.reset(seed=0)
