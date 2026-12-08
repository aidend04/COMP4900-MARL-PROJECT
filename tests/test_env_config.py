import math
from pathlib import Path

import pytest
import yaml
from limits import GEN_KWARGS, PATROL_MOVE_PROBABILITY, SEARCH_PACE, SIGHT_RADIUS

from heist_env.grid_map import load_baseline_map
from heist_env.map_generator import generate_map

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "env" / "heist.yaml"

# The config keys the map loaders take, by the same names.
MAP_KEYS = (
    "painting_min_distance",
    "min_map_size",
    "max_map_size",
    "n_max_hall_alarms",
    "alarm_radius_small",
    "alarm_radius_large",
    "alarm_radius_max_side",
    "guard_spawn_min_distance",
)

# The config keys generate_map takes, by the same names.
GENERATOR_KEYS = MAP_KEYS + (
    "hall_alarm_cap",
    "unavoidable_alarm_share",
    "unavoidable_alarm_min_entrance_distance",
    "max_wall_density",
    "map_generation_attempts",
)


@pytest.fixture
def config():
    """
    Fixture to load configs/env/heist.yaml.
    """
    return yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))


def test_config_has_every_environment_key(config):
    """
    Test that the config holds every environment value from the spec's
    configuration table, plus the codebase's name, time_limit,
    time_limit_wrapper, pass_gamma and wrappers keys. There is no shaping
    discount key: the environment gets the algorithm's gamma (change 10.10).

    Parameters:
        config: The loaded config.
    """
    expected = {
        "name",
        "time_limit",
        "time_limit_wrapper",
        "pass_gamma",
        "wrappers",
        "map",
        "min_map_size",
        "max_map_size",
        "painting_min_distance",
        "n_max_hall_alarms",
        "hall_alarm_cap",
        "unavoidable_alarm_share",
        "unavoidable_alarm_min_entrance_distance",
        "max_wall_density",
        "map_generation_attempts",
        "alarm_radius_small",
        "alarm_radius_large",
        "alarm_radius_max_side",
        "guard_spawn_min_distance",
        "guard_sight_radius",
        "guard_search_pace",
        "guard_patrol_move_probability",
        "ground_observation_window",
        "t_max_cells_multiplier",
        "t_max_leeway_divisor",
        "step_cost",
        "rewards",
        "shaping_scale",
        "no_communication",
        "full_duplex",
        "guard",
    }
    rewards = {
        "win",
        "caught",
        "timeout",
        "early_exit",
        "safe_exit",
        "alarm_triggered",
        "steal",
    }

    assert expected <= config.keys()
    assert rewards <= config["rewards"].keys()


def test_training_uses_random_maps_by_default(config):
    """
    Test that map is null by default, so training gets a new random map every
    episode.

    Parameters:
        config: The loaded config.
    """
    assert config["map"] is None


def test_time_limit_is_the_largest_t_max(config):
    """
    Test that time_limit equals T_max on the largest map with no walls, so the
    environment always ends an episode before the codebase's time limit.

    T_max = t_max_cells_multiplier * N + ceil(N / t_max_leeway_divisor), where N
    is the number of non-wall cells. The largest map is max_map_size with no
    walls, so N = width * height. With the current config: N = 16 * 12 = 192
    and T_max = 2 * 192 + ceil(192 / 4) = 432.

    Parameters:
        config: The loaded config.
    """
    width, height = config["max_map_size"]
    cells = width * height
    t_max = config["t_max_cells_multiplier"] * cells + math.ceil(
        cells / config["t_max_leeway_divisor"]
    )

    assert config["time_limit"] == t_max


def test_the_time_limit_wrapper_is_off(config):
    """
    Test that time_limit_wrapper is false, so the codebase does not wrap the
    environment in TimeLimit and the environment ends each episode at its own
    T_max (change 10.3).

    Parameters:
        config: The loaded config.
    """
    assert config["time_limit_wrapper"] is False


def test_step_cost_of_a_full_timeout_is_at_most_half(config):
    """
    Test that step_cost * T_max stays at or below 0.5 on the largest map, so the
    step cost never outweighs winning.

    Parameters:
        config: The loaded config.
    """
    assert config["step_cost"] * config["time_limit"] <= 0.5


def test_step_cost_of_a_full_timeout_is_at_most_half_on_every_map_size(config):
    """
    Test that step_cost * T_max stays at or below 0.5 on every map size from
    min_map_size to max_map_size, each with no walls (the most cells, so the
    largest T_max for that size).

    Parameters:
        config: The loaded config.
    """
    min_width, min_height = config["min_map_size"]
    max_width, max_height = config["max_map_size"]

    for width in range(min_width, max_width + 1):
        for height in range(min_height, max_height + 1):
            cells = width * height
            t_max = config["t_max_cells_multiplier"] * cells + math.ceil(
                cells / config["t_max_leeway_divisor"]
            )
            assert config["step_cost"] * t_max <= 0.5, (width, height)


def test_baseline_loads_with_the_config_values(config):
    """
    Test that the baseline map passes every map check with the config's values,
    passed by key name as Hydra would pass them.

    Parameters:
        config: The loaded config.
    """
    baseline = load_baseline_map(**{key: config[key] for key in MAP_KEYS})

    assert baseline.grid.shape == (10, 10)


def test_shared_test_values_match_the_config(config):
    """
    Test that GEN_KWARGS in tests/limits.py (which includes LIMITS) holds the
    same values as the config, so the tests check what training uses.

    Parameters:
        config: The loaded config.
    """
    for key, value in GEN_KWARGS.items():
        expected = config[key]

        # YAML lists come back as lists; the tests use tuples
        if isinstance(expected, list):
            expected = tuple(expected)

        assert value == expected, key


def test_search_pace_matches_the_config(config):
    """
    Test that SEARCH_PACE in tests/limits.py matches the config's
    guard_search_pace, so the search tests check the pace training uses.

    Parameters:
        config: The loaded config.
    """
    assert SEARCH_PACE == tuple(config["guard_search_pace"])


def test_sight_radius_matches_the_config(config):
    """
    Test that SIGHT_RADIUS in tests/limits.py matches the config's
    guard_sight_radius, so the sight tests check the radius training uses.

    Parameters:
        config: The loaded config.
    """
    assert SIGHT_RADIUS == config["guard_sight_radius"]


def test_patrol_move_probability_matches_the_config(config):
    """
    Test that PATROL_MOVE_PROBABILITY in tests/limits.py matches the config's
    guard_patrol_move_probability, and that the value is a number from 0 to 1.

    Parameters:
        config: The loaded config.
    """
    value = config["guard_patrol_move_probability"]

    assert PATROL_MOVE_PROBABILITY == value
    assert isinstance(value, (int, float)) and not isinstance(value, bool)
    assert 0 <= value <= 1


def test_being_caught_costs_1_5(config):
    """
    Test that rewards.caught is -1.5, the loss a catch ends the episode with
    (the final runs' value; the proposal had -1).

    Parameters:
        config: The loaded config.
    """
    assert config["rewards"]["caught"] == -1.5


def test_generator_runs_with_the_config_values(config):
    """
    Test that generate_map makes a map with the config's values, passed by key
    name as the environment will pass them.

    Parameters:
        config: The loaded config.
    """
    grid_map = generate_map(0, **{key: config[key] for key in GENERATOR_KEYS})

    assert grid_map.alarms[0] == grid_map.painting
