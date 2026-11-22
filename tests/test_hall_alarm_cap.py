"""
Tests for the hall-alarm cap (hall_alarm_cap in configs/env/heist.yaml): a
lower limit on hall alarms for random training maps.

A curriculum stage sets the cap to train with fewer hall alarms while
n_max_hall_alarms stays the same. n_max_hall_alarms sets the length of the
critics' true state (one alert-queue slot per alarm), so lowering it would
stop a checkpoint from one stage loading in the next. The cap changes only how
many hall alarms the generator draws.
"""

import pytest
from limits import GEN_KWARGS

from heist_env.map_generator import generate_map
from heist_env.observations import true_state_size

SEEDS = range(200)
N_MAX = GEN_KWARGS["n_max_hall_alarms"]

# A map file with 2 hall alarms.
TWO_ALARM_MAP = "eval_two_alarms_avoidable"


def hall_alarm_counts(**overrides):
    """
    Return the number of hall alarms on the map each seed generates.

    Parameters:
        overrides: The generate_map arguments that differ from GEN_KWARGS.
    """
    kwargs = dict(GEN_KWARGS, **overrides)
    return [len(generate_map(seed, **kwargs).alarms) - 1 for seed in SEEDS]


# The generator.


def test_the_default_is_no_cap():
    """
    Test that the shared generator arguments, which mirror the config, set no
    cap, so every other test runs the generator as the final runs will.
    """
    assert GEN_KWARGS["hall_alarm_cap"] is None


def test_cap_zero_gives_no_hall_alarms():
    """
    Test that with the cap at 0 no map has a hall alarm: every map has only
    the painting's alarm.
    """
    assert set(hall_alarm_counts(hall_alarm_cap=0)) == {0}


@pytest.mark.parametrize("cap", range(1, N_MAX + 1))
def test_the_cap_limits_the_count(cap):
    """
    Test that with a cap every count from 0 to the cap shows up across the
    seeds, and none above it.

    Parameters:
        cap: The hall-alarm cap.
    """
    assert set(hall_alarm_counts(hall_alarm_cap=cap)) == set(range(cap + 1))


def test_no_cap_draws_up_to_n_max():
    """
    Test that with no cap every count from 0 to N_max shows up.
    """
    assert set(hall_alarm_counts()) == set(range(N_MAX + 1))


def test_a_cap_of_n_max_gives_the_same_maps_as_no_cap():
    """
    Test that a cap equal to N_max changes nothing: each seed gives the same
    map as with no cap. Both make the same single draw for the count, so the
    cap adds no draw that would shift every later one.
    """
    for seed in range(50):
        capped = generate_map(seed, **dict(GEN_KWARGS, hall_alarm_cap=N_MAX))
        uncapped = generate_map(seed, **GEN_KWARGS)

        assert capped == uncapped


def test_the_same_seed_gives_the_same_map_with_a_cap():
    """
    Test that the generator stays deterministic with a cap set.
    """
    kwargs = dict(GEN_KWARGS, hall_alarm_cap=1)

    for seed in range(20):
        assert generate_map(seed, **kwargs) == generate_map(seed, **kwargs)


@pytest.mark.parametrize("cap", [-1, N_MAX + 1])
def test_a_cap_outside_its_range_raises(cap):
    """
    Test that a cap below 0 or above N_max raises ValueError naming the key.
    A cap above N_max would put more alarms on a map than the true state has
    queue slots for.

    Parameters:
        cap: An invalid cap.
    """
    kwargs = dict(GEN_KWARGS, hall_alarm_cap=cap)

    with pytest.raises(ValueError, match="hall_alarm_cap"):
        generate_map(0, **kwargs)


def test_a_cap_of_zero_is_valid_when_n_max_is_zero():
    """
    Test both ends of the range at once: with N_max 0 the only valid cap is 0.
    """
    kwargs = dict(GEN_KWARGS, n_max_hall_alarms=0, hall_alarm_cap=0)

    assert len(generate_map(0, **kwargs).alarms) == 1


# The environment.


@pytest.mark.parametrize("cap", [None, *range(N_MAX + 1)])
def test_the_true_state_keeps_its_length_at_every_cap(make_env, env_kwargs, cap):
    """
    Test that the true state is as long with any cap as with none (2,370 with
    the default config), which is what lets a checkpoint from a capped
    curriculum stage load in the next stage. Lowering n_max_hall_alarms
    instead would shorten it.

    Parameters:
        cap: The hall-alarm cap, or None.
    """
    expected = true_state_size(
        env_kwargs["max_map_size"], env_kwargs["n_max_hall_alarms"]
    )
    env = make_env(map=None, hall_alarm_cap=cap)

    _, info = env.reset(seed=0)
    assert info["state"].shape == (expected,)
    assert expected == 2370

    _, _, _, _, info = env.step([4, 4, 0])
    assert info["state"].shape == (expected,)


def test_the_environment_passes_the_cap_to_the_generator(make_env):
    """
    Test that the environment's random maps obey the cap: with it at 0, no
    episode's map has a hall alarm, while n_max_hall_alarms keeps its value.
    """
    env = make_env(map=None, hall_alarm_cap=0)

    for seed in range(30):
        env.reset(seed=seed)
        assert len(env.unwrapped.grid_map.alarms) == 1

    assert env.unwrapped.n_max_hall_alarms == N_MAX


def test_a_map_file_ignores_the_cap(make_env):
    """
    Test that the cap applies to random maps only: a map file with 2 hall
    alarms still loads with both when the cap is 0.
    """
    env = make_env(map=TWO_ALARM_MAP, hall_alarm_cap=0)
    env.reset(seed=0)

    assert len(env.unwrapped.grid_map.alarms) == 3


def test_a_bad_cap_fails_on_the_first_random_map(make_env):
    """
    Test that the environment does not hide a cap outside its range: the
    first reset on random maps raises ValueError.
    """
    env = make_env(map=None, hall_alarm_cap=N_MAX + 1)

    with pytest.raises(ValueError, match="hall_alarm_cap"):
        env.reset(seed=0)
