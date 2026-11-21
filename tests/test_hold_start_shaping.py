"""
Tests for the hold-start step (HeistEnv._hold_start_step): one more step on
the team's route before the steal while the hacker does not hold the
painting's alarm. It is the HACK the hacker still has to make, since STEAL
needs that hold.

It is paid through the potential, so the HACK that starts the painting's hold
earns one step's bonus, a RELEASE before the steal takes it back, and a
HACK/RELEASE loop earns no more than standing still. After the steal the step
is never owed again.

The scenes, maps and helpers are those of test_hold_release_shaping.py: the
guard switch is off, and reward tests step two environments that differ only
in shaping_scale, so the difference between their rewards is exactly
F = gamma * Phi(s') - Phi(s).
"""

import pytest
from test_hold_release_shaping import (
    ABOVE_HALL_ZONE,
    ABOVE_PAINTING_ZONE,
    BASELINE,
    BASELINE_ENTRANCE,
    HACKER_IN_HALL_ZONE,
    HALL_ALARM,
    HALL_MAP,
    IN_PAINTING_ZONE,
    PAINTING,
    PAINTING_ALARM,
    discounted,
    make,
    phi,
    place,
    route_without_hold,
    shaping_terms,
)

from heist_env.actions import CommunicatorAction as C
from heist_env.actions import HackerAction as H
from heist_env.actions import ThiefAction as T

# The scene most reward tests start from: before the steal, the hacker inside
# the painting's zone and holding nothing, the thief just outside the zone.
BEFORE_THE_HOLD = dict(thief=ABOVE_PAINTING_ZONE, hacker=IN_PAINTING_ZONE)


# --- _hold_start_step ------------------------------------------------------


@pytest.mark.parametrize(
    "map_name, scene, expected",
    [
        # Before the steal with no hold: the HACK is still owed.
        (BASELINE, BEFORE_THE_HOLD, 1),
        # Before the steal, holding the painting's alarm: the step is done.
        (BASELINE, dict(BEFORE_THE_HOLD, held=PAINTING_ALARM), 0),
        # Before the steal, holding a hall alarm: the painting's hold is
        # still owed.
        (
            HALL_MAP,
            dict(thief=ABOVE_HALL_ZONE, hacker=HACKER_IN_HALL_ZONE, held=HALL_ALARM),
            1,
        ),
        # After the steal with no hold: never owed again.
        (BASELINE, dict(BEFORE_THE_HOLD, carrying=True), 0),
        # After the steal, still holding the painting's alarm.
        (BASELINE, dict(BEFORE_THE_HOLD, carrying=True, held=PAINTING_ALARM), 0),
        # After the steal, with the thief out.
        (
            BASELINE,
            dict(
                thief=BASELINE_ENTRANCE,
                hacker=IN_PAINTING_ZONE,
                carrying=True,
                thief_exited=True,
            ),
            0,
        ),
    ],
)
def test_hold_start_step(make_env, map_name, scene, expected):
    """
    Test each case of the rule: the step is 1 only before the steal while the
    hacker does not hold the painting's alarm, and it is a plain int so it
    adds to step counts.
    """
    _, unwrapped = make(make_env, map_name)
    place(unwrapped, **scene)

    result = unwrapped._hold_start_step()

    assert result == expected
    assert type(result) is int


@pytest.mark.parametrize("held", [None, PAINTING_ALARM])
def test_team_route_adds_the_hold_start_step(make_env, held):
    """
    Test that before the steal the team's route is the two agents' routes
    plus one while the painting's alarm is not held, and no more once it is.
    """
    _, unwrapped = make(make_env, BASELINE)
    place(unwrapped, held=held, **BEFORE_THE_HOLD)

    owed = int(held is None)
    assert unwrapped._team_route() == route_without_hold(unwrapped) + owed


@pytest.mark.parametrize("map_name", [BASELINE, HALL_MAP])
def test_the_starting_route_counts_the_hold_start_step(make_env, map_name):
    """
    Test that the route the potential is divided by includes the step, so the
    starting potential is still -shaping_scale: 4 * d(entrance, painting) for
    both agents there and back, 2 EXIT steps, and the HACK.
    """
    _, unwrapped = make(make_env, map_name)

    assert unwrapped.start_route == 4 * unwrapped.painting_to_exit + 3
    assert unwrapped.potential == pytest.approx(-unwrapped.shaping_scale)


# --- Rewards ---------------------------------------------------------------


def test_starting_the_paintings_hold_pays_one_step(make_env, env_kwargs):
    """
    Test that the HACK that starts the painting's hold before the steal pays
    F = gamma * Phi(route) - Phi(route + 1): the step it owed, and more than
    standing still pays.
    """
    gamma = env_kwargs["gamma"]
    _, unwrapped = make(make_env, BASELINE)
    place(unwrapped, **BEFORE_THE_HOLD)
    route = route_without_hold(unwrapped)

    (hack,) = shaping_terms(make_env, BASELINE, BEFORE_THE_HOLD, [H.HACK])
    (stay,) = shaping_terms(make_env, BASELINE, BEFORE_THE_HOLD, [H.STAY])

    expected = gamma * phi(unwrapped, route) - phi(unwrapped, route + 1)
    assert hack == pytest.approx(expected)
    assert hack > stay


def test_releasing_before_the_steal_takes_the_step_back(make_env, env_kwargs):
    """
    Test that a RELEASE of the painting's alarm before the steal costs the
    step the HACK earned: F = gamma * Phi(route + 1) - Phi(route) < 0.
    """
    gamma = env_kwargs["gamma"]
    scene = dict(BEFORE_THE_HOLD, held=PAINTING_ALARM)
    _, unwrapped = make(make_env, BASELINE)
    place(unwrapped, **scene)
    route = route_without_hold(unwrapped)

    (release,) = shaping_terms(make_env, BASELINE, scene, [H.RELEASE])

    expected = gamma * phi(unwrapped, route + 1) - phi(unwrapped, route)
    assert release == pytest.approx(expected)
    assert release < 0


def test_keeping_the_hold_pays_what_standing_still_pays(make_env, env_kwargs):
    """
    Test that the step is paid once: HACK again while already holding the
    painting's alarm earns only what standing still earns.
    """
    gamma = env_kwargs["gamma"]
    scene = dict(BEFORE_THE_HOLD, held=PAINTING_ALARM)
    _, unwrapped = make(make_env, BASELINE)
    place(unwrapped, **scene)
    route = route_without_hold(unwrapped)

    (hold,) = shaping_terms(make_env, BASELINE, scene, [H.HACK])

    assert hold == pytest.approx((gamma - 1) * phi(unwrapped, route))


def test_a_hack_release_loop_before_the_steal_earns_nothing_extra(make_env, env_kwargs):
    """
    Test that HACK, RELEASE, HACK, RELEASE on the painting's alarm before the
    steal earns the same discounted shaping as standing still for 4 steps, so
    the step can't be farmed.
    """
    gamma = env_kwargs["gamma"]

    loop = shaping_terms(
        make_env, BASELINE, BEFORE_THE_HOLD, [H.HACK, H.RELEASE, H.HACK, H.RELEASE]
    )
    still = shaping_terms(make_env, BASELINE, BEFORE_THE_HOLD, [H.STAY] * 4)

    assert discounted(loop, gamma) == pytest.approx(discounted(still, gamma))


def test_a_hall_hold_does_not_pay_the_step(make_env):
    """
    Test that a HACK of a hall alarm before the steal pays only what standing
    still pays: the step is for the painting's alarm alone.
    """
    scene = dict(thief=ABOVE_HALL_ZONE, hacker=HACKER_IN_HALL_ZONE)

    (hack,) = shaping_terms(make_env, HALL_MAP, scene, [H.HACK])
    (stay,) = shaping_terms(make_env, HALL_MAP, scene, [H.STAY])

    assert hack == pytest.approx(stay)


def test_the_step_is_gone_after_the_steal(make_env):
    """
    Test the whole sequence in play: the hacker's HACK clears the step, the
    thief's STEAL on the next step works because of that hold, and after the
    steal the step is not owed whether the hacker holds or not.
    """
    env, unwrapped = make(make_env, BASELINE)
    place(unwrapped, thief=PAINTING, hacker=IN_PAINTING_ZONE)
    assert unwrapped._hold_start_step() == 1

    env.step([T.STAY, H.HACK, C.SILENT])
    assert unwrapped._hold_start_step() == 0

    env.step([T.STEAL, H.HACK, C.SILENT])
    assert unwrapped.thief_carrying_painting
    assert unwrapped._hold_start_step() == 0

    env.step([T.STAY, H.RELEASE, C.SILENT])
    assert unwrapped.alarms.held is None
    assert unwrapped._hold_start_step() == 0
