"""
Tests for the finished-hold step (HeistEnv._finished_hold_step and
HeistEnv._update_hold_used), hold_used in the true state, and the painting
cell going blank in the ground window after the steal.

The finished-hold step is one more step on the hacker's route while it holds
an alarm the thief no longer needs: the RELEASE it still has to make.
    - Painting's alarm (index 0): the thief carries the painting and is not
      inside the zone.
    - Hall alarm: the thief has been inside the zone during this hold
      (hold_used) and is not inside it now.
It is paid through the potential, so RELEASE earns one step's bonus and a new
HACK takes it back.

Every scene runs with the guard switch off, so no step draws a random number
and nobody is caught. Reward tests step two environments that differ only in
shaping_scale (the config's value, and 0), as in test_reward_shaping.py, so
the difference between their rewards is exactly F = gamma * Phi(s') - Phi(s).

The baseline map (heist_env/maps/baseline.txt): entrance (0, 1), painting
(6, 6). Its only alarm is the painting's, index 0, with r = 1: the zone is
rows 5 to 7, columns 5 to 7.

The hall map (heist_env/maps/eval_one_alarm_unavoidable.txt), r = 1:

    ##########      entrance (1, 0), painting (10, 2)
    E........#      hall alarm (5, 6), index 1. Its zone is (4, 5), (4, 6),
    #........#      (4, 7), (5, 6), (6, 5), (6, 6), (6, 7): the wall row cuts
    #........#      the rest.
    #........#
    ######A###
    #........#
    #........#
    #........#
    #........#
    #.P......#
    ##########
"""

import pytest

from heist_env.actions import CommunicatorAction as C
from heist_env.actions import HackerAction as H
from heist_env.actions import ThiefAction as T
from heist_env.comm_map import CHANNELS as COMM_CHANNELS
from heist_env.observations import (
    GROUND_CHANNELS,
    STATE_SCALARS,
    ground_window,
    true_state_size,
)

BASELINE = "baseline"
HALL_MAP = "eval_one_alarm_unavoidable"

PAINTING_ALARM = 0
HALL_ALARM = 1

# Baseline map cells.
PAINTING = (6, 6)
IN_PAINTING_ZONE = (5, 5)
# One row above the painting's zone, so outside it.
ABOVE_PAINTING_ZONE = (4, 6)
# The top row of the painting's zone, one step below ABOVE_PAINTING_ZONE.
TOP_OF_PAINTING_ZONE = (5, 6)
BASELINE_ENTRANCE = (0, 1)

# Hall map cells.
IN_HALL_ZONE = (4, 6)
HACKER_IN_HALL_ZONE = (4, 5)
# One row above the hall zone, so outside it.
ABOVE_HALL_ZONE = (3, 6)
HALL_ENTRANCE = (1, 0)


def make(make_env, map_name, **overrides):
    """
    Build and reset the environment on a named map with the guard switch off.

    Parameters:
        make_env: The make_env fixture.
        map_name: A file in heist_env/maps/ without ".txt".
        overrides: Config keys to change, such as shaping_scale.

    Returns:
        (env, unwrapped): the gym.make wrapper and the HeistEnv inside it.
    """
    env = make_env(map=map_name, guard=False, **overrides)
    env.reset(seed=0)
    return env, env.unwrapped


def place(
    unwrapped,
    thief,
    hacker,
    carrying=False,
    thief_exited=False,
    held=None,
    hold_used=False,
):
    """
    Set up a scene on the unwrapped environment, then recompute the stored
    potential so the next step's F starts from this scene.

    Parameters:
        unwrapped: The HeistEnv, just reset.
        thief, hacker: (row, col) of each.
        carrying: Whether the thief carries the painting.
        thief_exited: Whether the thief has used EXIT after the steal.
        held: The alarm index the hacker holds, or None.
        hold_used: Whether the thief has been inside the held zone during this
            hold.
    """
    unwrapped.thief_position = thief
    unwrapped.hacker_position = hacker
    unwrapped.thief_carrying_painting = carrying
    unwrapped.thief_exited = thief_exited
    if held is not None:
        unwrapped.alarms.hack(held)
    unwrapped.hold_used = hold_used
    unwrapped.potential = unwrapped._potential()


def route_without_hold(unwrapped):
    """
    The team's route from the trusted per-agent _route, without any
    finished-hold step: what the route was before this change.

    Parameters:
        unwrapped: The HeistEnv.
    """
    return unwrapped._route(
        unwrapped.thief_position, unwrapped.thief_exited
    ) + unwrapped._route(unwrapped.hacker_position, unwrapped.hacker_exited)


def phi(unwrapped, route):
    """
    The potential of a team route: -shaping_scale * route / route at the start.

    Parameters:
        unwrapped: The HeistEnv, for shaping_scale and start_route.
        route: The team's route left, in steps.
    """
    return -unwrapped.shaping_scale * route / unwrapped.start_route


def shaping_terms(make_env, map_name, scene, hacker_actions, thief_actions=None):
    """
    Play the same actions from the same scene with shaping on and off, and
    return F for each step: the reward with shaping minus the reward without.

    Parameters:
        make_env: The make_env fixture.
        map_name: The map to play on.
        scene: Keyword arguments for place.
        hacker_actions: One hacker action per step.
        thief_actions: One thief action per step. Default: STAY every step.

    Returns:
        list[float]: F on each step.
    """
    if thief_actions is None:
        thief_actions = [T.STAY] * len(hacker_actions)

    per_env = []
    for overrides in ({}, {"shaping_scale": 0}):
        env, unwrapped = make(make_env, map_name, **overrides)
        place(unwrapped, **scene)
        rewards = []
        for thief_action, hacker_action in zip(thief_actions, hacker_actions):
            _, step_rewards, terminated, _, _ = env.step(
                [thief_action, hacker_action, C.SILENT]
            )
            assert not terminated
            assert len(set(step_rewards)) == 1
            rewards.append(step_rewards[0])
        per_env.append(rewards)
    return [on - off for on, off in zip(*per_env)]


def discounted(terms, gamma):
    """
    The discounted sum of per-step terms: sum of gamma^t * terms[t].

    Parameters:
        terms: One value per step.
        gamma: The discount.
    """
    return sum(gamma**t * term for t, term in enumerate(terms))


# --- _finished_hold_step ---------------------------------------------------


@pytest.mark.parametrize(
    "map_name, scene, expected",
    [
        # No hold: nothing to release.
        (
            BASELINE,
            dict(thief=ABOVE_PAINTING_ZONE, hacker=IN_PAINTING_ZONE, carrying=True),
            0,
        ),
        # Painting's alarm, before the steal: the thief still needs it.
        (
            BASELINE,
            dict(
                thief=ABOVE_PAINTING_ZONE,
                hacker=IN_PAINTING_ZONE,
                held=PAINTING_ALARM,
            ),
            0,
        ),
        # Painting's alarm, after the steal, thief still inside the zone.
        (
            BASELINE,
            dict(
                thief=PAINTING,
                hacker=IN_PAINTING_ZONE,
                carrying=True,
                held=PAINTING_ALARM,
            ),
            0,
        ),
        # Painting's alarm, after the steal, thief out of the zone: finished.
        (
            BASELINE,
            dict(
                thief=ABOVE_PAINTING_ZONE,
                hacker=IN_PAINTING_ZONE,
                carrying=True,
                held=PAINTING_ALARM,
            ),
            1,
        ),
        # Painting's alarm, thief has exited. Its stale position is inside
        # the zone, but an exited thief is in no zone: finished.
        (
            BASELINE,
            dict(
                thief=PAINTING,
                hacker=IN_PAINTING_ZONE,
                carrying=True,
                thief_exited=True,
                held=PAINTING_ALARM,
            ),
            1,
        ),
        # Hall alarm, not used yet, thief outside: the thief may still need it.
        (
            HALL_MAP,
            dict(thief=ABOVE_HALL_ZONE, hacker=HACKER_IN_HALL_ZONE, held=HALL_ALARM),
            0,
        ),
        # Hall alarm, the painting is carried but the hold is unused: the
        # painting rule does not apply to a hall alarm.
        (
            HALL_MAP,
            dict(
                thief=ABOVE_HALL_ZONE,
                hacker=HACKER_IN_HALL_ZONE,
                carrying=True,
                held=HALL_ALARM,
            ),
            0,
        ),
        # Hall alarm, used, thief still inside.
        (
            HALL_MAP,
            dict(
                thief=IN_HALL_ZONE,
                hacker=HACKER_IN_HALL_ZONE,
                held=HALL_ALARM,
                hold_used=True,
            ),
            0,
        ),
        # Hall alarm, used, thief out again: finished.
        (
            HALL_MAP,
            dict(
                thief=ABOVE_HALL_ZONE,
                hacker=HACKER_IN_HALL_ZONE,
                held=HALL_ALARM,
                hold_used=True,
            ),
            1,
        ),
        # Hall alarm, used, thief has exited (stale position inside): finished.
        (
            HALL_MAP,
            dict(
                thief=IN_HALL_ZONE,
                hacker=HACKER_IN_HALL_ZONE,
                carrying=True,
                thief_exited=True,
                held=HALL_ALARM,
                hold_used=True,
            ),
            1,
        ),
    ],
)
def test_finished_hold_step(make_env, map_name, scene, expected):
    """
    Test each case of the two rules: the step is 1 only for a finished hold,
    and it is a plain int so it adds to step counts.
    """
    _, unwrapped = make(make_env, map_name)
    place(unwrapped, **scene)

    result = unwrapped._finished_hold_step()

    assert result == expected
    assert type(result) is int


@pytest.mark.parametrize("finished", [False, True])
def test_team_route_adds_the_finished_hold_step(make_env, finished):
    """
    Test that the team's route is the two agents' routes plus the
    finished-hold step: one more only while a finished hold is held.
    """
    _, unwrapped = make(make_env, BASELINE)
    place(
        unwrapped,
        thief=ABOVE_PAINTING_ZONE,
        hacker=IN_PAINTING_ZONE,
        carrying=finished,
        held=PAINTING_ALARM,
    )

    assert unwrapped._team_route() == route_without_hold(unwrapped) + finished


# --- _update_hold_used -----------------------------------------------------


@pytest.mark.parametrize(
    "scene, before, expected",
    [
        # No hold clears it.
        (dict(thief=IN_HALL_ZONE, hacker=HACKER_IN_HALL_ZONE), True, False),
        # The thief inside the held zone sets it.
        (
            dict(thief=IN_HALL_ZONE, hacker=HACKER_IN_HALL_ZONE, held=HALL_ALARM),
            False,
            True,
        ),
        # The thief out of the zone keeps it: True stays True...
        (
            dict(thief=ABOVE_HALL_ZONE, hacker=HACKER_IN_HALL_ZONE, held=HALL_ALARM),
            True,
            True,
        ),
        # ...and False stays False.
        (
            dict(thief=ABOVE_HALL_ZONE, hacker=HACKER_IN_HALL_ZONE, held=HALL_ALARM),
            False,
            False,
        ),
        # An exited thief does not count, even at a stale position inside.
        (
            dict(
                thief=IN_HALL_ZONE,
                hacker=HACKER_IN_HALL_ZONE,
                carrying=True,
                thief_exited=True,
                held=HALL_ALARM,
            ),
            False,
            False,
        ),
    ],
)
def test_update_hold_used(make_env, scene, before, expected):
    """
    Test each rule of _update_hold_used.
    """
    _, unwrapped = make(make_env, HALL_MAP)
    place(unwrapped, hold_used=before, **scene)

    unwrapped._update_hold_used()

    assert unwrapped.hold_used is expected


def test_hold_used_follows_the_thief_through_a_hold(make_env):
    """
    Test hold_used across real steps: False while the thief has not crossed,
    True once it steps into the held zone and after it steps out, and False
    again after RELEASE. Out of the zone again, the hold is finished.
    """
    env, unwrapped = make(make_env, HALL_MAP)
    place(unwrapped, thief=ABOVE_HALL_ZONE, hacker=HACKER_IN_HALL_ZONE)

    def step(thief_action, hacker_action):
        env.step([thief_action, hacker_action, C.SILENT])

    step(T.STAY, H.HACK)
    assert unwrapped.hold_used is False

    step(T.DOWN, H.HACK)  # into the zone
    assert unwrapped.thief_position == IN_HALL_ZONE
    assert unwrapped.hold_used is True

    step(T.UP, H.HACK)  # out again
    assert unwrapped.hold_used is True
    assert unwrapped._finished_hold_step() == 1

    step(T.STAY, H.RELEASE)
    assert unwrapped.alarms.held is None
    assert unwrapped.hold_used is False


def test_reset_clears_hold_used(make_env):
    """
    Test that reset starts a new episode with hold_used False.
    """
    env, unwrapped = make(make_env, HALL_MAP)
    unwrapped.hold_used = True

    env.reset(seed=1)

    assert unwrapped.hold_used is False


# --- Rewards ---------------------------------------------------------------


def test_releasing_a_finished_hold_pays_one_step(make_env, env_kwargs):
    """
    Test that RELEASE after the thief has taken the painting out of the zone
    pays F = gamma * Phi(route) - Phi(route + 1): the step it owed.
    """
    gamma = env_kwargs["gamma"]
    scene = dict(
        thief=ABOVE_PAINTING_ZONE,
        hacker=IN_PAINTING_ZONE,
        carrying=True,
        held=PAINTING_ALARM,
    )
    _, unwrapped = make(make_env, BASELINE)
    place(unwrapped, **scene)
    route = route_without_hold(unwrapped)

    (release,) = shaping_terms(make_env, BASELINE, scene, [H.RELEASE])

    expected = gamma * phi(unwrapped, route) - phi(unwrapped, route + 1)
    assert release == pytest.approx(expected)
    assert release > 0


def test_hacking_with_nothing_to_do_costs_at_once(make_env, env_kwargs):
    """
    Test that a HACK of the painting's alarm after the steal, with the thief
    out of the zone, costs a step on that same step: F < 0.
    """
    gamma = env_kwargs["gamma"]
    scene = dict(thief=ABOVE_PAINTING_ZONE, hacker=IN_PAINTING_ZONE, carrying=True)
    _, unwrapped = make(make_env, BASELINE)
    place(unwrapped, **scene)
    route = route_without_hold(unwrapped)

    (hack,) = shaping_terms(make_env, BASELINE, scene, [H.HACK])

    expected = gamma * phi(unwrapped, route + 1) - phi(unwrapped, route)
    assert hack == pytest.approx(expected)
    assert hack < 0


@pytest.mark.parametrize(
    "map_name, scene",
    [
        # Painting's alarm before the steal.
        (BASELINE, dict(thief=ABOVE_PAINTING_ZONE, hacker=IN_PAINTING_ZONE)),
        # Hall alarm before the thief has crossed.
        (HALL_MAP, dict(thief=ABOVE_HALL_ZONE, hacker=HACKER_IN_HALL_ZONE)),
    ],
)
def test_starting_a_useful_hold_costs_nothing(make_env, map_name, scene):
    """
    Test that a HACK the thief still needs pays the same F as standing still.
    """
    (hack,) = shaping_terms(make_env, map_name, scene, [H.HACK])
    (stay,) = shaping_terms(make_env, map_name, scene, [H.STAY])

    assert hack == pytest.approx(stay)


def test_a_hold_in_use_adds_no_step(make_env, env_kwargs):
    """
    Test that holding the painting's alarm while the thief stands on the
    painting, not yet carrying, pays only what standing still pays.
    """
    gamma = env_kwargs["gamma"]
    scene = dict(thief=PAINTING, hacker=IN_PAINTING_ZONE, held=PAINTING_ALARM)
    _, unwrapped = make(make_env, BASELINE)
    place(unwrapped, **scene)
    route = route_without_hold(unwrapped)

    (hold,) = shaping_terms(make_env, BASELINE, scene, [H.HACK])

    assert hold == pytest.approx((gamma - 1) * phi(unwrapped, route))


def test_stepping_out_of_the_zone_nets_zero(make_env, env_kwargs):
    """
    Test that the thief carrying the painting out of a held zone, one step
    closer to the exit, earns nothing: its step off the route is matched by
    the step the finished hold adds. F equals standing still.
    """
    gamma = env_kwargs["gamma"]
    scene = dict(
        thief=TOP_OF_PAINTING_ZONE,
        hacker=IN_PAINTING_ZONE,
        carrying=True,
        held=PAINTING_ALARM,
    )
    _, unwrapped = make(make_env, BASELINE)
    place(unwrapped, **scene)
    route = route_without_hold(unwrapped)
    # The scene needs UP to be a step toward the exit.
    assert unwrapped.distance_to_exit[ABOVE_PAINTING_ZONE] == (
        unwrapped.distance_to_exit[TOP_OF_PAINTING_ZONE] - 1
    )

    (step_out,) = shaping_terms(
        make_env, BASELINE, scene, [H.HACK], thief_actions=[T.UP]
    )

    assert step_out == pytest.approx((gamma - 1) * phi(unwrapped, route))


def test_a_hack_release_loop_earns_what_standing_still_earns(make_env, env_kwargs):
    """
    Test that HACK, RELEASE, HACK, RELEASE on the painting's alarm after the
    steal earns the same discounted shaping as standing still for 4 steps, so
    the loop can't be farmed. (The plain sum is a little higher, by
    (1 - gamma) x one step per loop, but the agents maximise the discounted
    return, and that telescopes to the same value.)
    """
    gamma = env_kwargs["gamma"]
    scene = dict(thief=ABOVE_PAINTING_ZONE, hacker=IN_PAINTING_ZONE, carrying=True)

    loop = shaping_terms(
        make_env, BASELINE, scene, [H.HACK, H.RELEASE, H.HACK, H.RELEASE]
    )
    still = shaping_terms(make_env, BASELINE, scene, [H.STAY] * 4)

    assert discounted(loop, gamma) == pytest.approx(discounted(still, gamma))
    assert discounted(loop, gamma) <= discounted(still, gamma) + 1e-12


def test_a_hall_loop_pays_the_release_once(make_env, env_kwargs):
    """
    Test that after the thief has crossed a held hall zone, RELEASE, HACK,
    RELEASE, HACK earns the same discounted shaping as RELEASE then standing
    still: the new hold starts unused, so it owes no step and later releases
    earn nothing.
    """
    gamma = env_kwargs["gamma"]
    scene = dict(
        thief=ABOVE_HALL_ZONE,
        hacker=HACKER_IN_HALL_ZONE,
        held=HALL_ALARM,
        hold_used=True,
    )

    loop = shaping_terms(
        make_env, HALL_MAP, scene, [H.RELEASE, H.HACK, H.RELEASE, H.HACK]
    )
    once = shaping_terms(make_env, HALL_MAP, scene, [H.RELEASE, H.STAY, H.STAY, H.STAY])

    assert discounted(loop, gamma) == pytest.approx(discounted(once, gamma))


# --- True state ------------------------------------------------------------


def test_hold_used_is_the_last_state_scalar():
    """
    Test that hold_used is the true state's last scalar, after guard_pace.
    """
    assert STATE_SCALARS[-1] == "hold_used"
    assert STATE_SCALARS[:-1] == ("carrying", "holding", "tau", "guard_pace")


def test_true_state_has_2370_values(env_kwargs):
    """
    Test the true state's length with the default config: one more than
    before, for hold_used.
    """
    size = true_state_size(env_kwargs["max_map_size"], env_kwargs["n_max_hall_alarms"])

    assert size == 2370


def test_the_true_state_carries_hold_used(make_env):
    """
    Test that info["state"] reads hold_used: 0 before the thief crosses the
    held zone, 1 once it has, and 0 again after RELEASE.
    """
    env, unwrapped = make(make_env, HALL_MAP)
    place(unwrapped, thief=ABOVE_HALL_ZONE, hacker=HACKER_IN_HALL_ZONE)
    index = STATE_SCALARS.index("hold_used") - len(STATE_SCALARS)

    def step(thief_action, hacker_action):
        _, _, _, _, info = env.step([thief_action, hacker_action, C.SILENT])
        return info["state"][index]

    assert step(T.STAY, H.HACK) == 0.0
    assert step(T.DOWN, H.HACK) == 1.0
    assert step(T.UP, H.HACK) == 1.0
    assert step(T.STAY, H.RELEASE) == 0.0


# --- The painting after the steal -------------------------------------------


def window_cell(observation, position, cell, channel):
    """
    Read one channel of one map cell from a ground observation's window.

    Parameters:
        observation: A ground agent's observation tuple.
        position: The agent's (row, col).
        cell: The map cell to read.
        channel: A name in GROUND_CHANNELS.
    """
    half = observation[0].shape[1] // 2
    row = cell[0] - position[0] + half
    col = cell[1] - position[1] + half
    return observation[0][GROUND_CHANNELS.index(channel), row, col]


def test_ground_window_hides_the_painting_once_stolen(make_env):
    """
    Test ground_window directly: with stolen, the painting channel is all
    zero and the painting cell still reads as floor. Without it, the window
    is unchanged.
    """
    _, unwrapped = make(make_env, BASELINE)
    grid = unwrapped.grid_map.grid
    alarms = unwrapped.alarms
    painting = GROUND_CHANNELS.index("painting")
    floor = GROUND_CHANNELS.index("floor")

    before = ground_window(grid, alarms, IN_PAINTING_ZONE, None, None, 5)
    after = ground_window(grid, alarms, IN_PAINTING_ZONE, None, None, 5, stolen=True)

    # The painting at (6, 6) is window cell (3, 3) from (5, 5).
    assert before[painting, 3, 3] == 1.0
    assert not after[painting].any()
    assert after[floor, 3, 3] == 1.0
    # Every other channel is the same.
    others = [i for i in range(len(GROUND_CHANNELS)) if i != painting]
    assert (before[others] == after[others]).all()


def test_both_ground_agents_see_the_steal(make_env):
    """
    Test that after the thief's STEAL, the painting cell goes blank in both
    ground agents' windows, and still reads as floor. The step before, both
    see the painting.
    """
    env, unwrapped = make(make_env, BASELINE)
    place(unwrapped, thief=PAINTING, hacker=IN_PAINTING_ZONE, held=PAINTING_ALARM)

    observation, *_ = env.step([T.STAY, H.HACK, C.SILENT])
    thief, hacker, _ = observation
    assert window_cell(thief, PAINTING, PAINTING, "painting") == 1.0
    assert window_cell(hacker, IN_PAINTING_ZONE, PAINTING, "painting") == 1.0

    observation, *_ = env.step([T.STEAL, H.HACK, C.SILENT])
    thief, hacker, _ = observation
    assert unwrapped.thief_carrying_painting
    assert window_cell(thief, PAINTING, PAINTING, "painting") == 0.0
    assert window_cell(hacker, IN_PAINTING_ZONE, PAINTING, "painting") == 0.0
    assert window_cell(hacker, IN_PAINTING_ZONE, PAINTING, "floor") == 1.0


def test_the_communicator_still_sees_the_painting(make_env):
    """
    Test that only the ground window changes: the communicator's painting
    channel is the same after the steal. It hears of the steal through
    REPORT_DONE.
    """
    env, unwrapped = make(make_env, BASELINE)
    place(unwrapped, thief=PAINTING, hacker=IN_PAINTING_ZONE, held=PAINTING_ALARM)
    channel = COMM_CHANNELS.index("painting")

    observation, *_ = env.step([T.STAY, H.HACK, C.SILENT])
    before = observation[2][0][channel].copy()
    observation, *_ = env.step([T.STEAL, H.HACK, C.SILENT])
    after = observation[2][0][channel]

    assert unwrapped.thief_carrying_painting
    assert before.any()
    assert (before == after).all()
