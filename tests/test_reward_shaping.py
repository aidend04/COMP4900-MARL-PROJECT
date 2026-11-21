"""
Tests for reward shaping (HeistEnv._potential and the shaping term in step)
and the steal reward (rewards.steal).

Each step adds F = gamma * Phi(s') - Phi(s) to every agent's reward, where
gamma is the algorithm's discount, which the codebase passes to the
environment (change 10.10),
with Phi = -shaping_scale * (team's route left) / (team's route at the start).
A route is the BFS steps left plus one for the EXIT action, and before the
steal the team's route has one more step while the hacker does not hold the
painting's alarm (the hold-start step, see test_hold_start_shaping.py). Each
step of route
is worth k = shaping_scale / (route at the start), so the whole route is worth
shaping_scale on every map. Phi is not reset to 0 when the episode ends: a
loss keeps the penalty for its unfinished route, and a win ends with both
agents out, at Phi = 0.

Most tests set up a scene on the baseline map, then step two environments that
differ only in shaping_scale (the config's value, and 0) or only in the steal
reward, with the same seed and actions. Neither uses randomness, so both play
the same step, and the difference between their rewards is exactly that term.

The baseline map (heist_env/maps/baseline.txt):

    #E########      entrance (0, 1), painting (6, 6), guard start (1, 8)
    #........#      BFS steps entrance -> painting: 11
    #........#
    #..##....#
    #..##....#
    #........#
    #.....P..#
    #........#
    #........#
    ##########
"""

from pathlib import Path

import numpy as np
import pytest
import yaml
from limits import ALGORITHM_GAMMA

from heist_env.actions import CommunicatorAction as C
from heist_env.actions import HackerAction as H
from heist_env.actions import ThiefAction as T
from heist_env.alarms import PAINTING_ALARM
from heist_env.benchmark import random_actions

ALGORITHM_CONFIGS = Path(__file__).resolve().parents[1] / "configs" / "algorithm"
ENV_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "env" / "heist.yaml"

ENTRANCE = (0, 1)
BELOW_ENTRANCE = (1, 1)
TWO_BELOW_ENTRANCE = (2, 1)
PAINTING = (6, 6)
# The guard's own start: far from every cell these tests use.
GUARD_PARK = (1, 8)

# BFS steps from the entrance to the painting on the baseline map. Each ground
# agent's route from the entrance is there and back, then the EXIT action:
# 2 * 11 + 1 = 23. The team's is both agents' together plus the hold-start
# step, the HACK on the painting's alarm that the steal needs: 47.
ENTRANCE_TO_PAINTING = 11
EXIT_STEP = 1
HOLD_START_STEP = 1
START_ROUTE = 2 * ENTRANCE_TO_PAINTING + EXIT_STEP
TEAM_START_ROUTE = 2 * START_ROUTE + HOLD_START_STEP

STEP_COST = 0.001


@pytest.fixture
def scale(env_kwargs):
    """
    Fixture for the config's shaping_scale: what the whole route is worth.
    """
    return env_kwargs["shaping_scale"]


@pytest.fixture
def k(scale):
    """
    Fixture for what one step of route is worth on the baseline map:
    shaping_scale / 47, the team's route at the start.
    """
    return scale / TEAM_START_ROUTE


@pytest.fixture
def gamma(env_kwargs):
    """
    Fixture for the environment's gamma: the algorithm's discount.
    """
    return env_kwargs["gamma"]


def place(
    env,
    thief=ENTRANCE,
    hacker=ENTRANCE,
    guard=GUARD_PARK,
    carrying=False,
    thief_exited=False,
    painting_held=False,
):
    """
    Set up a scene on the unwrapped environment, then recompute the stored
    potential so the next step's F starts from this scene.

    Parameters:
        env: The unwrapped environment, just reset.
        thief, hacker, guard: (row, col) of each.
        carrying: Whether the thief carries the painting.
        thief_exited: Whether the thief has used EXIT after the steal.
        painting_held: Whether the hacker holds the painting's alarm, which
            STEAL needs. Set directly, wherever the hacker stands.
    """
    env.thief_position = thief
    env.hacker_position = hacker
    env.guard.position = guard
    env.thief_carrying_painting = carrying
    env.thief_exited = thief_exited
    if painting_held:
        env.alarms.hack(PAINTING_ALARM)
    env.potential = env._potential()


def bonus(make_env, actions, **scene):
    """
    Play one step from the same scene with shaping on (the config's values)
    and off (shaping_scale 0), and return the difference in reward: F.

    Parameters:
        make_env: The make_env fixture.
        actions: One action per agent, in agent order.
        scene: Passed to place.

    Returns:
        float: Reward with shaping minus reward without.
    """
    rewards = []
    for overrides in ({}, {"shaping_scale": 0}):
        env = make_env(map="baseline", **overrides)
        env.reset(seed=0)
        place(env.unwrapped, **scene)
        _, step_rewards, *_ = env.step(list(actions))
        assert len(set(step_rewards)) == 1
        rewards.append(step_rewards[0])
    return rewards[0] - rewards[1]


# The potential.


def test_start_potential_is_both_routes_there_and_back(make_env, scale):
    """
    Test that after reset each ground agent's route is entrance -> painting ->
    exit, then EXIT (2 * 11 + 1 = 23 steps on the baseline map), the team's
    starting route is both together plus the hold-start step (47), and the
    stored potential is -shaping_scale.
    """
    env = make_env(map="baseline").unwrapped
    env.reset(seed=0)

    assert env.painting_to_exit == ENTRANCE_TO_PAINTING
    assert env.start_route == TEAM_START_ROUTE
    assert env.potential == pytest.approx(-scale)


@pytest.mark.parametrize("seed", range(10))
def test_the_whole_route_is_worth_shaping_scale_on_every_map(make_env, scale, seed):
    """
    Test that on random training maps of different sizes the starting route
    is 4 times the entrance -> painting distance (both agents, there and back)
    plus each agent's EXIT step and the hold-start step, and the starting
    potential is -shaping_scale whatever the route's length.
    """
    env = make_env(map=None).unwrapped
    env.reset(seed=seed)

    assert env.start_route == (
        4 * env.painting_to_exit + 2 * EXIT_STEP + HOLD_START_STEP
    )
    assert env.potential == pytest.approx(-scale)


def test_potential_is_zero_with_shaping_off(make_env):
    """
    Test that shaping_scale 0 gives a potential of 0 in any scene.
    """
    env = make_env(map="baseline", shaping_scale=0).unwrapped
    env.reset(seed=0)
    place(env, thief=PAINTING, hacker=TWO_BELOW_ENTRANCE, carrying=True)

    assert env.potential == 0


def test_hacker_route_runs_to_the_painting_then_the_exit(make_env, k):
    """
    Test that before the steal the hacker's route is its distance to the
    painting plus painting -> exit plus the EXIT step (9 + 11 + 1 from two
    cells below the entrance), with the hold-start step on top while the
    painting's alarm is not held, and after the steal its distance to the
    exit plus the EXIT step (2 + 1).
    """
    env = make_env(map="baseline").unwrapped
    env.reset(seed=0)

    place(env, thief=ENTRANCE, hacker=TWO_BELOW_ENTRANCE, carrying=False)
    hacker_route = 9 + 11 + EXIT_STEP + HOLD_START_STEP
    assert env.potential == pytest.approx(-k * (START_ROUTE + hacker_route))

    # The thief carries the painting on the exit cell: only its EXIT step is
    # left.
    place(env, thief=ENTRANCE, hacker=TWO_BELOW_ENTRANCE, carrying=True)
    assert env.potential == pytest.approx(-k * (EXIT_STEP + 2 + EXIT_STEP))


def test_the_hackers_route_never_rises_at_the_steal(make_env):
    """
    Test the triangle inequality the hacker's route relies on: from every
    walkable cell, d(cell, exit) <= d(cell, painting) + d(painting, exit), so
    the steal can lower the hacker's route but never raise it.
    """
    for map_name, seed in (("baseline", 0), (None, 1), (None, 2)):
        env = make_env(map=map_name).unwrapped
        env.reset(seed=seed)
        reachable = env.distance_to_exit >= 0

        before = env.distance_to_painting[reachable] + env.painting_to_exit
        after = env.distance_to_exit[reachable]
        assert (after <= before).all()


def test_an_exited_thief_counts_zero(make_env, k):
    """
    Test that a thief who has exited after the steal adds nothing, leaving
    only the hacker's route.
    """
    env = make_env(map="baseline").unwrapped
    env.reset(seed=0)
    place(
        env,
        thief=ENTRANCE,
        hacker=TWO_BELOW_ENTRANCE,
        carrying=True,
        thief_exited=True,
    )

    assert env.potential == pytest.approx(-k * (2 + EXIT_STEP))


# The bonus F on one step.


def test_a_step_toward_the_painting_earns_a_bonus(make_env, k, gamma):
    """
    Test that the thief stepping from the entrance toward the painting, with
    the hacker staying on the entrance (route 23, plus the hold-start step),
    gets F = gamma * Phi(routes 22 + 24) - Phi(routes 23 + 24) > 0.
    """
    f = bonus(make_env, (T.DOWN, H.STAY, C.SILENT))

    assert f == pytest.approx(gamma * -k * (22 + 24) + k * (23 + 24))
    assert f > 0


def test_the_hacker_stepping_toward_the_painting_earns_a_bonus(make_env):
    """
    Test that the hacker, like the thief, gets a positive F for stepping from
    the entrance toward the painting before the steal.
    """
    assert bonus(make_env, (T.STAY, H.DOWN, C.SILENT)) > 0


def test_standing_still_earns_less_than_moving_toward(make_env, scale, gamma):
    """
    Test that staying put at the start gives F = (1 - gamma) * k * 47 =
    (1 - gamma) * shaping_scale, smaller than a step toward the painting.
    """
    still = bonus(make_env, (T.STAY, H.STAY, C.SILENT))
    toward = bonus(make_env, (T.DOWN, H.STAY, C.SILENT))

    assert still == pytest.approx((1 - gamma) * scale)
    assert still < toward


def test_a_step_away_from_the_painting_costs(make_env, k, gamma):
    """
    Test that the thief stepping back toward the entrance, away from the
    painting, gets a negative F.
    """
    f = bonus(make_env, (T.UP, H.STAY, C.SILENT), thief=BELOW_ENTRANCE)

    assert f == pytest.approx(gamma * -k * (23 + 24) + k * (22 + 24))
    assert f < 0


def test_the_routes_at_the_steal(make_env, k, gamma):
    """
    Test the routes on the step of the steal. The thief's stays the same:
    painting -> exit -> EXIT is 0 + 11 + 1 before and 11 + 1 after. The
    hacker's, two cells below the entrance, falls from 9 + 11 + 1 to 2 + 1,
    since it now goes straight to the exit. The painting's alarm is held, as
    the steal needs, so no hold-start step is owed before or after.
    """
    f = bonus(
        make_env,
        (T.STEAL, H.STAY, C.SILENT),
        thief=PAINTING,
        hacker=TWO_BELOW_ENTRANCE,
        painting_held=True,
    )

    thief_route = ENTRANCE_TO_PAINTING + EXIT_STEP
    before = -k * (thief_route + 9 + 11 + EXIT_STEP)
    after = -k * (thief_route + 2 + EXIT_STEP)
    assert f == pytest.approx(gamma * after - before)


def test_a_loss_keeps_its_unfinished_route(make_env, scale, gamma):
    """
    Test that a step ending the episode in a loss (here a catch at the
    entrance) does not refund the potential: Phi(s') still holds the whole
    starting route, so F is the same as standing still, not +shaping_scale.
    """
    f = bonus(make_env, (T.STAY, H.STAY, C.SILENT), guard=BELOW_ENTRANCE)

    assert f == pytest.approx((1 - gamma) * scale)


def test_exit_after_the_steal_earns_a_steps_bonus(make_env, k, gamma):
    """
    Test that EXIT is the route's last step: the thief using EXIT on the exit
    cell after the steal, with the hacker staying two cells below the entrance
    (route 2 + 1), takes its own route from 1 to 0, so
    F = gamma * Phi(route 3) - Phi(routes 1 + 3) > 0.
    """
    f = bonus(
        make_env,
        (T.EXIT, H.STAY, C.SILENT),
        hacker=TWO_BELOW_ENTRANCE,
        carrying=True,
    )

    assert f == pytest.approx(gamma * -k * 3 + k * (1 + 3))
    assert f > 0


def test_the_hackers_exit_earns_a_steps_bonus(make_env, k):
    """
    Test that the hacker using EXIT on the exit cell, after the steal and with
    the thief already out, earns one step of route: its route goes from 1 to
    0, so F = gamma * 0 + k = k.
    """
    f = bonus(
        make_env,
        (T.STAY, H.EXIT, C.SILENT),
        carrying=True,
        thief_exited=True,
    )

    assert f == pytest.approx(k)


def test_an_early_exit_earns_no_bonus(make_env, scale, gamma):
    """
    Test that EXIT before the steal, which ends the episode as an early exit,
    does not count as the route's last step: the team's route stays at 47,
    so F is the same as standing still.
    """
    f = bonus(make_env, (T.STAY, H.EXIT, C.SILENT))

    assert f == pytest.approx((1 - gamma) * scale)


def test_a_win_ends_at_potential_zero(make_env):
    """
    Test that a win, with the painting carried and both agents out, ends with
    a potential of 0.
    """
    env = make_env(map="baseline")
    env.reset(seed=0)
    place(env.unwrapped, carrying=True)

    _, _, terminated, _, info = env.step([T.EXIT, H.EXIT, C.SILENT])

    assert terminated
    assert info["metrics"]["outcome"] == "win"
    assert env.unwrapped.potential == 0


def test_shaping_off_leaves_the_reward_unchanged(make_env):
    """
    Test that with shaping_scale 0 a plain step pays only the step cost.
    """
    env = make_env(map="baseline", shaping_scale=0)
    env.reset(seed=0)
    place(env.unwrapped)

    _, rewards, *_ = env.step([T.DOWN, H.STAY, C.SILENT])

    assert rewards == pytest.approx([-STEP_COST] * 3)


def test_the_worked_example(make_env):
    """
    Test the numbers with shaping_scale = 1 and gamma = 1, step cost
    included, both agents starting on the entrance (routes 23 + 23 plus the
    hold-start step, so each step of route is worth 1 / 47) and the hacker
    staying put: a thief step toward the painting nets -0.001 + 1 / 47 =
    +0.0203, and standing still nets -0.001.
    """
    rewards = {}
    for name, thief_action in (("toward", T.DOWN), ("still", T.STAY)):
        env = make_env(map="baseline", shaping_scale=1.0, gamma=1.0)
        env.reset(seed=0)
        place(env.unwrapped)
        _, step_rewards, *_ = env.step([thief_action, H.STAY, C.SILENT])
        rewards[name] = step_rewards[0]

    assert rewards["toward"] == pytest.approx(-0.001 + 1 / 47)
    assert rewards["still"] == pytest.approx(-0.001)


# A whole episode.


@pytest.mark.parametrize(
    "map_name, seed", [("baseline", 0), ("baseline", 1), (None, 2), (None, 3)]
)
def test_the_discounted_bonus_sums_to_the_change_in_potential(make_env, map_name, seed):
    """
    Test that over a whole episode, sum of gamma^t * F_t =
    gamma^T * Phi(s_T) - Phi(s_0): the bonus depends only on where the episode
    started and where it ended, so an episode that ends closer to the goal
    scores better. Also test that info["metrics"]["shaping"] is the
    undiscounted sum of F.

    Random valid actions, never EXIT before the steal, on the baseline map and
    on random training maps.
    """
    shaped = make_env(map=map_name)
    unshaped = make_env(map=map_name, shaping_scale=0)
    _, info = shaped.reset(seed=seed)
    unshaped.reset(seed=seed)

    env = shaped.unwrapped
    start = env.potential
    assert start == pytest.approx(-env.shaping_scale)

    rng = np.random.default_rng(seed)
    total = 0.0
    discounted = 0.0
    t = 0
    terminated = False
    while not terminated:
        actions = random_actions(
            info["action_mask"],
            rng,
            early_exit=False,
            carrying=env.thief_carrying_painting,
        )
        _, shaped_rewards, terminated, _, info = shaped.step(actions)
        _, unshaped_rewards, unshaped_terminated, _, _ = unshaped.step(actions)
        assert terminated == unshaped_terminated

        f = shaped_rewards[0] - unshaped_rewards[0]
        total += f
        discounted += env.gamma**t * f
        t += 1

    # env.potential now holds Phi of the episode's last state.
    end = env.potential
    assert discounted == pytest.approx(env.gamma**t * end - start)
    # So the bonus never pays more than the whole route is worth.
    assert discounted <= env.shaping_scale + 1e-9
    assert info["metrics"]["shaping"] == pytest.approx(total)


def test_metrics_shaping_is_zero_with_shaping_off(make_env):
    """
    Test that an episode with shaping off reports 0 shaping.
    """
    env = make_env(map="baseline", shaping_scale=0)
    env.reset(seed=0)

    # The thief walks straight out of the entrance: an early exit on step 1.
    _, _, terminated, _, info = env.step([T.EXIT, H.STAY, C.SILENT])

    assert terminated
    assert info["metrics"]["shaping"] == 0


# The steal reward.


def steal_differences(make_env, env_kwargs, steps, **scene):
    """
    Play the same steps from the same scene with the config's steal reward and
    with a steal reward of 0, shaping off in both, and return the difference
    in reward on each step.

    Parameters:
        make_env: The make_env fixture.
        env_kwargs: The env_kwargs fixture.
        steps: A list of actions per step, each one action per agent.
        scene: Passed to place.

    Returns:
        list[float]: Reward with the steal reward minus reward without, per step.
    """
    per_env = []
    for steal in (env_kwargs["rewards"]["steal"], 0):
        rewards = {**env_kwargs["rewards"], "steal": steal}
        env = make_env(map="baseline", shaping_scale=0, rewards=rewards)
        env.reset(seed=0)
        place(env.unwrapped, **scene)
        per_env.append([env.step(list(actions))[1][0] for actions in steps])
    return [a - b for a, b in zip(*per_env)]


def test_stealing_pays_the_steal_reward_once(make_env, env_kwargs):
    """
    Test that the step the thief takes the painting pays rewards.steal, and
    the steps after it pay nothing extra.
    """
    differences = steal_differences(
        make_env,
        env_kwargs,
        [(T.STEAL, H.STAY, C.SILENT), (T.STAY, H.STAY, C.SILENT)],
        thief=PAINTING,
        painting_held=True,
    )

    assert differences == pytest.approx([env_kwargs["rewards"]["steal"], 0])


def test_metrics_report_the_steal(make_env):
    """
    Test that info["metrics"]["stolen"] is True when the thief took the
    painting, here on the step the guard catches it.
    """
    env = make_env(map="baseline")
    env.reset(seed=0)
    place(env.unwrapped, thief=PAINTING, guard=(5, 6), painting_held=True)

    _, _, terminated, _, info = env.step([T.STEAL, H.STAY, C.SILENT])

    assert terminated
    assert info["metrics"]["outcome"] == "caught"
    assert info["metrics"]["stolen"]


# The config.


def test_the_env_config_has_no_discount_of_its_own():
    """
    Test that the env config holds no shaping discount and asks the codebase
    for the algorithm's (pass_gamma), so the two can never differ. That the
    codebase then passes algorithm.gamma is tested in
    tests/test_codebase_time_limit.py.
    """
    config = yaml.safe_load(ENV_CONFIG.read_text(encoding="utf-8"))

    assert "shaping_gamma" not in config and "gamma" not in config
    assert config["pass_gamma"] is True


@pytest.mark.parametrize("name", ["heist_ia2c", "heist_maa2c"])
def test_the_algorithm_configs_hold_the_discount(name):
    """
    Test that both main algorithm configs set gamma, the one value the
    environment's shaping now uses, and that they agree. The memoryless config
    inherits gamma from heist_maa2c.
    """
    path = ALGORITHM_CONFIGS / f"{name}.yaml"
    config = yaml.safe_load(path.read_text(encoding="utf-8"))

    assert config["algorithm"]["gamma"] == ALGORITHM_GAMMA
