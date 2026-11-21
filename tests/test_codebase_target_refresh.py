"""
Tests for the target critics' refresh schedule (change 10.13).
target_update_interval_or_tau is a number of updates: the target critics are
copied from the critics once every 200 updates. The codebase checked
step % 200 == 0, where step counts environment steps and grows by the rollout's
length x parallel_envs, so the copy came at random updates (about 1 in 25 with
48 environments). The update now counts its own calls, as dqn/model.py does.

The tests need torch, hydra and the codebase (marlbase) installed. They are
skipped where those are missing, so the rest of the suite runs without them.
"""

import copy

import pytest
from test_codebase_critic import build, build_ppo, compose, random_batch

torch = pytest.importorskip("torch")
wrappers = pytest.importorskip("marlbase.utils.wrappers")

# Our A2C and PPO configs. Each one's network is built by a function from
# test_codebase_critic.
ALGORITHMS = ["heist_ia2c", "heist_maa2c", "heist_mappo"]

# A short interval, so a test sees several refreshes in a few updates.
INTERVAL = 3
N_UPDATES = 10

# Step values the update can get. With them the codebase refreshed on every
# update ("always_a_multiple") or on none ("never_a_multiple").
STEP_PATTERNS = {
    "always_a_multiple": [0] * N_UPDATES,
    "never_a_multiple": [1] * N_UPDATES,
}

# Rollout lengths for the steps a real run passes: ac/train.py adds rollout
# length x parallel_envs (48) to step after each update.
ROLLOUT_LENGTHS = [137, 52, 432, 88, 201, 64, 319, 25, 150, 96]
PARALLEL_ENVS = 48


def real_steps(n_updates):
    """
    Return the step value ac/train.py passes to each of n_updates updates:
    the environment steps before it, with the rollout lengths above repeated.
    """
    steps, step = [], 0
    for k in range(n_updates):
        steps.append(step)
        step += PARALLEL_ENVS * ROLLOUT_LENGTHS[k % len(ROLLOUT_LENGTHS)]
    return steps


@pytest.fixture
def heist_spaces(make_env):
    """
    Fixture for the Heist observation and action spaces as the codebase's
    training loop sees them: one flat vector per agent.
    """
    env = wrappers.FlattenObservation(make_env())
    return env.observation_space, env.action_space


def build_network(spaces, algorithm):
    """
    Return the network for one of our algorithm configs. MAPPO uses
    build_ppo, the codebase's MAPPO network with GRUs.
    """
    if algorithm == "heist_mappo":
        return build_ppo(spaces)
    return build(spaces, algorithm)


def targets_match_critics(network):
    """
    Return True if every target critic parameter equals its critic parameter,
    which holds only right after a refresh: every optimiser step moves the
    critics away from their targets.
    """
    return all(
        torch.equal(target, critic)
        for target, critic in zip(
            network.target_critic.parameters(), network.critic.parameters()
        )
    )


def refreshed_updates(network, steps):
    """
    Run one update per value in steps, passing it as the update's step, and
    return the 1-based numbers of the updates after which the targets equal
    the critics.
    """
    refreshed = []
    for number, step in enumerate(steps, start=1):
        network.update(random_batch(), step=step)
        if targets_match_critics(network):
            refreshed.append(number)
    return refreshed


@pytest.mark.parametrize("pattern", STEP_PATTERNS)
@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_the_targets_refresh_every_interval_updates(heist_spaces, algorithm, pattern):
    """
    Test that with an interval of 3, the targets are copied after updates 3, 6
    and 9 and after no other update, whatever step values the update gets.
    A PPO update counts once, however many epochs it runs.
    """
    network = build_network(heist_spaces, algorithm)
    network.target_update_interval_or_tau = INTERVAL

    refreshed = refreshed_updates(network, STEP_PATTERNS[pattern])

    assert refreshed == [3, 6, 9]


def test_the_configs_interval_refreshes_after_update_200(heist_spaces):
    """
    Test the config's own interval of 200 on the IA2C network: the first
    refresh comes after the 200th update and not before, with the step values
    a real run passes.
    """
    network = build(heist_spaces, "heist_ia2c")
    assert network.target_update_interval_or_tau == 200

    refreshed = refreshed_updates(network, real_steps(201))

    assert refreshed == [200]


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_a_tau_below_1_moves_the_targets_every_update(heist_spaces, algorithm):
    """
    Test that with target_update_interval_or_tau below 1, every update moves
    each target parameter that share of the way toward its critic parameter:
    target = (1 - tau) x old target + tau x new critic.
    """
    tau = 0.01
    network = build_network(heist_spaces, algorithm)
    network.target_update_interval_or_tau = tau

    for step in range(3):
        before = copy.deepcopy(network.target_critic)
        network.update(random_batch(), step=step)

        for old, new, critic in zip(
            before.parameters(),
            network.target_critic.parameters(),
            network.critic.parameters(),
        ):
            assert torch.allclose(new, (1 - tau) * old + tau * critic, atol=1e-7)


def test_an_interval_of_exactly_1_leaves_the_targets_alone(heist_spaces):
    """
    Test that target_update_interval_or_tau of exactly 1 changes nothing, as
    in the codebase: neither the interval branch (above 1) nor the tau branch
    (below 1) runs.
    """
    network = build(heist_spaces, "heist_maa2c")
    network.target_update_interval_or_tau = 1.0
    before = copy.deepcopy(network.target_critic)

    for step in range(3):
        network.update(random_batch(), step=step)

    for old, new in zip(before.parameters(), network.target_critic.parameters()):
        assert torch.equal(old, new)


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_every_config_refreshes_every_200_updates(algorithm):
    """
    Test that each of our A2C and PPO configs sets the interval to 200
    updates.
    """
    cfg = compose(algorithm).algorithm

    assert cfg.target_update_interval_or_tau == 200
