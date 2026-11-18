"""
Tests for n-step returns at the end of an episode (change 10.11). The rollout
buffer is as long as env.time_limit, and an episode that ends sooner leaves
padded steps after it. The buffer marks only the step where the episode ends,
so the codebase's returns for the last n_steps - 1 steps used to add the target
critic's value of a padded step. dones_after_end keeps the done flag set on
every later step, so the value after the end counts as 0.

The tests need torch, hydra and the codebase (marlbase) installed. They are
skipped where those are missing, so the rest of the suite runs without them.
"""

import copy

import pytest
from test_codebase_critic import N_AGENTS, OBS_DIMS, STATE_DIM, build, build_ppo

torch = pytest.importorskip("torch")
train = pytest.importorskip("marlbase.ac.train")
utils = pytest.importorskip("marlbase.utils.utils")
wrappers = pytest.importorskip("marlbase.utils.wrappers")

# A buffer of 40 steps holding two episodes that end early, after 10 and 20
# steps. Both leave padding longer than the configs' n_steps (16 and 5), so
# every return that looks past an end lands inside the buffer.
STEPS = 40
ENDS = (10, 20)
N_ENVS = len(ENDS)

GAMMA = 0.999
N_STEPS = 16


@pytest.fixture
def heist_spaces(make_env):
    """
    Fixture for the Heist observation and action spaces as the codebase's
    training loop sees them: one flat vector per agent.
    """
    env = wrappers.FlattenObservation(make_env())
    return env.observation_space, env.action_space


def raw_dones():
    """
    Return the done flags as ac/train.py stores them: True only at the index
    after each episode's last step.
    """
    dones = torch.zeros(STEPS + 1, N_ENVS, dtype=torch.bool)
    for env, end in enumerate(ENDS):
        dones[end, env] = True
    return dones


def padded_batch(padding):
    """
    Return a Batch shaped like ac/train.py's, with random values on the real
    steps and `padding` in every observation and state after each episode's
    end. The training loop leaves zeros there; the tests also put other values
    there to show that nothing reads them.
    """
    torch.manual_seed(1)
    obss = torch.rand(STEPS + 1, N_ENVS, sum(OBS_DIMS))
    states = torch.rand(STEPS + 1, N_ENVS, STATE_DIM)
    rewards = torch.rand(STEPS, N_ENVS, N_AGENTS)
    filled = torch.ones(STEPS, N_ENVS)
    for env, end in enumerate(ENDS):
        obss[end + 1 :, env] = padding
        states[end + 1 :, env] = padding
        rewards[end:, env] = 0.0
        filled[end:, env] = 0.0
    return train.Batch(
        obss=obss,
        actions=torch.zeros(STEPS, N_ENVS, N_AGENTS, dtype=torch.long),
        rewards=rewards,
        dones=raw_dones(),
        filled=filled,
        action_masks=torch.ones(STEPS + 1, N_ENVS, N_AGENTS, 12),
        states=states,
    )


def returns_with(dones, next_values, rewards):
    """
    Return the codebase's n-step returns for the given done flags, shaped
    (STEPS, N_ENVS, N_AGENTS).
    """
    done = dones.float().unsqueeze(-1).repeat(1, 1, N_AGENTS)
    return utils.compute_nstep_returns(rewards, done, next_values, N_STEPS, GAMMA)


# --- dones_after_end ----------------------------------------------------------


def test_the_flag_stays_set_after_the_end():
    """
    Test that every index from an episode's end onward is done, and none
    before it.
    """
    ended = utils.dones_after_end(raw_dones())

    assert ended.dtype == torch.bool
    for env, end in enumerate(ENDS):
        assert not ended[:end, env].any()
        assert ended[end:, env].all()


def test_an_episode_that_fills_the_buffer_is_unchanged():
    """
    Test that flags with no early end come back as they were: all False, or
    True only at the last index.
    """
    never = torch.zeros(STEPS + 1, N_ENVS, dtype=torch.bool)
    at_limit = never.clone()
    at_limit[STEPS] = True

    assert torch.equal(utils.dones_after_end(never), never)
    assert torch.equal(utils.dones_after_end(at_limit), at_limit)


# --- compute_nstep_returns ----------------------------------------------------


def test_the_last_steps_return_only_the_rewards_left():
    """
    Test that, with the flag kept set, each of an episode's last n_steps
    returns is the discounted sum of the rewards left, however large the
    critic's values of the padded steps are.
    """
    batch = padded_batch(0.0)
    next_values = torch.full((STEPS + 1, N_ENVS, N_AGENTS), 100.0)

    returns = returns_with(
        utils.dones_after_end(batch.dones), next_values, batch.rewards
    )

    for env, end in enumerate(ENDS):
        for t in range(end - N_STEPS + 1, end):
            if t < 0:
                continue
            expected = sum(
                GAMMA ** (k - t) * batch.rewards[k, env] for k in range(t, end)
            )
            assert torch.allclose(returns[t, env], expected)
        assert torch.all(returns[end:, env] == 0.0)


def test_the_raw_flags_let_padded_values_into_the_returns():
    """
    Test the bug the change fixes: with the buffer's own flags, the last
    n_steps - 1 returns of an episode each gain gamma^n_steps times the value
    of a padded step, and no other real step changes.
    """
    batch = padded_batch(0.0)
    next_values = torch.full((STEPS + 1, N_ENVS, N_AGENTS), 100.0)

    raw = returns_with(batch.dones, next_values, batch.rewards)
    fixed = returns_with(utils.dones_after_end(batch.dones), next_values, batch.rewards)

    leak = GAMMA**N_STEPS * 100.0
    for env, end in enumerate(ENDS):
        first = max(end - N_STEPS + 1, 0)
        assert torch.allclose(raw[:first, env], fixed[:first, env])
        gained = raw[first:end, env] - fixed[first:end, env]
        assert torch.allclose(gained, torch.full_like(gained, leak), atol=1e-3)


# --- The update ---------------------------------------------------------------


def updated_parameters(network, batch):
    """
    Return the parameters of a copy of the network after one update on the
    batch, as one flat tensor.
    """
    network = copy.deepcopy(network)
    torch.manual_seed(2)
    network.update(batch, step=0)
    return torch.cat([p.detach().flatten() for p in network.parameters()])


@pytest.mark.parametrize("algorithm", ["heist_ia2c", "heist_maa2c"])
def test_padding_does_not_change_an_a2c_update(heist_spaces, algorithm):
    """
    Test that an IA2C or MAA2C update gives the same parameters whatever the
    padded steps hold, so no return reads the critic's value of one.
    """
    network = build(heist_spaces, algorithm)

    zeros = updated_parameters(network, padded_batch(0.0))
    ones = updated_parameters(network, padded_batch(1.0))

    assert torch.equal(zeros, ones)


def test_padding_does_not_change_a_ppo_update(heist_spaces):
    """
    Test the same for the MAPPO backup, whose update has its own copy of the
    line.
    """
    network = build_ppo(heist_spaces)

    zeros = updated_parameters(network, padded_batch(0.0))
    ones = updated_parameters(network, padded_batch(1.0))

    assert torch.equal(zeros, ones)
