"""
Tests that the padded action masks work with the codebase (change 10.6): the
environment pads every mask to 12, ac/train.py stacks them, and ac/model.py
cuts each one back to its agent's own action count before masking the logits.

The get_dist tests need torch and the codebase (marlbase) installed. They are
skipped where those are missing, so the rest of the suite runs without them.
"""

import gymnasium as gym
import numpy as np
import pytest
from omegaconf import DictConfig

from heist_env.actions import CommunicatorAction, HackerAction, ThiefAction

# Each agent's own action count, in Agent order.
OWN_ACTIONS = [len(ThiefAction), len(HackerAction), len(CommunicatorAction)]


# EXIT for the thief and the hacker. A random pick skips it while anything
# else is valid: both agents start on the exit, so picking it ends most random
# episodes on the first step.
EXITS = [ThiefAction.EXIT, HackerAction.EXIT, None]


def random_valid_actions(rng, masks):
    """
    Return one action per agent, picked at random from the entries its padded
    mask marks valid, skipping EXIT unless it is the only one.
    """
    actions = []
    for mask, exit_action in zip(masks, EXITS):
        valid = np.flatnonzero(mask)
        others = valid[valid != exit_action]
        actions.append(int(rng.choice(others if len(others) else valid)))
    return actions


@pytest.mark.parametrize("seed", range(10))
def test_padding_stays_false_for_a_whole_episode(make_env, seed):
    """
    Test that on random maps, at every step of an episode of random valid
    actions, every mask is 12 long and its padding is False. Every action
    picked from a padded mask is one the environment accepts.
    """
    env = make_env()
    rng = np.random.default_rng(seed)
    _, info = env.reset(seed=seed)

    for _ in range(200):
        for mask, own in zip(info["action_mask"], OWN_ACTIONS):
            assert len(mask) == 12
            assert not mask[own:].any()
        _, _, terminated, truncated, info = env.step(
            random_valid_actions(rng, info["action_mask"])
        )
        if terminated or truncated:
            break


def vector_masks(env_kwargs, n_envs=3):
    """
    Return info["action_mask"] stacked the way ac/train.py does it, from a
    vector of n_envs environments built like the codebase builds them.
    """
    envs = gym.vector.SyncVectorEnv(
        [
            lambda: gym.make("heist_env:Heist-v0", **DictConfig(env_kwargs))
            for _ in range(n_envs)
        ]
    )
    _, info = envs.reset(seed=0)
    return np.stack(info["action_mask"], dtype=np.float32)


def test_the_codebase_can_stack_the_masks(env_kwargs):
    """
    Test the line in ac/train.py that crashed before the padding:
    np.stack(info["action_mask"]) on a vector of environments gives one array
    of (environments, agents, 12).
    """
    stacked = vector_masks(env_kwargs)

    assert stacked.shape == (3, 3, 12)


@pytest.fixture
def get_dist():
    """
    Fixture for the codebase's A2CNetwork.get_dist, or skip if torch or the
    codebase is not installed. get_dist uses nothing from the network itself,
    so the tests call it with None in place of a network.
    """
    pytest.importorskip("torch")
    model = pytest.importorskip("marlbase.ac.model")
    return lambda logits, masks: model.A2CNetwork.get_dist(None, logits, masks)


def test_get_dist_masks_each_agent_with_its_own_actions(env_kwargs, get_dist):
    """
    Test acting (ac/train.py): with masks stacked and swapped to (agents,
    environments, 12) as train.py does, and logits of each agent's own size,
    get_dist works, and every action the mask rules out gets probability 0.
    """
    import torch

    stacked = vector_masks(env_kwargs)
    masks = torch.tensor(stacked).swapaxes(0, 1)
    logits = [torch.randn(3, own) for own in OWN_ACTIONS]

    dist = get_dist(logits, masks)

    for agent, own in enumerate(OWN_ACTIONS):
        probs = dist[agent].probs
        assert probs.shape == (3, own)
        valid = masks[agent, :, :own].bool()
        assert (probs[~valid] == 0).all()
        assert (probs[valid] > 0).all()


def test_get_dist_works_on_a_training_batch(get_dist):
    """
    Test training (evaluate_actions): masks of (agents, steps, environments,
    12) against logits of (steps, environments, own actions). The padding is
    cut off, and the masked entries get probability 0.
    """
    import torch

    steps, n_envs = 5, 4
    masks = torch.ones(3, steps, n_envs, 12)
    masks[:, :, :, 0] = 0  # rule out action 0 for every agent
    for agent, own in enumerate(OWN_ACTIONS):
        masks[agent, :, :, own:] = 0  # padding
    logits = [torch.randn(steps, n_envs, own) for own in OWN_ACTIONS]

    dist = get_dist(logits, masks)

    for agent, own in enumerate(OWN_ACTIONS):
        probs = dist[agent].probs
        assert probs.shape == (steps, n_envs, own)
        assert (probs[..., 0] == 0).all()
        assert (probs[..., 1:] > 0).all()
