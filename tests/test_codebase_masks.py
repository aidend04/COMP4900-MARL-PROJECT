"""
Tests that the padded action masks work with the codebase (change 10.6): the
environment pads every mask to 12, ac/train.py stacks them, and ac/model.py
cuts each one back to its agent's own action count before masking the logits.

The get_dist tests need torch and the codebase (marlbase) installed. They are
skipped where those are missing, so the rest of the suite runs without them.
"""

from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest
import yaml
from omegaconf import DictConfig, OmegaConf

from heist_env.actions import CommunicatorAction, HackerAction, ThiefAction

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "env" / "heist.yaml"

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


@pytest.mark.parametrize("map_name", [None, "baseline"], ids=["random", "baseline"])
def test_a_codebase_policy_never_picks_a_masked_action(make_env, map_name):
    """
    Test card 3.4's done-when: over 1,000 steps of an untrained IA2C network
    acting through the codebase (a random policy), no agent ever picks an
    action its mask rules out. A holding hacker only ever picks HACK or
    RELEASE, so a frozen hacker never moves; the run must reach that state.
    """
    torch = pytest.importorskip("torch")
    model = pytest.importorskip("marlbase.ac.model")
    wrappers = pytest.importorskip("marlbase.utils.wrappers")

    # The codebase's training loop needs one flat vector per agent.
    env = wrappers.FlattenObservation(make_env(map=map_name))
    configs = Path(model.__file__).resolve().parents[1] / "configs" / "algorithm"
    cfg = OmegaConf.load(configs / "ia2c.yaml").algorithm
    torch.manual_seed(0)
    network = model.A2CNetwork(
        env.observation_space,
        env.action_space,
        cfg,
        cfg.model.actor,
        cfg.model.critic,
        "cpu",
    )

    obs, info = env.reset(seed=0)
    hiddens = network.init_actor_hiddens(1)
    holding_steps = 0
    for _ in range(1000):
        # The masks and observations in the shapes ac/train.py gives model.act:
        # (agents, 1 environment, 12) and one (1, length) tensor per agent.
        masks = torch.tensor(np.stack(info["action_mask"]), dtype=torch.float32)
        inputs = [torch.tensor(o, dtype=torch.float32).unsqueeze(0) for o in obs]
        with torch.no_grad():
            chosen, hiddens = network.act(inputs, hiddens, masks.unsqueeze(1))
        actions = [int(action.item()) for action in chosen]

        for mask, action in zip(info["action_mask"], actions):
            assert mask[action], (actions, info["action_mask"])
        if env.unwrapped.alarms.held is not None:
            holding_steps += 1
            assert actions[1] in (HackerAction.HACK, HackerAction.RELEASE)

        obs, _, terminated, truncated, info = env.step(actions)
        if terminated or truncated:
            obs, info = env.reset()
            hiddens = network.init_actor_hiddens(1)

    assert holding_steps > 0


class MaskRecorder:
    """
    Wrap a vector environment and record, apart from the rollout's own
    buffers, the masks it returns and the actions it is sent.

    Every action passed to step() is checked against the mask the environment
    last returned for that environment and agent (from reset, or from the
    previous step, which after an auto-reset is the new episode's mask). Any
    action the mask forbids is kept in violations as (step, env, agent,
    action). rollout_masks holds the masks since the last reset, one entry per
    step, so the rollout's stored masks can be compared with them.
    """

    def __init__(self, envs):
        self.envs = envs
        self.current = None
        self.rollout_masks = []
        self.violations = []
        self.steps = 0

    def __getattr__(self, name):
        return getattr(self.envs, name)

    def _record(self, info):
        assert "action_mask" in info
        self.current = np.stack(info["action_mask"]).astype(bool)
        self.rollout_masks.append(self.current)

    def reset(self, **kwargs):
        obs, info = self.envs.reset(**kwargs)
        self.rollout_masks = []
        self._record(info)
        return obs, info

    def step(self, actions):
        # ac/train.py sends one list per agent, each with one action per env.
        sent = np.asarray(actions).T
        step = len(self.rollout_masks) - 1
        for env, agent_actions in enumerate(sent):
            for agent, action in enumerate(agent_actions):
                if not self.current[env, agent, action]:
                    self.violations.append((step, env, agent, int(action)))
        self.steps += len(sent)
        result = self.envs.step(actions)
        self._record(result[-1])
        return result


def test_the_training_rollout_never_picks_a_masked_action(env_kwargs):
    """
    Test card 3.4's done-when on the path training takes: ac/train.py's
    _collect_trajectories, on 4 parallel environments built by the codebase's
    _make_parallel_envs, for at least 1,000 environment steps.

    The masks are recorded from the vector environment itself (MaskRecorder),
    not read back from the rollout's buffer, so the test fails if the rollout
    stops refreshing the actor's mask after a step. Every action sent to the
    environment is valid in the mask the environment last returned, including
    after an environment resets and gets a new episode's masks, and every mask
    the rollout stores equals the one the environment returned for that step.
    """
    torch = pytest.importorskip("torch")
    model = pytest.importorskip("marlbase.ac.model")
    train = pytest.importorskip("marlbase.ac.train")
    envs_module = pytest.importorskip("marlbase.utils.envs")

    config = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    n_envs = 4
    vector_envs = envs_module._make_parallel_envs(
        config["name"],
        n_envs,
        config["wrappers"],
        time_limit=None,
        clear_info=False,
        observe_id=False,
        standardise_rewards=False,
        seed=0,
        enable_video=False,
        # env_kwargs holds gamma; pass_gamma lets it through (change 10.10).
        pass_gamma=True,
        **DictConfig(env_kwargs),
    )
    envs = MaskRecorder(vector_envs)
    configs = Path(model.__file__).resolve().parents[1] / "configs" / "algorithm"
    cfg = OmegaConf.load(configs / "ia2c.yaml").algorithm
    torch.manual_seed(0)
    network = model.A2CNetwork(
        envs.single_observation_space,
        envs.single_action_space,
        cfg,
        cfg.model.actor,
        cfg.model.critic,
        "cpu",
    )

    steps = 0
    try:
        while steps < 1000:
            length, batch, _ = train._collect_trajectories(
                envs, network, config["time_limit"], n_envs, 3, "cpu", True
            )
            # Every action sent to the environment, on every environment and
            # every step, was valid in the mask the environment returned.
            assert envs.violations == []
            assert len(envs.rollout_masks) == length + 1

            # The rollout stored the environment's masks, not stale ones.
            # filled is (steps, environments): 1 where a step was recorded.
            filled = batch.filled[:length].bool()
            returned = torch.tensor(
                np.stack(envs.rollout_masks[:length]), dtype=torch.float32
            )
            stored = batch.action_masks[:length]
            assert torch.equal(stored[filled], returned[filled])

            # And each stored action is valid in its stored mask.
            actions = batch.actions[:length].unsqueeze(-1)
            chosen = torch.gather(stored, -1, actions).squeeze(-1)
            assert (chosen[filled] == 1).all()
            steps += int(filled.sum())
    finally:
        envs.close()
    assert envs.steps >= 1000
