"""
Tests that a rollout logs only the episodes it trained on (change 10.14).
ac/train.py's rollout runs until every parallel environment has finished one
episode. An environment that finishes early keeps stepping (the vector env
resets it), but the buffer stops storing its steps. The codebase logged every
episode that ended during the rollout, so a short episode could be logged
several times per rollout, and up to 1,820 episodes reached one log row. Now
each environment logs only its first episode, so a row holds at most one
episode per environment: 48 with our configs.

The tests run the rollout on a fake vector env whose episodes have fixed
lengths, with a model that always picks action 0. They need torch and the
codebase (marlbase) installed, and are skipped where those are missing.
"""

from pathlib import Path

import numpy as np
import pytest
import yaml
from gymnasium.spaces import Box, Discrete, Tuple

torch = pytest.importorskip("torch")
train = pytest.importorskip("marlbase.ac.train")

REPO = Path(__file__).resolve().parents[1]

# The number of parallel environments our configs train with (48).
PARALLEL_ENVS = yaml.safe_load(
    (REPO / "configs" / "algorithm" / "heist_ia2c.yaml").read_text(encoding="utf-8")
)["env"]["parallel_envs"]

N_AGENTS = 2

# Longer than every episode in these tests, as env.time_limit is for Heist.
BUFFER_LENGTH = 100


class FixedLengthVectorEnv:
    """
    A vector env, shaped like gymnasium's (below 1.0), in which environment i
    ends an episode every lengths[i] steps and resets at once. Each finished
    episode's info carries episode_returns (as the codebase's
    RecordEpisodeStatistics adds), its length and its environment's index.
    """

    def __init__(self, lengths):
        self.lengths = np.array(lengths)
        n_envs = len(lengths)
        self.single_observation_space = Tuple([Box(0.0, 1.0, (1,))] * N_AGENTS)
        self.observation_space = Tuple([Box(0.0, 1.0, (n_envs, 1))] * N_AGENTS)
        self.single_action_space = Tuple([Discrete(2)] * N_AGENTS)
        self.t = np.zeros(n_envs, dtype=int)

    def _obs(self):
        return tuple(
            np.zeros((len(self.lengths), 1), dtype=np.float32) for _ in range(N_AGENTS)
        )

    def reset(self):
        self.t[:] = 0
        return self._obs(), {}

    def step(self, actions):
        self.t += 1
        done = self.t >= self.lengths
        info = {}
        if done.any():
            final_info = np.full(len(self.lengths), None, dtype=object)
            for i in np.flatnonzero(done):
                final_info[i] = {
                    "episode_returns": np.zeros(N_AGENTS, dtype=np.float32),
                    "episode_length": int(self.t[i]),
                    "env": int(i),
                }
                self.t[i] = 0
            info = {"final_info": final_info, "_final_info": done.copy()}
        rewards = np.zeros((len(self.lengths), N_AGENTS), dtype=np.float32)
        truncated = np.zeros(len(self.lengths), dtype=bool)
        return self._obs(), rewards, done, truncated, info


class ActionZeroModel:
    """
    A stand-in for the A2C model with only what the rollout calls: every
    agent picks action 0 in every environment.
    """

    critic_reads_state = False

    def init_actor_hiddens(self, batch_size):
        return None

    def act(self, obss, hiddens, action_mask=None):
        n_envs = obss[0].shape[0]
        return torch.zeros(N_AGENTS, n_envs, 1, dtype=torch.long), hiddens


def rollout(lengths):
    """
    Run one of ac/train.py's rollouts on a FixedLengthVectorEnv and return
    its length, batch and logged episode infos.
    """
    return train._collect_trajectories(
        FixedLengthVectorEnv(lengths),
        ActionZeroModel(),
        BUFFER_LENGTH,
        len(lengths),
        N_AGENTS,
        "cpu",
        False,
    )


def test_an_early_environment_logs_one_episode():
    """
    Test the case from the run logs: environment 0 ends an episode every 2
    steps while environment 1 needs 10, so environment 0 ends 5 episodes
    during the rollout. Only its first one is logged, with environment 1's
    one, and the rollout still lasts 10 steps.
    """
    length, _, infos = rollout([2, 10])

    assert length == 10
    assert sorted(info["env"] for info in infos) == [0, 1]


def test_the_logged_episodes_are_the_trained_ones():
    """
    Test that each logged episode is the one the buffer holds: its length is
    the number of filled steps for its environment.
    """
    lengths = [3, 1, 7, 2, 9]
    _, batch, infos = rollout(lengths)

    filled = batch.filled.sum(dim=0)
    assert len(infos) == len(lengths)
    for info in infos:
        assert info["episode_length"] == lengths[info["env"]]
        assert info["episode_length"] == int(filled[info["env"]])


def test_a_rollout_never_logs_more_episodes_than_environments():
    """
    Test the card's done-when with the configs' 48 environments: with episode
    lengths 1 to 48 (the codebase logged 198 episodes here), the rollout logs
    exactly one episode per environment.
    """
    lengths = list(range(1, PARALLEL_ENVS + 1))

    _, _, infos = rollout(lengths)

    assert len(infos) == PARALLEL_ENVS
    assert sorted(info["env"] for info in infos) == list(range(PARALLEL_ENVS))


def test_episodes_that_end_together_are_all_logged():
    """
    Test that the fix drops no episode the rollout trained on: when every
    environment ends on the same step, all of them are logged.
    """
    _, _, infos = rollout([5] * PARALLEL_ENVS)

    assert len(infos) == PARALLEL_ENVS
