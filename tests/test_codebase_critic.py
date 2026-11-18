"""
Tests for the MAA2C critic input (change 10.1, card "Change the MAA2C critic
input"): a centralised critic reads its own agent's observation history plus
the true state from info["state"], not every agent's observation joined. IA2C's
critics, and every actor, are unchanged.

The tests need torch, hydra and the codebase (marlbase) installed. They are
skipped where those are missing, so the rest of the suite runs without them.
"""

from pathlib import Path

import numpy as np
import pytest
import yaml
from limits import ALGORITHM_GAMMA
from gymnasium.spaces import Box
from omegaconf import DictConfig, OmegaConf

from heist_env.observations import true_state_size

torch = pytest.importorskip("torch")
model = pytest.importorskip("marlbase.ac.model")
train = pytest.importorskip("marlbase.ac.train")
ac_eval = pytest.importorskip("marlbase.ac.eval")
wrappers = pytest.importorskip("marlbase.utils.wrappers")
envs_module = pytest.importorskip("marlbase.utils.envs")

REPO = Path(__file__).resolve().parents[1]
MARLBASE = Path(model.__file__).resolve().parents[1]
CODEBASE_CONFIGS = MARLBASE / "configs"
OUR_CONFIGS = REPO / "configs"
ENV_CONFIG = yaml.safe_load(
    (OUR_CONFIGS / "env" / "heist.yaml").read_text(encoding="utf-8")
)

# The true state's length with the default config (1,932), worked out by the
# environment's own function, so the tests follow the config.
STATE_DIM = true_state_size(ENV_CONFIG["max_map_size"], ENV_CONFIG["n_max_hall_alarms"])
STATE_SPACE = Box(0.0, 1.0, (STATE_DIM,), np.float32)

# Each agent's flat observation size with the default config: thief, hacker,
# communicator.
OBS_DIMS = [218, 218, 1371]

# The card's done-when, with the default config: own observation + 1,932.
MAA2C_CRITIC_SIZES = [2150, 2150, 3303]

# Steps and environments for the hand-built batches.
STEPS, N_ENVS, N_AGENTS = 6, 2, 3


def compose(algorithm):
    """
    Return the config that run.py builds for `--config-dir configs +env=heist
    +algorithm=<algorithm>`, or skip if hydra is not installed.
    """
    hydra = pytest.importorskip("hydra")
    with hydra.initialize_config_dir(
        config_dir=str(CODEBASE_CONFIGS), version_base="1.3"
    ):
        return hydra.compose(
            "default",
            overrides=[
                f"hydra.searchpath=[file://{OUR_CONFIGS.as_posix()}]",
                "+env=heist",
                f"+algorithm={algorithm}",
            ],
        )


@pytest.fixture
def heist_spaces(make_env):
    """
    Fixture for the Heist observation and action spaces as the codebase's
    training loop sees them: one flat vector per agent.
    """
    env = wrappers.FlattenObservation(make_env())
    return env.observation_space, env.action_space


def build(spaces, algorithm, state_space=STATE_SPACE):
    """
    Return the A2CNetwork for one of our algorithm configs ("heist_ia2c" or
    "heist_maa2c"), composed through Hydra and built with the given true-state
    space, with a fixed seed.
    """
    cfg = compose(algorithm).algorithm
    torch.manual_seed(0)
    return model.A2CNetwork(
        *spaces,
        cfg,
        cfg.model.actor,
        cfg.model.critic,
        "cpu",
        state_space=state_space,
    )


def build_ppo(spaces, state_space=STATE_SPACE):
    """
    Return the codebase's MAPPO network (PPONetwork, centralised critic) with
    GRUs, as the backup would use it, built with the given true-state space.
    """
    cfg = OmegaConf.load(CODEBASE_CONFIGS / "algorithm" / "mappo.yaml").algorithm
    cfg.model.actor.use_rnn = True
    cfg.model.critic.use_rnn = True
    torch.manual_seed(0)
    return model.PPONetwork(
        *spaces,
        cfg,
        cfg.model.actor,
        cfg.model.critic,
        "cpu",
        state_space=state_space,
    )


def input_sizes(network):
    """
    Return the input size of each agent's network (the first layer's
    in_features), in agent order, for a GRU or a plain network.
    """
    sizes = []
    for net in network.independent:
        layer = net.first_layer if hasattr(net, "first_layer") else net.network[0]
        sizes.append(layer.in_features)
    return sizes


def random_inputs(steps=3, batch=2, dims=OBS_DIMS):
    """
    Return one random input per agent, each shaped (steps, batch, size), as
    the update feeds the critics.
    """
    return [torch.rand(steps, batch, size) for size in dims]


def random_batch(states=True):
    """
    Return a Batch shaped like ac/train.py's (STEPS steps, N_ENVS
    environments), with random observations and, optionally, random states.
    """
    return train.Batch(
        obss=torch.rand(STEPS + 1, N_ENVS, sum(OBS_DIMS)),
        actions=torch.zeros(STEPS, N_ENVS, N_AGENTS, dtype=torch.long),
        rewards=torch.rand(STEPS, N_ENVS, N_AGENTS),
        dones=torch.zeros(STEPS + 1, N_ENVS, dtype=torch.bool),
        filled=torch.ones(STEPS, N_ENVS),
        action_masks=torch.ones(STEPS + 1, N_ENVS, N_AGENTS, 12),
        states=torch.rand(STEPS + 1, N_ENVS, STATE_DIM) if states else None,
    )


# --- state_space_from_info ----------------------------------------------------


def test_the_state_space_matches_the_environments_true_state(make_env):
    """
    Test that the space read from a reset's info has the true state's size,
    1,932 with the default config, and holds the state the environment gave.
    """
    _, info = make_env().reset(seed=0)

    space = train.state_space_from_info(info)

    assert isinstance(space, Box)
    assert space.shape == (STATE_DIM,) == info["state"].shape == (1932,)
    assert space.dtype == np.float32
    assert np.all(space.low == 0.0) and np.all(space.high == 1.0)
    assert space.contains(info["state"])


def test_a_vector_environment_gives_the_same_size(vector_envs):
    """
    Test that the training envs' reset info (an object array with one state
    per environment, plus gymnasium's "_state" key) gives a space for one
    state, not one entry per environment.
    """
    _, info = vector_envs.reset()

    space = train.state_space_from_info(info)

    assert space.shape == (STATE_DIM,)


def test_an_environment_without_a_state_gives_none():
    """
    Test that info with no "state" key (any environment but Heist) gives None,
    so the model keeps the codebase's critics.
    """
    info = {"action_mask": [np.ones(5), np.ones(5)]}

    assert train.state_space_from_info(info) is None


# --- Critic input sizes -------------------------------------------------------


def test_the_maa2c_critics_read_their_own_observation_plus_the_state(heist_spaces):
    """
    Test the card's done-when: each MAA2C critic, and its target critic, takes
    its own agent's observation plus the true state, [2150, 2150, 3303] with
    the default config.
    """
    network = build(heist_spaces, "heist_maa2c")

    expected = [size + STATE_DIM for size in OBS_DIMS]
    assert expected == MAA2C_CRITIC_SIZES
    assert input_sizes(network.critic) == MAA2C_CRITIC_SIZES
    assert input_sizes(network.target_critic) == MAA2C_CRITIC_SIZES
    assert network.critic_reads_state


def test_the_ia2c_critics_ignore_the_state(heist_spaces):
    """
    Test that IA2C, built with the same state space, keeps each critic on its
    own observation only.
    """
    network = build(heist_spaces, "heist_ia2c")

    assert input_sizes(network.critic) == OBS_DIMS
    assert input_sizes(network.target_critic) == OBS_DIMS
    assert not network.critic_reads_state


def test_without_a_state_a_centralised_critic_keeps_the_codebase_input(
    heist_spaces,
):
    """
    Test that a centralised critic built with no state space (an environment
    without info["state"]) still gets every agent's observation joined, as in
    the codebase.
    """
    network = build(heist_spaces, "heist_maa2c", state_space=None)

    assert input_sizes(network.critic) == [sum(OBS_DIMS)] * N_AGENTS
    assert not network.critic_reads_state


def test_the_actors_are_the_same_for_ia2c_and_maa2c(heist_spaces):
    """
    Test that the state reaches only the critics: both algorithms' actors take
    each agent's own observation, so the comparison differs only in the
    critic.
    """
    ia2c = build(heist_spaces, "heist_ia2c")
    maa2c = build(heist_spaces, "heist_maa2c")

    assert input_sizes(maa2c.actor) == input_sizes(ia2c.actor) == OBS_DIMS


def test_mappo_gets_the_same_critic_input(heist_spaces):
    """
    Test that the MAPPO backup (PPONetwork) sizes its critics the same way, so
    switching to it needs no more code.
    """
    network = build_ppo(heist_spaces)

    assert input_sizes(network.critic) == MAA2C_CRITIC_SIZES


# --- get_value ----------------------------------------------------------------


def test_each_maa2c_critic_reads_its_own_observation_not_the_others(heist_spaces):
    """
    Test that changing only the hacker's observation changes only the
    hacker's value: no critic reads another agent's observation.
    """
    network = build(heist_spaces, "heist_maa2c")
    inputs = random_inputs()
    states = torch.rand(3, 2, STATE_DIM)

    with torch.no_grad():
        before, _ = network.get_value(inputs, None, states=states)
        inputs[1] = torch.rand_like(inputs[1])
        after, _ = network.get_value(inputs, None, states=states)

    assert before.shape == (3, 2, N_AGENTS)
    assert torch.equal(before[..., 0], after[..., 0])
    assert not torch.equal(before[..., 1], after[..., 1])
    assert torch.equal(before[..., 2], after[..., 2])


def test_every_maa2c_critic_reads_the_state(heist_spaces):
    """
    Test that a different true state, with the observations fixed, changes
    every agent's value.
    """
    network = build(heist_spaces, "heist_maa2c")
    inputs = random_inputs()

    with torch.no_grad():
        first, _ = network.get_value(inputs, None, states=torch.rand(3, 2, STATE_DIM))
        second, _ = network.get_value(inputs, None, states=torch.rand(3, 2, STATE_DIM))

    for agent in range(N_AGENTS):
        assert not torch.equal(first[..., agent], second[..., agent])


def test_the_target_critic_reads_the_state_too(heist_spaces):
    """
    Test that the target critic, which gives the bootstrap values, also reads
    the state.
    """
    network = build(heist_spaces, "heist_maa2c")
    inputs = random_inputs()

    with torch.no_grad():
        first, _ = network.get_value(
            inputs, None, target=True, states=torch.rand(3, 2, STATE_DIM)
        )
        second, _ = network.get_value(
            inputs, None, target=True, states=torch.rand(3, 2, STATE_DIM)
        )

    assert not torch.equal(first, second)


def test_the_ia2c_values_ignore_the_state(heist_spaces):
    """
    Test that IA2C gives the same values whatever state is passed, and with no
    state at all.
    """
    network = build(heist_spaces, "heist_ia2c")
    inputs = random_inputs()

    with torch.no_grad():
        none, _ = network.get_value(inputs, None)
        first, _ = network.get_value(inputs, None, states=torch.rand(3, 2, STATE_DIM))
        second, _ = network.get_value(inputs, None, states=torch.rand(3, 2, STATE_DIM))

    assert torch.equal(none, first)
    assert torch.equal(first, second)


def test_the_maa2c_critic_needs_the_state(heist_spaces):
    """
    Test that asking an MAA2C critic for values without the state raises a
    ValueError, not a shape error inside the GRU.
    """
    network = build(heist_spaces, "heist_maa2c")

    with pytest.raises(ValueError, match="state"):
        network.get_value(random_inputs(), None)


def test_evaluate_actions_passes_the_state_to_the_critic(heist_spaces):
    """
    Test that evaluate_actions gives the same values as get_value with the
    same state, and that the state changes the values but not the actor's
    log-probabilities.
    """
    network = build(heist_spaces, "heist_maa2c")
    inputs = random_inputs()
    actions = [torch.zeros(3, 2, 1, dtype=torch.long) for _ in range(N_AGENTS)]
    first_states = torch.rand(3, 2, STATE_DIM)

    with torch.no_grad():
        expected, _ = network.get_value(inputs, None, states=first_states)
        values, log_probs, _, _, _ = network.evaluate_actions(
            inputs, actions, None, None, states=first_states
        )
        other_values, other_log_probs, _, _, _ = network.evaluate_actions(
            inputs, actions, None, None, states=torch.rand(3, 2, STATE_DIM)
        )

    assert torch.allclose(values, expected)
    assert not torch.equal(values, other_values)
    assert torch.equal(log_probs, other_log_probs)


# --- update -------------------------------------------------------------------


class GetValueSpy:
    """
    Wrap a network's get_value and record, for every call, whether it was the
    target critic and the states it was given.
    """

    def __init__(self, network):
        self.original = network.get_value
        self.calls = []

    def __call__(self, inputs, critic_hiddens, target=False, states=None):
        self.calls.append((target, states))
        return self.original(inputs, critic_hiddens, target=target, states=states)


@pytest.mark.parametrize("algorithm", ["heist_maa2c", "mappo"])
def test_the_update_gives_both_critic_calls_the_states(
    heist_spaces, monkeypatch, algorithm
):
    """
    Test that the update passes the target critic every step's state
    (batch.states) and the critic every step's state but the last
    (batch.states[:-1]), for A2C and for MAPPO's PPO update.
    """
    if algorithm == "mappo":
        network = build_ppo(heist_spaces)
    else:
        network = build(heist_spaces, algorithm)
    spy = GetValueSpy(network)
    monkeypatch.setattr(network, "get_value", spy)
    batch = random_batch()

    metrics = network.update(batch, step=1)

    assert np.isfinite(metrics["loss"])
    targets = [states for target, states in spy.calls if target]
    critics = [states for target, states in spy.calls if not target]
    assert len(targets) == 1
    assert len(critics) >= 1
    assert torch.equal(targets[0], batch.states)
    for states in critics:
        assert torch.equal(states, batch.states[:-1])


@pytest.mark.parametrize("with_states", [True, False])
def test_the_ia2c_update_runs_with_or_without_states(heist_spaces, with_states):
    """
    Test that IA2C's update gives a finite loss whether the batch carries
    states (they are ignored) or not.
    """
    network = build(heist_spaces, "heist_ia2c")

    metrics = network.update(random_batch(states=with_states), step=1)

    assert np.isfinite(metrics["loss"])


@pytest.mark.parametrize("algorithm", ["heist_maa2c", "mappo"])
def test_the_update_runs_without_states_for_any_environment(heist_spaces, algorithm):
    """
    Test that a centralised network built without a state space (any
    environment but Heist) still updates on a batch with no states, for A2C
    and for MAPPO's PPO update, as the codebase did before change 10.1.
    """
    if algorithm == "mappo":
        network = build_ppo(heist_spaces, state_space=None)
    else:
        network = build(heist_spaces, algorithm, state_space=None)

    metrics = network.update(random_batch(states=False), step=1)

    assert np.isfinite(metrics["loss"])


def test_the_maa2c_update_learns_from_the_state(heist_spaces):
    """
    Test that one MAA2C update changes the critic weights that read the state
    (the first layer's state columns), so the state takes part in learning.
    """
    network = build(heist_spaces, "heist_maa2c")
    layer = network.critic.independent[0].first_layer
    before = layer.weight[:, OBS_DIMS[0] :].clone()

    network.update(random_batch(), step=1)

    assert not torch.equal(before, layer.weight[:, OBS_DIMS[0] :])


# --- The rollout --------------------------------------------------------------


class StateRecorder:
    """
    Wrap a vector environment and record, apart from the rollout's own
    buffers, the info["state"] it returns: from reset, then one per step.
    With drop_state, the state is removed from info instead, like an
    environment that gives none.
    """

    def __init__(self, envs, drop_state=False):
        self.envs = envs
        self.drop_state = drop_state
        self.states = []

    def __getattr__(self, name):
        return getattr(self.envs, name)

    def _record(self, info):
        if self.drop_state:
            info.pop("state", None)
            info.pop("_state", None)
        else:
            self.states.append(np.stack(info["state"]).astype(np.float32))
        return info

    def reset(self, **kwargs):
        obs, info = self.envs.reset(**kwargs)
        self.states = []
        return obs, self._record(info)

    def step(self, actions):
        *rest, info = self.envs.step(actions)
        return (*rest, self._record(info))


@pytest.fixture(scope="module")
def vector_envs():
    """
    Fixture for 2 parallel Heist environments built by the codebase's
    _make_parallel_envs, as training builds them, shared by the rollout tests.
    """
    config = dict(ENV_CONFIG)
    name, wrapper_list = config.pop("name"), config.pop("wrappers")
    for key in ("time_limit", "time_limit_wrapper"):
        config.pop(key)
    envs = envs_module._make_parallel_envs(
        name,
        N_ENVS,
        wrapper_list,
        time_limit=None,
        clear_info=False,
        observe_id=False,
        standardise_rewards=False,
        seed=0,
        enable_video=False,
        # The config sets pass_gamma, so the algorithm's discount must come
        # with it (change 10.10).
        gamma=ALGORITHM_GAMMA,
        **DictConfig(config),
    )
    yield envs
    envs.close()


def rollout(envs, network):
    """
    Run one of ac/train.py's rollouts with the config's time limit, and return
    its length and batch.
    """
    length, batch, _ = train._collect_trajectories(
        envs,
        network,
        ENV_CONFIG["time_limit"],
        N_ENVS,
        N_AGENTS,
        "cpu",
        True,
    )
    return length, batch


def spaces_of(envs):
    """
    Return the single-environment observation and action spaces of a vector
    environment.
    """
    return envs.single_observation_space, envs.single_action_space


def test_the_rollout_stores_each_steps_true_state(vector_envs):
    """
    Test that the rollout's states are the environment's own: row t holds the
    info["state"] the environment returned before step t (row 0 from reset),
    for every step each environment ran, and the row after its last step.
    """
    envs = StateRecorder(vector_envs)
    network = build(spaces_of(envs), "heist_maa2c")

    length, batch = rollout(envs, network)

    states = batch.states
    assert states.shape == (ENV_CONFIG["time_limit"] + 1, N_ENVS, STATE_DIM)
    assert states.dtype == torch.float32
    assert len(envs.states) == length + 1
    filled = batch.filled.bool()
    for env in range(N_ENVS):
        steps = int(filled[:, env].sum())
        assert steps > 0
        for t in range(steps + 1):
            expected = torch.tensor(envs.states[t][env])
            assert torch.equal(states[t, env], expected), (t, env)
        # Rows after an environment stopped are never written.
        assert not states[steps + 1 :, env].any()


def test_the_rollout_batch_trains_maa2c(vector_envs):
    """
    Test that an MAA2C update on a real Heist rollout gives finite losses.
    """
    network = build(spaces_of(vector_envs), "heist_maa2c")
    _, batch = rollout(vector_envs, network)

    metrics = network.update(batch, step=1)

    for key in ("loss", "actor_loss", "value_loss"):
        assert np.isfinite(metrics[key]), key


@pytest.mark.parametrize(
    "algorithm, state_space",
    [("heist_ia2c", None), ("heist_ia2c", STATE_SPACE), ("heist_maa2c", None)],
)
def test_a_model_whose_critics_ignore_the_state_stores_no_states(
    vector_envs, algorithm, state_space
):
    """
    Test that only a model whose critics read the state keeps a state buffer.
    IA2C built with the state space (as train.main builds it), and any model
    built without one, get no states in the batch, even from Heist, so they
    don't pay for a (time_limit + 1, envs, 1932) buffer.
    """
    network = build(spaces_of(vector_envs), algorithm, state_space=state_space)

    _, batch = rollout(vector_envs, network)

    assert not network.critic_reads_state
    assert batch.states is None


def test_a_model_with_a_state_space_needs_a_state_from_the_environment(
    vector_envs,
):
    """
    Test that a rollout for a model built with a state space raises a
    ValueError when the environment gives no info["state"].
    """
    envs = StateRecorder(vector_envs, drop_state=True)
    network = build(spaces_of(envs), "heist_maa2c")

    with pytest.raises(ValueError, match="state"):
        rollout(envs, network)


# --- Building the model in training and evaluation ----------------------------


class Built(Exception):
    """
    Raised by the stand-in instantiate to stop train.main once the model's
    arguments are recorded.
    """


class FakeVectorEnv:
    """
    Stands in for the training envs: reset gives info with one true state per
    environment in an object array, as the Heist vector environment does.
    """

    def __init__(self, spaces):
        self.single_observation_space, self.single_action_space = spaces

    def reset(self, **kwargs):
        states = np.empty(N_ENVS, dtype=object)
        for env in range(N_ENVS):
            states[env] = np.zeros(STATE_DIM, dtype=np.float32)
        return None, {"state": states, "_state": np.ones(N_ENVS, dtype=bool)}


def test_training_builds_the_model_with_the_state_space(heist_spaces, monkeypatch):
    """
    Test that train.main passes the true state's space to the model it
    builds.
    """
    recorded = {}

    def fake_instantiate(config, *args, **kwargs):
        recorded.update(kwargs)
        raise Built

    monkeypatch.setattr(train.hydra.utils, "instantiate", fake_instantiate)
    cfg = OmegaConf.to_container(compose("heist_maa2c").algorithm)

    with pytest.raises(Built):
        train.main(FakeVectorEnv(heist_spaces), None, None, 432, **cfg)

    assert recorded["state_space"].shape == (STATE_DIM,)


def test_a_maa2c_checkpoint_loads_in_evaluation(
    heist_spaces, make_env, monkeypatch, tmp_path
):
    """
    Test that ac/eval.py rebuilds the MAA2C critics with the state's size, so
    a checkpoint saved from training loads into it with the same weights.
    """
    monkeypatch.syspath_prepend(str(MARLBASE))
    monkeypatch.chdir(tmp_path)
    cfg = OmegaConf.to_container(compose("heist_maa2c").algorithm)
    # The config trains on CUDA; build on the CPU so the test runs anywhere.
    cfg["model"]["device"] = "cpu"
    saved = build(heist_spaces, "heist_maa2c")
    checkpoint = tmp_path / "model.pt"
    torch.save(saved.state_dict(), checkpoint)
    loaded = {}

    def fake_record(env, network, *args, **kwargs):
        loaded["network"] = network

    monkeypatch.setattr(ac_eval, "record_episodes", fake_record)
    env = wrappers.FlattenObservation(make_env())

    ac_eval.main(env, str(checkpoint), **cfg)

    network = loaded["network"]
    assert input_sizes(network.critic) == MAA2C_CRITIC_SIZES
    for name, weights in saved.state_dict().items():
        assert torch.equal(network.state_dict()[name], weights), name
