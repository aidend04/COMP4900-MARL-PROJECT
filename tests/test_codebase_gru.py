"""
Tests for the per-agent GRU switch (change 10.2): use_rnn in the algorithm
config can be one bool for every agent, as in the codebase, or a list with one
bool per agent. configs/algorithm/heist_maa2c_memoryless.yaml uses the list to
turn the GRU off for the thief and hacker actors only.

The tests need torch, hydra and the codebase (marlbase) installed. They are
skipped where those are missing, so the rest of the suite runs without them.
"""

from pathlib import Path

import pytest
from omegaconf import OmegaConf

torch = pytest.importorskip("torch")
models = pytest.importorskip("marlbase.utils.models")
model = pytest.importorskip("marlbase.ac.model")
wrappers = pytest.importorskip("marlbase.utils.wrappers")

REPO = Path(__file__).resolve().parents[1]
CODEBASE_CONFIGS = Path(model.__file__).resolve().parents[1] / "configs"
OUR_CONFIGS = REPO / "configs"

# Small sizes for the network tests: three agents with different input and
# output sizes, like the thief, hacker and communicator.
INPUTS = [5, 5, 7]
HIDDEN = [16, 16]
OUTPUTS = [3, 4, 2]

# Thief and hacker without a GRU, communicator with one.
MEMORYLESS = [False, False, True]


def network_types(network):
    """
    Return the class name of each agent's network, in agent order.
    """
    return [type(net).__name__ for net in network.independent]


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


def build_a2c(spaces, actor_use_rnn, critic_use_rnn=True):
    """
    Return an A2CNetwork for the Heist spaces, built from the codebase's
    maa2c.yaml with the given use_rnn values and the GRU sizes we train with.
    """
    cfg = OmegaConf.load(CODEBASE_CONFIGS / "algorithm" / "maa2c.yaml").algorithm
    cfg.model.actor.use_rnn = actor_use_rnn
    cfg.model.critic.use_rnn = critic_use_rnn
    torch.manual_seed(0)
    return model.A2CNetwork(*spaces, cfg, cfg.model.actor, cfg.model.critic, "cpu")


# --- MultiAgentIndependentNetwork ---------------------------------------------


def test_a_list_gives_each_agent_its_own_network_type():
    """
    Test that use_rnn=[False, False, True] gives a plain network to the first
    two agents and a GRU network to the third, in agent order.
    """
    network = models.MultiAgentIndependentNetwork(
        INPUTS, HIDDEN, OUTPUTS, use_rnn=MEMORYLESS
    )

    assert network_types(network) == ["FCNetwork", "FCNetwork", "RNNNetwork"]


@pytest.mark.parametrize(
    "use_rnn, expected", [(True, "RNNNetwork"), (False, "FCNetwork")]
)
def test_one_bool_still_applies_to_every_agent(use_rnn, expected):
    """
    Test that one bool works as it did before the change: every agent gets
    the same network type.
    """
    network = models.MultiAgentIndependentNetwork(
        INPUTS, HIDDEN, OUTPUTS, use_rnn=use_rnn
    )

    assert network_types(network) == [expected] * 3


def test_a_hydra_list_works_like_a_plain_list():
    """
    Test that a ListConfig, which is what Hydra gives for a YAML list, gives
    the same networks as a plain list.
    """
    network = models.MultiAgentIndependentNetwork(
        INPUTS, HIDDEN, OUTPUTS, use_rnn=OmegaConf.create(MEMORYLESS)
    )

    assert network_types(network) == ["FCNetwork", "FCNetwork", "RNNNetwork"]


@pytest.mark.parametrize("use_rnn", [[True, False], [True, False, True, True]])
def test_a_list_of_the_wrong_length_is_rejected(use_rnn):
    """
    Test that a list with more or fewer flags than agents raises, so a typo
    in the config cannot silently leave an agent with the wrong network.
    """
    with pytest.raises(AssertionError):
        models.MultiAgentIndependentNetwork(INPUTS, HIDDEN, OUTPUTS, use_rnn=use_rnn)


def test_sizes_are_kept_for_each_agent():
    """
    Test that each agent's network keeps its own input and output size,
    whether or not it has a GRU.
    """
    network = models.MultiAgentIndependentNetwork(
        INPUTS, HIDDEN, OUTPUTS, use_rnn=MEMORYLESS
    )

    for net, in_size, out_size in zip(network.independent, INPUTS, OUTPUTS):
        layers = [m for m in net.modules() if isinstance(m, torch.nn.Linear)]
        assert layers[0].in_features == in_size
        assert layers[-1].out_features == out_size


def test_hidden_states_are_none_only_for_agents_without_a_gru():
    """
    Test that init_hiddens gives None for each agent without a GRU and a
    (1 layer, batch, 128) tensor of zeros for each agent with one.
    """
    network = models.MultiAgentIndependentNetwork(
        INPUTS, [128, 128], OUTPUTS, use_rnn=MEMORYLESS
    )

    hiddens = network.init_hiddens(4, "cpu")

    assert hiddens[0] is None
    assert hiddens[1] is None
    assert hiddens[2].shape == (1, 4, 128)
    assert not hiddens[2].any()


# --- MultiAgentSharedNetwork --------------------------------------------------


def test_shared_networks_follow_the_list():
    """
    Test that with sharing off (one network per agent) the shared class also
    gives each agent the network type its flag asks for.
    """
    network = models.MultiAgentSharedNetwork(
        INPUTS, HIDDEN, OUTPUTS, sharing_indices=False, use_rnn=MEMORYLESS
    )

    assert [type(net).__name__ for net in network.networks] == [
        "FCNetwork",
        "FCNetwork",
        "RNNNetwork",
    ]


def test_agents_sharing_a_network_must_agree_on_the_gru():
    """
    Test that two agents who share one network but ask for different use_rnn
    values raise, instead of one agent silently getting the other's choice.
    """
    with pytest.raises(AssertionError):
        models.MultiAgentSharedNetwork(
            [5, 5, 7],
            HIDDEN,
            [3, 3, 2],
            sharing_indices=[0, 0, 1],
            use_rnn=[True, False, True],
        )


@pytest.mark.parametrize(
    "inputs, outputs, sharing_indices, use_rnn",
    [
        ([5, 7], [3, 2], [0, 1], [False, True]),
        ([5, 5, 7], [3, 3, 2], [0, 0, 1], [False, False, True]),
        ([5, 5, 7], [3, 3, 2], [0, 0, 1], [True, True, False]),
    ],
    ids=["one-each", "shared-plain-group", "shared-gru-group"],
)
def test_shared_groups_with_and_without_a_gru_run_forward(
    inputs, outputs, sharing_indices, use_rnn
):
    """
    Test that forward runs when one sharing group has a GRU and another does
    not: each group gets only its own hidden states, so the group without a
    GRU keeps None. Two steps in a row check that the GRU state carries over
    and changes, and that each output keeps its agent's size.
    """
    network = models.MultiAgentSharedNetwork(
        inputs, HIDDEN, outputs, sharing_indices=sharing_indices, use_rnn=use_rnn
    )
    hiddens = network.init_hiddens(4, "cpu")
    torch.manual_seed(0)

    for _ in range(2):
        start = [None if h is None else h.clone() for h in hiddens]
        x = [torch.rand(1, 4, size) for size in inputs]
        outs, hiddens = network(x, hiddens)

        for out, size in zip(outs, outputs):
            assert out.shape == (1, 4, size)
        for hidden, before, has_gru in zip(hiddens, start, use_rnn):
            if has_gru:
                assert hidden.shape == (1, 4, HIDDEN[0])
                assert not torch.equal(hidden, before)
            else:
                assert hidden is None


# --- A2CNetwork on the Heist environment --------------------------------------


def test_a2c_acts_with_mixed_hidden_states(heist_spaces, make_env):
    """
    Test that the codebase's act (as ac/train.py calls it) runs for several
    steps with the memoryless actors: the hidden states stay None for the
    thief and hacker, and the communicator's GRU state changes.
    """
    network = build_a2c(heist_spaces, MEMORYLESS)
    env = wrappers.FlattenObservation(make_env())
    obs, _ = env.reset(seed=0)
    hiddens = network.init_actor_hiddens(1)
    start = hiddens[2].clone()

    for _ in range(3):
        inputs = [torch.tensor(o, dtype=torch.float32).unsqueeze(0) for o in obs]
        with torch.no_grad():
            actions, hiddens = network.act(inputs, hiddens)
        assert actions.shape[0] == 3

    assert hiddens[0] is None
    assert hiddens[1] is None
    assert not torch.equal(hiddens[2], start)


def test_a2c_update_runs_with_the_memoryless_actors(heist_spaces):
    """
    Test that one training update (the codebase's A2CNetwork.update) runs on a
    batch shaped like ac/train.py's, with the memoryless actors and GRU
    critics, and gives a finite loss.
    """
    from marlbase.ac.train import Batch

    network = build_a2c(heist_spaces, MEMORYLESS)
    obs_dim = sum(space.shape[0] for space in heist_spaces[0])
    steps, n_envs, n_agents = 6, 2, 3

    batch = Batch(
        obss=torch.rand(steps + 1, n_envs, obs_dim),
        actions=torch.zeros(steps, n_envs, n_agents, dtype=torch.long),
        rewards=torch.zeros(steps, n_envs, n_agents),
        dones=torch.zeros(steps + 1, n_envs, dtype=torch.bool),
        filled=torch.ones(steps, n_envs),
        action_masks=torch.ones(steps + 1, n_envs, n_agents, 12),
    )

    metrics = network.update(batch, step=1)

    assert torch.isfinite(torch.tensor(metrics["loss"]))


# --- Configs ------------------------------------------------------------------


def test_the_memoryless_config_turns_off_only_the_ground_actors():
    """
    Test the card's done-when through Hydra, as run.py builds the config: the
    memoryless ablation gives the actors [False, False, True] (thief, hacker,
    communicator) and leaves every critic with a GRU.
    """
    cfg = compose("heist_maa2c_memoryless")

    assert list(cfg.algorithm.model.actor.use_rnn) == MEMORYLESS
    assert cfg.algorithm.model.critic.use_rnn is True


def test_the_memoryless_config_builds_the_right_networks(heist_spaces):
    """
    Test that the composed memoryless config builds plain networks for the
    thief and hacker actors, a GRU for the communicator actor, and GRU
    critics.
    """
    cfg = compose("heist_maa2c_memoryless").algorithm
    network = model.A2CNetwork(
        *heist_spaces, cfg, cfg.model.actor, cfg.model.critic, "cpu"
    )

    assert network_types(network.actor) == ["FCNetwork", "FCNetwork", "RNNNetwork"]
    assert network_types(network.critic) == ["RNNNetwork"] * 3


def test_the_memoryless_config_differs_from_maa2c_only_in_the_actor_gru():
    """
    Test that the ablation changes nothing but the actors' use_rnn, so it is a
    fair comparison with the main MAA2C run.
    """
    ablation = compose("heist_maa2c_memoryless")
    main = compose("heist_maa2c")

    ablation.algorithm.model.actor.use_rnn = True
    ablation.algorithm.name = main.algorithm.name

    assert OmegaConf.to_container(ablation.algorithm) == OmegaConf.to_container(
        main.algorithm
    )


@pytest.mark.parametrize("algorithm", ["heist_ia2c", "heist_maa2c"])
def test_the_main_configs_keep_the_gru_on_for_every_agent(algorithm):
    """
    Test that the main IA2C and MAA2C runs still give every actor and critic
    a GRU, with no parameter sharing.
    """
    cfg = compose(algorithm).algorithm.model

    for part in (cfg.actor, cfg.critic):
        assert part.use_rnn is True
        assert part.parameter_sharing is False
