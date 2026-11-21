"""
Tests for loading a checkpoint before training (change 10.15):
algorithm.load_path, read by main in the codebase's ac/train.py, which calls
load_checkpoint to copy a saved model's weights into the model it has just
built. Each curriculum stage starts from the stage before it this way.

The tests need torch, hydra and the codebase (marlbase) installed. They are
skipped where those are missing, so the rest of the suite runs without them.
"""

import numpy as np
import pytest
from gymnasium.spaces import Box
from omegaconf import OmegaConf
from test_codebase_critic import (
    ENV_CONFIG,
    MARLBASE,
    STATE_DIM,
    FakeVectorEnv,
    build,
    build_ppo,
    compose,
    random_inputs,
)

from heist_env.observations import true_state_size

torch = pytest.importorskip("torch")
train = pytest.importorskip("marlbase.ac.train")
wrappers = pytest.importorskip("marlbase.utils.wrappers")

BUILDERS = {
    "heist_ia2c": lambda spaces, **kwargs: build(spaces, "heist_ia2c", **kwargs),
    "heist_maa2c": lambda spaces, **kwargs: build(spaces, "heist_maa2c", **kwargs),
    "mappo": build_ppo,
}

# The true state's length if n_max_hall_alarms were 0 and not the config's 2:
# two alert-queue slots shorter.
SHORT_STATE_DIM = true_state_size(ENV_CONFIG["max_map_size"], 0)
SHORT_STATE_SPACE = Box(0.0, 1.0, (SHORT_STATE_DIM,), np.float32)


@pytest.fixture
def heist_spaces(make_env):
    """
    Fixture for the Heist observation and action spaces as the codebase's
    training loop sees them: one flat vector per agent.
    """
    env = wrappers.FlattenObservation(make_env())
    return env.observation_space, env.action_space


def trained(network):
    """
    Move every weight of a freshly built network by a random amount, in
    place, so it stands in for a trained model: build() seeds torch, so two
    fresh networks start with the same weights.

    Parameters:
        network: The model to change.

    Returns:
        The same network.
    """
    torch.manual_seed(1)
    with torch.no_grad():
        for parameter in network.parameters():
            parameter.add_(0.1 * torch.randn_like(parameter))
    return network


def save(network, folder):
    """
    Save a network's weights the way ac/train.py's main does.

    Parameters:
        network: The model to save.
        folder: A pytest tmp_path, which is absolute.

    Returns:
        Path: The checkpoint file.
    """
    checkpoint = folder / "model_s0.pt"
    torch.save(network.state_dict(), checkpoint)
    return checkpoint


def action_probabilities(network, inputs):
    """
    Return each agent's action probabilities for a batch of inputs, from
    fresh hidden states.

    Parameters:
        network: The model.
        inputs: One tensor per agent, shaped (steps, batch, size).
    """
    hiddens = network.init_actor_hiddens(inputs[0].shape[1])
    with torch.no_grad():
        logits, _ = network.actor(inputs, hiddens)
    return [torch.softmax(agent_logits, dim=-1) for agent_logits in logits]


def values(network, inputs, states, target=False):
    """
    Return the critics' (or the target critics') values for a batch of inputs
    and true states, from fresh hidden states.
    """
    hiddens = network.init_critic_hiddens(inputs[0].shape[1], target=target)
    with torch.no_grad():
        result, _ = network.get_value(inputs, hiddens, target=target, states=states)
    return result


# --- load_checkpoint ----------------------------------------------------------


@pytest.mark.parametrize("algorithm", BUILDERS)
def test_a_reloaded_model_acts_and_values_the_same(heist_spaces, tmp_path, algorithm):
    """
    Test the card's done-when: a model that loads a saved checkpoint gives the
    same action probabilities and the same critic and target-critic values as
    the model that was saved, and different ones before it loads.
    """
    saved = trained(BUILDERS[algorithm](heist_spaces))
    fresh = BUILDERS[algorithm](heist_spaces)
    inputs = random_inputs()
    states = torch.rand(3, 2, STATE_DIM)
    before = action_probabilities(fresh, inputs)

    train.load_checkpoint(fresh, save(saved, tmp_path), "cpu")

    expected = action_probabilities(saved, inputs)
    for agent, probabilities in enumerate(action_probabilities(fresh, inputs)):
        assert torch.equal(probabilities, expected[agent])
        assert not torch.equal(probabilities, before[agent])
    for target in (False, True):
        assert torch.equal(
            values(fresh, inputs, states, target),
            values(saved, inputs, states, target),
        )


def test_every_weight_is_loaded(heist_spaces, tmp_path):
    """
    Test that the load covers the whole model: every entry of the state dict
    (actors, critics, target critics) equals the saved one.
    """
    saved = trained(build(heist_spaces, "heist_maa2c"))
    fresh = build(heist_spaces, "heist_maa2c")

    train.load_checkpoint(fresh, save(saved, tmp_path), "cpu")

    loaded = fresh.state_dict()
    assert loaded.keys() == saved.state_dict().keys()
    for name, weights in saved.state_dict().items():
        assert torch.equal(loaded[name], weights), name


def test_the_path_can_be_a_string(heist_spaces, tmp_path):
    """
    Test that the path works as a str, which is how Hydra passes it.
    """
    saved = trained(build(heist_spaces, "heist_ia2c"))
    fresh = build(heist_spaces, "heist_ia2c")

    train.load_checkpoint(fresh, str(save(saved, tmp_path)), "cpu")

    inputs = random_inputs()
    assert torch.equal(
        action_probabilities(fresh, inputs)[0], action_probabilities(saved, inputs)[0]
    )


def test_the_optimiser_starts_fresh_and_trains_the_loaded_weights(
    heist_spaces, tmp_path
):
    """
    Test that loading leaves the optimiser as it was built: it holds no Adam
    state, and it still points at the model's own parameters, so its steps
    change the weights that were loaded.
    """
    saved = trained(build(heist_spaces, "heist_maa2c"))
    fresh = build(heist_spaces, "heist_maa2c")

    train.load_checkpoint(fresh, save(saved, tmp_path), "cpu")

    assert fresh.optimizer.state_dict()["state"] == {}
    optimised = {
        id(parameter)
        for group in fresh.optimizer.param_groups
        for parameter in group["params"]
    }
    assert optimised == {id(parameter) for parameter in fresh.parameters()}


def test_a_relative_path_raises(heist_spaces, tmp_path, monkeypatch):
    """
    Test that a relative path raises ValueError even when the file exists
    under the current folder: Hydra changes into the run's output folder, so
    in a real run a relative path would point somewhere else.
    """
    network = build(heist_spaces, "heist_ia2c")
    save(network, tmp_path)
    monkeypatch.chdir(tmp_path)

    with pytest.raises(ValueError, match="absolute"):
        train.load_checkpoint(network, "model_s0.pt", "cpu")


def test_a_missing_file_raises(heist_spaces, tmp_path):
    """
    Test that an absolute path with no file raises FileNotFoundError, and
    that a folder does not count as a file.
    """
    network = build(heist_spaces, "heist_ia2c")

    with pytest.raises(FileNotFoundError):
        train.load_checkpoint(network, tmp_path / "missing.pt", "cpu")
    with pytest.raises(FileNotFoundError):
        train.load_checkpoint(network, tmp_path, "cpu")


@pytest.mark.parametrize("algorithm", ["heist_maa2c", "mappo"])
def test_a_checkpoint_with_another_state_size_raises(heist_spaces, tmp_path, algorithm):
    """
    Test that a centralised-critic checkpoint saved with a shorter true state
    (as n_max_hall_alarms 0 would give) does not load into a model built for
    the full one: load_state_dict raises, and the run stops.
    """
    saved = BUILDERS[algorithm](heist_spaces, state_space=SHORT_STATE_SPACE)
    fresh = BUILDERS[algorithm](heist_spaces)
    assert SHORT_STATE_DIM < STATE_DIM

    with pytest.raises(RuntimeError, match="size mismatch"):
        train.load_checkpoint(fresh, save(saved, tmp_path), "cpu")


def test_a_checkpoint_from_another_algorithm_raises(heist_spaces, tmp_path):
    """
    Test that an IA2C checkpoint does not load into MAA2C: the critics'
    input sizes differ.
    """
    saved = build(heist_spaces, "heist_ia2c")
    fresh = build(heist_spaces, "heist_maa2c")

    with pytest.raises(RuntimeError, match="size mismatch"):
        train.load_checkpoint(fresh, save(saved, tmp_path), "cpu")


@pytest.mark.parametrize("cap", [0, 1])
def test_a_capped_stages_checkpoint_loads_with_no_cap(make_env, tmp_path, cap):
    """
    Test the check left from the hall-alarm cap (curriculum step 1.3): a
    centralised-critic model sized from an environment with hall_alarm_cap
    set loads into one sized from an environment with no cap, because the cap
    leaves the true state's length alone.

    Parameters:
        cap: The earlier stage's hall-alarm cap.
    """
    networks = []
    for stage_cap in (cap, None):
        env = wrappers.FlattenObservation(make_env(map=None, hall_alarm_cap=stage_cap))
        _, info = env.reset(seed=0)
        networks.append(
            build(
                (env.observation_space, env.action_space),
                "heist_maa2c",
                state_space=train.state_space_from_info(info),
            )
        )
    saved, fresh = trained(networks[0]), networks[1]

    train.load_checkpoint(fresh, save(saved, tmp_path), "cpu")

    inputs = random_inputs()
    states = torch.rand(3, 2, STATE_DIM)
    assert torch.equal(values(fresh, inputs, states), values(saved, inputs, states))


# --- main and the config ------------------------------------------------------


class Watched(Exception):
    """
    Raised by the stand-in logger to stop train.main once the model is built
    and any checkpoint is loaded, before training starts.
    """


class StopAtWatch:
    """
    Stands in for the logger: main calls watch right after the load.
    """

    def watch(self, model):
        raise Watched


def run_main_until_training(heist_spaces, monkeypatch, **overrides):
    """
    Run train.main up to the point where training would start, with a
    stand-in for load_checkpoint that records its arguments.

    Parameters:
        heist_spaces: The heist_spaces fixture.
        monkeypatch: pytest's monkeypatch.
        overrides: Keys to set on the MAA2C algorithm config; a value of
            "absent" removes the key.

    Returns:
        list: One (model, load_path, device) tuple per load_checkpoint call.
    """
    calls = []
    # The config names the model as ac.model.A2CNetwork, as run.py sees it.
    monkeypatch.syspath_prepend(str(MARLBASE))
    monkeypatch.setattr(
        train, "load_checkpoint", lambda *arguments: calls.append(arguments)
    )
    cfg = OmegaConf.to_container(compose("heist_maa2c").algorithm)
    cfg["model"]["device"] = "cpu"
    for key, value in overrides.items():
        if value == "absent":
            cfg.pop(key)
        else:
            cfg[key] = value

    with pytest.raises(Watched):
        train.main(FakeVectorEnv(heist_spaces), None, StopAtWatch(), 432, **cfg)
    return calls


@pytest.mark.parametrize("algorithm", ["heist_ia2c", "heist_maa2c", "heist_mappo"])
def test_runs_train_from_scratch_by_default(algorithm):
    """
    Test that every Heist algorithm config composes with load_path null, from
    the codebase's default.yaml, so a run with no override loads nothing.
    """
    assert compose(algorithm).algorithm.load_path is None


@pytest.mark.parametrize("load_path", [None, "absent"])
def test_main_loads_nothing_without_a_path(heist_spaces, monkeypatch, load_path):
    """
    Test that main does not call load_checkpoint when load_path is null or
    the config has no such key.
    """
    calls = run_main_until_training(heist_spaces, monkeypatch, load_path=load_path)

    assert calls == []


def test_main_loads_the_path_into_the_model_it_built(
    heist_spaces, monkeypatch, tmp_path
):
    """
    Test that with load_path set main calls load_checkpoint once, before
    training, with the model it built, that path and the model's device.
    """
    checkpoint = str(tmp_path / "model_s0.pt")

    calls = run_main_until_training(heist_spaces, monkeypatch, load_path=checkpoint)

    assert len(calls) == 1
    network, load_path, device = calls[0]
    assert isinstance(network, torch.nn.Module)
    assert load_path == checkpoint
    assert device == "cpu"


def test_main_starts_from_the_saved_weights(heist_spaces, monkeypatch, tmp_path):
    """
    Test main and load_checkpoint together: the model main is about to train
    has the saved model's weights.
    """
    monkeypatch.syspath_prepend(str(MARLBASE))
    saved = trained(build(heist_spaces, "heist_maa2c"))
    cfg = OmegaConf.to_container(compose("heist_maa2c").algorithm)
    cfg["model"]["device"] = "cpu"
    cfg["load_path"] = str(save(saved, tmp_path))
    watched = []

    class KeepModel:
        def watch(self, model):
            watched.append(model)
            raise Watched

    with pytest.raises(Watched):
        train.main(FakeVectorEnv(heist_spaces), None, KeepModel(), 432, **cfg)

    loaded = watched[0].state_dict()
    for name, weights in saved.state_dict().items():
        assert torch.equal(loaded[name], weights), name
