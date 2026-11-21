"""
Tests for stopping a run at a gate and always saving the last model (change
10.16): the Gate class in the codebase's utils/gate.py, finish_run in
ac/train.py, and the way main uses both.

A gate watches the episodes a run finishes and passes when every condition
in algorithm.stop_when holds on average over the last `window` environment
steps. Each curriculum stage stops at its gate. Every run, with a gate or
not, ends by saving checkpoints/model_s<step>.pt and writing gate.json.

The tests need torch, hydra and the codebase (marlbase) installed. They are
skipped where those are missing, so the rest of the suite runs without them.
"""

import json

import numpy as np
import pytest
from omegaconf import OmegaConf
from test_codebase_critic import compose

torch = pytest.importorskip("torch")
train = pytest.importorskip("marlbase.ac.train")
gate_module = pytest.importorskip("marlbase.utils.gate")
Gate = gate_module.Gate

WIN = "heist/win"
CAUGHT = "heist/caught"

# The fake rollout below: 4 environments, 10 steps each, so every rollout
# uses 40 environment steps and finishes 4 episodes.
PARALLEL_ENVS = 4
ROLLOUT_LENGTH = 10
ROLLOUT_STEPS = PARALLEL_ENVS * ROLLOUT_LENGTH


def episodes(wins, caught=0.0, count=PARALLEL_ENVS):
    """
    Return `count` finished episodes' info dicts, `wins` of them wins.

    Parameters:
        wins: How many of the episodes are wins.
        caught: The heist/caught value of every episode.
        count: How many episodes.
    """
    return [
        {
            WIN: float(index < wins),
            CAUGHT: caught,
            "episode_returns": np.array([1.0, 1.0, 1.0]),
        }
        for index in range(count)
    ]


def win_gate(at_least=0.75, window=100, min_steps=0):
    """
    Return a gate with one condition: the win rate is at least `at_least`.
    """
    return Gate(window, min_steps, [{"metric": WIN, "at_least": at_least}])


# --- Gate: its settings -------------------------------------------------------


@pytest.mark.parametrize(
    "window, min_steps, conditions, match",
    [
        (0, 0, [{"metric": WIN, "at_least": 0.9}], "window"),
        (-5, 0, [{"metric": WIN, "at_least": 0.9}], "window"),
        (100, -1, [{"metric": WIN, "at_least": 0.9}], "min_steps"),
        (100, 0, [], "at least one condition"),
        (100, 0, [{"metric": WIN}], "exactly one"),
        (100, 0, [{"metric": WIN, "at_least": 0.9, "at_most": 1.0}], "exactly one"),
        (100, 0, [{"at_least": 0.9}], "metric"),
    ],
)
def test_bad_settings_raise(window, min_steps, conditions, match):
    """
    Test that a gate with a setting outside its range, no condition, or a
    condition without exactly one bound raises ValueError when it is built,
    before the run trains.
    """
    with pytest.raises(ValueError, match=match):
        Gate(window, min_steps, conditions)


def test_the_gate_reads_a_hydra_config():
    """
    Test that the gate builds from stop_when as Hydra passes it: a DictConfig
    whose conditions are a ListConfig, with numbers written as 1.0e+2.
    """
    stop_when = OmegaConf.create(
        {
            "window": 1.0e2,
            "min_steps": 0,
            "conditions": [
                {"metric": WIN, "at_least": 0.75},
                {"metric": CAUGHT, "at_most": 0.1},
            ],
        }
    )

    gate = Gate(stop_when.window, stop_when.min_steps, stop_when.conditions)

    assert gate.conditions == [(WIN, "at_least", 0.75), (CAUGHT, "at_most", 0.1)]
    assert gate.metrics == [WIN, CAUGHT]


# --- Gate.add and Gate.means --------------------------------------------------


def test_no_episodes_gives_no_means():
    """
    Test that means is None before any rollout, and after one that finished
    no episode.
    """
    gate = win_gate()
    assert gate.means(0) is None

    gate.add(40, [])

    assert gate.means(40) is None


def test_means_are_over_episodes_not_rollouts():
    """
    Test that the window's mean weighs every episode the same: 1 win in a
    rollout of 1 episode and 0 wins in a rollout of 3 give 1 / 4, not the
    1 / 2 that averaging the two rollouts' means would give.
    """
    gate = win_gate()
    gate.add(40, episodes(wins=1, count=1))
    gate.add(80, episodes(wins=0, count=3))

    assert gate.means(80) == {WIN: pytest.approx(0.25)}


def test_an_array_metric_is_summed_as_the_logger_does():
    """
    Test that a metric with one value per agent (episode_returns) is summed
    over the agents for each episode, as the codebase's logger does.
    """
    gate = Gate(100, 0, [{"metric": "episode_returns", "at_least": 0}])
    gate.add(40, episodes(wins=0))

    assert gate.means(40) == {"episode_returns": pytest.approx(3.0)}


def test_the_window_forgets_old_rollouts():
    """
    Test that only rollouts that ended inside the last `window` steps count:
    one that ended exactly `window` steps ago is forgotten.
    """
    gate = win_gate(window=80)
    gate.add(40, episodes(wins=0))
    gate.add(80, episodes(wins=4))
    gate.add(120, episodes(wins=4))

    # At step 119 the window is (39, 119], so the first rollout still counts.
    assert gate.means(119) == {WIN: pytest.approx(8 / 12)}
    # At step 120 it is (40, 120]: the rollout that ended at 40 is out.
    assert gate.means(120) == {WIN: pytest.approx(1.0)}
    assert len(gate.rollouts) == 2


def test_a_missing_metric_raises_and_names_it():
    """
    Test that an episode without a watched metric raises KeyError naming the
    metric, so a typo in the config stops the run on its first rollout.
    """
    gate = Gate(100, 0, [{"metric": "heist/wins", "at_least": 0.9}])

    with pytest.raises(KeyError, match="heist/wins"):
        gate.add(40, episodes(wins=4))


# --- Gate.passed --------------------------------------------------------------


def test_the_gate_passes_when_the_condition_holds():
    """
    Test that the gate passes once the window is full and its mean meets the
    bound, that meeting the bound exactly counts, and that the answer is a
    plain bool.
    """
    gate = win_gate(at_least=0.75, window=40)
    gate.add(40, episodes(wins=3))

    assert gate.passed(40) is True


def test_the_gate_fails_below_the_bound():
    """
    Test that a mean just under an at_least bound does not pass.
    """
    gate = win_gate(at_least=0.75, window=40)
    gate.add(40, episodes(wins=2))

    assert gate.passed(40) is False


def test_at_most_is_an_upper_bound():
    """
    Test an at_most condition: it holds at or below the bound and fails
    above it.
    """
    low = Gate(40, 0, [{"metric": CAUGHT, "at_most": 0.25}])
    low.add(40, episodes(wins=0, caught=0.25))
    high = Gate(40, 0, [{"metric": CAUGHT, "at_most": 0.25}])
    high.add(40, episodes(wins=0, caught=0.5))

    assert low.passed(40) is True
    assert high.passed(40) is False


def test_every_condition_must_hold():
    """
    Test that the gate needs all its conditions: a perfect win rate does not
    pass while the catch rate is over its bound.
    """
    conditions = [
        {"metric": WIN, "at_least": 0.75},
        {"metric": CAUGHT, "at_most": 0.1},
    ]
    gate = Gate(40, 0, conditions)
    gate.add(40, episodes(wins=4, caught=0.5))
    assert gate.passed(40) is False

    gate.add(80, episodes(wins=4, caught=0.0))
    assert gate.passed(80) is True


def test_the_gate_waits_for_min_steps():
    """
    Test that a gate whose conditions already hold does not pass before
    min_steps, and does at min_steps.
    """
    gate = win_gate(window=40, min_steps=120)
    for step in (40, 80, 120):
        gate.add(step, episodes(wins=4))
        assert gate.passed(step) is (step >= 120)


def test_the_gate_waits_for_a_full_window():
    """
    Test that the gate does not pass before `window` steps have run, however
    good the first rollouts are: its mean must cover a whole window.
    """
    gate = win_gate(window=100)
    gate.add(40, episodes(wins=4))
    gate.add(80, episodes(wins=4))
    assert gate.passed(80) is False

    gate.add(120, episodes(wins=4))
    assert gate.passed(120) is True


def test_the_gate_does_not_pass_on_an_empty_window():
    """
    Test that a window with no finished episode does not pass.
    """
    gate = win_gate(window=40)
    gate.add(40, [])

    assert gate.passed(40) is False


def test_old_wins_do_not_carry_a_gate():
    """
    Test that the gate follows the window: a run that was passing stops
    passing once losses fill the window.
    """
    gate = win_gate(at_least=0.75, window=40)
    gate.add(40, episodes(wins=4))
    assert gate.passed(40) is True

    gate.add(80, episodes(wins=0))
    assert gate.passed(80) is False


# --- finish_run ---------------------------------------------------------------


def tiny_model():
    """
    Return a small torch module standing in for the trained model.
    """
    torch.manual_seed(0)
    return torch.nn.Linear(2, 2)


def read_gate_file(folder):
    """
    Return gate.json from a run's folder, parsed.
    """
    return json.loads((folder / "gate.json").read_text(encoding="utf-8"))


def test_finish_run_saves_the_last_model(tmp_path, monkeypatch):
    """
    Test that finish_run saves the model's weights to
    checkpoints/model_s<step>.pt in the run's folder, the name eval.py looks
    for, and that the file loads back with the same weights.
    """
    monkeypatch.chdir(tmp_path)
    model = tiny_model()

    train.finish_run(model, 7400, None)

    saved = torch.load(tmp_path / "checkpoints" / "model_s7400.pt", weights_only=True)
    assert saved.keys() == model.state_dict().keys()
    for name, weights in model.state_dict().items():
        assert torch.equal(saved[name], weights)


def test_finish_run_without_a_gate_writes_null_results(tmp_path, monkeypatch):
    """
    Test gate.json for a run with no gate: the steps as an int (the loop's
    count can be a numpy number), passed and means null, and the checkpoint's
    path relative to the run's folder.
    """
    monkeypatch.chdir(tmp_path)

    train.finish_run(tiny_model(), np.int64(240), None)

    assert read_gate_file(tmp_path) == {
        "steps": 240,
        "passed": None,
        "means": None,
        "checkpoint": "checkpoints/model_s240.pt",
    }
    assert (tmp_path / "checkpoints" / "model_s240.pt").is_file()


@pytest.mark.parametrize("wins, passed", [(4, True), (1, False)])
def test_finish_run_records_the_gates_result(tmp_path, monkeypatch, wins, passed):
    """
    Test gate.json for a run with a gate: whether it passed, and the means it
    was judged on.
    """
    monkeypatch.chdir(tmp_path)
    gate = win_gate(at_least=0.75, window=40)
    gate.add(40, episodes(wins=wins))

    train.finish_run(tiny_model(), 40, gate)

    result = read_gate_file(tmp_path)
    assert result["passed"] is passed
    assert result["means"] == {WIN: pytest.approx(wins / 4)}
    assert result["steps"] == 40


def test_finish_run_keeps_an_existing_checkpoints_folder(tmp_path, monkeypatch):
    """
    Test that finish_run adds to a checkpoints folder that the run's
    save_interval already made, and keeps the earlier files.
    """
    monkeypatch.chdir(tmp_path)
    (tmp_path / "checkpoints").mkdir()
    (tmp_path / "checkpoints" / "model_s0.pt").write_bytes(b"earlier")

    train.finish_run(tiny_model(), 40, None)

    names = sorted(path.name for path in (tmp_path / "checkpoints").iterdir())
    assert names == ["model_s0.pt", "model_s40.pt"]


# --- main ---------------------------------------------------------------------


class FakeEnvs:
    """
    Stands in for the vector environment: main reads the number of parallel
    environments from it, resets it once and closes it.
    """

    single_observation_space = None
    single_action_space = None
    observation_space = [np.zeros((PARALLEL_ENVS, 1))]

    def __init__(self):
        self.closed = False

    def reset(self, **kwargs):
        return None, {}

    def close(self):
        self.closed = True


class FakeModel(torch.nn.Module):
    """
    Stands in for the model: it has weights to save and counts its updates.
    """

    n_agents = 3

    def __init__(self):
        super().__init__()
        self.layer = torch.nn.Linear(2, 2)
        self.update_steps = []

    def update(self, batch, step):
        self.update_steps.append(step)
        # An update's metrics have no heist/ keys: if main gave them to the
        # gate with the episodes, the gate would raise KeyError.
        return {"loss": 0.0}


class FakeLogger:
    """
    Stands in for the logger: main calls watch once and log_metrics at each
    eval_interval.
    """

    def watch(self, model):
        pass

    def log_metrics(self, metrics):
        pass


def run_main(monkeypatch, folder, wins_per_rollout, stop_when, total_steps=10_000):
    """
    Run train.main to its end in `folder`, with a stand-in model and a
    stand-in rollout that uses ROLLOUT_STEPS environment steps and finishes
    PARALLEL_ENVS episodes each time.

    Parameters:
        monkeypatch: pytest's monkeypatch.
        folder: The run's output folder (a tmp_path).
        wins_per_rollout: How many of each rollout's 4 episodes are wins, one
            entry per rollout. The last entry repeats.
        stop_when: The config's stop_when, a dict or None.
        total_steps: The run's step budget.

    Returns:
        (model, envs): The stand-in model, whose update_steps has one entry
        per rollout, and the stand-in environments.
    """
    monkeypatch.chdir(folder)
    model = FakeModel()
    rollouts = iter(wins_per_rollout)
    last = [wins_per_rollout[-1]]

    def fake_rollout(*arguments):
        last[0] = next(rollouts, last[0])
        return ROLLOUT_LENGTH, None, episodes(wins=last[0])

    monkeypatch.setattr(train, "_collect_trajectories", fake_rollout)
    monkeypatch.setattr(
        train.hydra.utils, "instantiate", lambda *arguments, **kwargs: model
    )
    cfg = {
        "model": {"device": "cpu"},
        "total_steps": total_steps,
        "eval_interval": 1_000_000,
        "save_interval": False,
        "video_interval": False,
        "use_proper_termination": False,
        "stop_when": stop_when,
    }
    envs = FakeEnvs()

    train.main(envs, None, FakeLogger(), 432, **cfg)
    return model, envs


def stop_at_all_wins(window=2 * ROLLOUT_STEPS, min_steps=0):
    """
    Return a stop_when that passes when every episode in the window is a win.
    """
    return {
        "window": window,
        "min_steps": min_steps,
        "conditions": [{"metric": WIN, "at_least": 1.0}],
    }


@pytest.mark.parametrize("algorithm", ["heist_ia2c", "heist_maa2c", "heist_mappo"])
def test_runs_have_no_gate_by_default(algorithm):
    """
    Test that every Heist algorithm config composes with stop_when null, from
    the codebase's default.yaml, so a run with no override trains to
    total_steps.
    """
    assert compose(algorithm).algorithm.stop_when is None


def test_a_run_stops_when_its_gate_passes(tmp_path, monkeypatch):
    """
    Test the card's done-when: a run stops by itself once its gate passes,
    with a checkpoint from its last step.

    Two losing rollouts, then winning ones, with a window of two rollouts:
    after rollout 4 (step 160) the window holds rollouts 3 and 4, all wins,
    so the run stops there, far short of its 10,000-step budget.
    """
    model, envs = run_main(
        monkeypatch, tmp_path, wins_per_rollout=[0, 0, 4], stop_when=stop_at_all_wins()
    )

    assert len(model.update_steps) == 4
    assert read_gate_file(tmp_path) == {
        "steps": 160,
        "passed": True,
        "means": {WIN: 1.0},
        "checkpoint": "checkpoints/model_s160.pt",
    }
    assert (tmp_path / "checkpoints" / "model_s160.pt").is_file()
    assert envs.closed


def test_a_run_that_never_passes_ends_at_total_steps(tmp_path, monkeypatch):
    """
    Test that a gate that never passes leaves the run to its budget: with
    total_steps 200 the loop runs while step < 201, so 6 rollouts and 240
    steps, as with no gate. The last model is still saved, and gate.json
    says the gate did not pass.
    """
    model, _ = run_main(
        monkeypatch,
        tmp_path,
        wins_per_rollout=[2],
        stop_when=stop_at_all_wins(),
        total_steps=200,
    )

    assert len(model.update_steps) == 6
    result = read_gate_file(tmp_path)
    assert result["steps"] == 240
    assert result["passed"] is False
    assert result["means"] == {WIN: 0.5}
    assert (tmp_path / "checkpoints" / "model_s240.pt").is_file()


def test_a_run_without_a_gate_still_saves_its_last_model(tmp_path, monkeypatch):
    """
    Test that with stop_when null the run trains to total_steps, even when
    every episode wins, then saves its last model and writes gate.json with
    passed and means null. save_interval is off, so this is the run's only
    checkpoint.
    """
    model, _ = run_main(
        monkeypatch, tmp_path, wins_per_rollout=[4], stop_when=None, total_steps=200
    )

    assert len(model.update_steps) == 6
    assert read_gate_file(tmp_path) == {
        "steps": 240,
        "passed": None,
        "means": None,
        "checkpoint": "checkpoints/model_s240.pt",
    }
    names = [path.name for path in (tmp_path / "checkpoints").iterdir()]
    assert names == ["model_s240.pt"]


def test_a_run_does_not_stop_before_min_steps(tmp_path, monkeypatch):
    """
    Test that a run that wins from its first rollout still trains until
    min_steps: with min_steps 200 it stops at step 200, after 5 rollouts.
    """
    model, _ = run_main(
        monkeypatch,
        tmp_path,
        wins_per_rollout=[4],
        stop_when=stop_at_all_wins(window=ROLLOUT_STEPS, min_steps=200),
    )

    assert len(model.update_steps) == 5
    assert read_gate_file(tmp_path)["steps"] == 200


def test_each_rollout_reaches_the_gate_once_with_its_end_step(tmp_path, monkeypatch):
    """
    Test that main gives the gate each rollout's episodes exactly once, with
    the step count after that rollout, and never the update's metrics.
    """
    added = []
    real_add = Gate.add

    def recording_add(self, step, rollout_episodes):
        added.append((step, len(rollout_episodes)))
        real_add(self, step, rollout_episodes)

    monkeypatch.setattr(Gate, "add", recording_add)

    run_main(
        monkeypatch, tmp_path, wins_per_rollout=[0, 0, 4], stop_when=stop_at_all_wins()
    )

    assert added == [(40, 4), (80, 4), (120, 4), (160, 4)]


def test_a_misspelled_metric_stops_the_run_at_once(tmp_path, monkeypatch):
    """
    Test that a stop_when metric the episodes don't have raises on the first
    rollout, before any more training.
    """
    stop_when = {
        "window": 80,
        "min_steps": 0,
        "conditions": [{"metric": "heist/mean_win", "at_least": 0.95}],
    }

    with pytest.raises(KeyError, match="heist/mean_win"):
        run_main(monkeypatch, tmp_path, wins_per_rollout=[4], stop_when=stop_when)


def test_bad_gate_settings_stop_the_run_before_training(tmp_path, monkeypatch):
    """
    Test that a stop_when outside its ranges raises when main builds the
    gate, before the first rollout.
    """
    stop_when = {"window": 0, "min_steps": 0, "conditions": []}

    with pytest.raises(ValueError, match="window"):
        run_main(monkeypatch, tmp_path, wins_per_rollout=[4], stop_when=stop_when)

    assert not (tmp_path / "gate.json").exists()
