"""
Tests for the evaluation script (heist_env/evaluate.py, roadmap step 1.7,
change 10.4).

Done when: one checkpoint and 7 map names give 3,500 rows, and the same seed
gives the same rows again. The real run is
test_one_checkpoint_and_seven_maps_give_3500_rows_twice. It plays 7,000
episodes (about 13 minutes, since an untrained policy plays most episodes to
T_max), so it runs only with HEIST_EVAL_DONE_WHEN=1 set. A fast version with a
stand-in policy, test_seven_maps_of_500_give_3500_rows_in_order, checks the
same count, order and seeds on every run. The rest cover the config file, the
run folder, the environment each map is played in (the spec's, with only the
run's ablation switch), the model, the rows and the CSV.

The tests need torch, hydra and the codebase (marlbase) installed. They are
skipped where those are missing, so the rest of the suite runs without them.
"""

import csv
import json
import os
from pathlib import Path

import numpy as np
import pytest
import yaml
from omegaconf import OmegaConf

torch = pytest.importorskip("torch")
pytest.importorskip("marlbase.ac.train")
wrappers = pytest.importorskip("marlbase.utils.wrappers")

from test_codebase_critic import build, compose  # noqa: E402

from heist_env import evaluate as ev  # noqa: E402
from heist_env.evaluate import EpisodeResult, EvalConfig, Run  # noqa: E402
from heist_env.metrics import OUTCOMES, PREFIX, flatten_metrics  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]

# The file's map list: the 6 evaluation maps (CLAUDE.md, "Evaluation maps"),
# then the baseline map.
SEVEN_MAPS = [
    "eval_no_alarms",
    "eval_one_alarm_avoidable",
    "eval_one_alarm_unavoidable",
    "eval_one_alarm_unavoidable_large",
    "eval_two_alarms_avoidable",
    "eval_two_alarms_unavoidable",
    "baseline",
]

# Every env key an ablation changes (CLAUDE.md, "Experiments and metrics"):
# no communication, full duplex, no alarm penalty (rewards.alarm_triggered)
# and single exit reward (step_cost, rewards, shaping_scale).
ABLATION_KEYS = [
    "no_communication",
    "full_duplex",
    "step_cost",
    "rewards",
    "shaping_scale",
]

# A curriculum stage's settings that the evaluation must ignore: every one
# differs from configs/env/heist.yaml.
STAGE_SETTINGS = {
    "map": "baseline",
    "guard": False,
    "guard_sight_radius": 0,
    "hall_alarm_cap": 1,
    "guard_patrol_move_probability": 0.25,
}

# The env block of configs/env/heist.yaml.
SPEC_ENV = yaml.safe_load(ev.ENV_CONFIG.read_text(encoding="utf-8"))

# A small config for tests that play real episodes.
SMALL = EvalConfig(
    maps=["baseline", "eval_no_alarms"],
    episodes=3,
    base_seed=11,
    ablation_keys=list(ABLATION_KEYS),
    device="cpu",
)

# One episode's info["metrics"], as HeistEnv._metrics gives it, for the row
# tests.
SAMPLE_METRICS = {
    "outcome": "win",
    "caught": False,
    "timeout": False,
    "steps_to_win": 57,
    "alarm_trips": 2,
    "messages_sent": [4, 3, 9],
    "messages_dropped": [1, 0, 1],
    "hold_lengths": [3, 5],
    "trip_count": 1,
    "shaping": 0.75,
    "stolen": True,
}


# --- Helpers ---------------------------------------------------------------------


# Marks a key write_config removes.
DELETE = object()


def write_config(path, **changes):
    """
    Write configs/eval/heist.yaml with some keys changed (a value of
    DELETE removes the key) to path, and return path.
    """
    data = yaml.safe_load(ev.DEFAULT_CONFIG.read_text(encoding="utf-8"))
    for key, value in changes.items():
        if value is DELETE:
            data.pop(key)
        else:
            data[key] = value
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def run_config(algorithm="heist_ia2c", seed=3, **env_changes):
    """
    A run's config.yaml as run.py would save it: the composed config for
    `+env=heist +algorithm=<algorithm>`, with the seed and env keys changed.
    """
    cfg = compose(algorithm)
    cfg.seed = seed
    for key, value in env_changes.items():
        OmegaConf.update(cfg, f"env.{key}", value, force_add=True)
    return cfg


@pytest.fixture
def heist_spaces(make_env):
    """
    Fixture for the observation and action spaces as the training loop sees
    them: one flat vector per agent.
    """
    env = wrappers.FlattenObservation(make_env())
    return env.observation_space, env.action_space


@pytest.fixture
def make_run(tmp_path, heist_spaces):
    """
    Fixture for a factory that writes a run folder the way a training run
    does: config.yaml, and checkpoints/model_s<step>.pt for each step, each a
    model whose weights differ (build seeds torch, so the weights are moved by
    a seeded random amount per step). Returns the folder.
    """

    def make(
        name="run",
        algorithm="heist_ia2c",
        seed=3,
        steps=(1000,),
        **env_changes,
    ):
        folder = tmp_path / name
        (folder / "checkpoints").mkdir(parents=True)
        OmegaConf.save(
            run_config(algorithm, seed, **env_changes), folder / "config.yaml"
        )
        for step in steps:
            network = build(heist_spaces, algorithm)
            torch.manual_seed(step)
            with torch.no_grad():
                for parameter in network.parameters():
                    parameter.add_(0.1 * torch.randn_like(parameter))
            torch.save(
                network.state_dict(), folder / "checkpoints" / f"model_s{step}.pt"
            )
        return folder

    return make


def wrapper_names(env):
    """
    The class names of every wrapper around env, outermost first, and the
    environment's own.
    """
    names = []
    while True:
        names.append(type(env).__name__)
        if not hasattr(env, "env"):
            return names
        env = env.env


def read_csv(path):
    """
    The CSV's header and its rows as dicts of strings.
    """
    with open(path, newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        return reader.fieldnames, list(reader)


# --- The config file -------------------------------------------------------------


def test_config_file_lists_the_six_evaluation_maps_then_baseline():
    """
    The file plays the 6 evaluation maps and the baseline map, 500 episodes
    each, from a whole-number base seed, on the CPU.
    """
    config = ev.load_eval_config()
    assert config.maps == SEVEN_MAPS
    assert config.episodes == 500
    assert isinstance(config.base_seed, int) and config.base_seed >= 0
    assert config.device == "cpu"


def test_config_file_lists_every_map_file():
    """
    Every map file in heist_env/maps/ is in the list, so a new evaluation map
    added there is not left out of the evaluation.
    """
    files = {path.stem for path in ev.MAPS_DIR.glob("*.txt")}
    assert set(ev.load_eval_config().maps) == files


def test_config_file_ablation_keys_cover_every_ablation_switch():
    """
    The file copies exactly the env keys the ablations change, and nothing a
    curriculum stage sets.
    """
    keys = ev.load_eval_config().ablation_keys
    assert sorted(keys) == sorted(ABLATION_KEYS)
    assert not set(keys) & set(STAGE_SETTINGS)


def test_config_accepts_a_dotted_ablation_key(tmp_path):
    """
    A dotted key names one key inside a block.
    """
    path = write_config(
        tmp_path / "eval.yaml", ablation_keys=["rewards.alarm_triggered"]
    )
    assert ev.load_eval_config(path).ablation_keys == ["rewards.alarm_triggered"]


@pytest.mark.parametrize(
    "changes",
    [
        {"maps": DELETE},
        {"device": DELETE},
        {"seeds": [1, 2]},
        {"maps": []},
        {"maps": "baseline"},
        {"maps": ["baseline", "baseline"]},
        {"maps": ["baseline", "eval_no_such_map"]},
        {"episodes": 0},
        {"episodes": -5},
        {"episodes": 2.5},
        {"episodes": True},
        {"episodes": "500"},
        {"base_seed": -1},
        {"base_seed": 1.5},
        {"base_seed": False},
        {"ablation_keys": ["no_such_key"]},
        {"ablation_keys": ["rewards.no_such_reward"]},
        {"ablation_keys": ["step_cost.too_deep"]},
        {"ablation_keys": "rewards"},
        {"device": 0},
    ],
    ids=lambda changes: ",".join(f"{k}={v!r}" for k, v in changes.items())[:60],
)
def test_config_refuses_a_bad_file(tmp_path, changes):
    """
    A missing or unknown key, an empty or repeated map list, a map with no
    file, a bad episode count or seed, an ablation key the env config does
    not have, or a non-string device raises ValueError.
    """
    path = write_config(tmp_path / "eval.yaml", **changes)
    with pytest.raises(ValueError):
        ev.load_eval_config(path)


# --- Dotted keys -----------------------------------------------------------------


def test_get_dotted_reads_top_level_and_nested_keys():
    """
    A plain key reads the top level, a dotted key reads inside a block.
    """
    config = {"step_cost": 0.001, "rewards": {"win": 1, "steal": 0.5}}
    assert ev._get_dotted(config, "step_cost") == 0.001
    assert ev._get_dotted(config, "rewards") == {"win": 1, "steal": 0.5}
    assert ev._get_dotted(config, "rewards.steal") == 0.5


@pytest.mark.parametrize("key", ["nope", "rewards.nope", "step_cost.too_deep"])
def test_get_dotted_raises_key_error_for_a_missing_key(key):
    """
    A missing part, or a part under a value that is not a block, raises
    KeyError.
    """
    with pytest.raises(KeyError):
        ev._get_dotted({"step_cost": 0.001, "rewards": {"win": 1}}, key)


def test_set_dotted_sets_one_key_in_place():
    """
    A dotted key changes only that key; a plain key replaces the value.
    """
    config = {"step_cost": 0.001, "rewards": {"win": 1, "steal": 0.5}}
    ev._set_dotted(config, "rewards.steal", 0)
    ev._set_dotted(config, "step_cost", 0)
    assert config == {"step_cost": 0, "rewards": {"win": 1, "steal": 0}}


def test_set_dotted_raises_for_a_missing_block():
    """
    A missing part before the last raises KeyError.
    """
    with pytest.raises(KeyError):
        ev._set_dotted({"rewards": {}}, "nope.win", 1)


# --- Checkpoints and run folders -------------------------------------------------


def touch_checkpoints(folder, steps):
    """
    Make empty checkpoint files for the given steps.
    """
    (folder / "checkpoints").mkdir(parents=True, exist_ok=True)
    for step in steps:
        (folder / "checkpoints" / f"model_s{step}.pt").touch()


def test_find_checkpoint_picks_the_largest_step_as_a_number(tmp_path):
    """
    The newest checkpoint is the largest step, compared as numbers:
    model_s10000 is newer than model_s9000 though it sorts first as text.
    """
    touch_checkpoints(tmp_path, [9000, 10000, 500])
    path, step = ev.find_checkpoint(tmp_path)
    assert step == 10000
    assert path == tmp_path / "checkpoints" / "model_s10000.pt"


def test_find_checkpoint_picks_a_given_step(tmp_path):
    """
    A given step picks that file, not the newest.
    """
    touch_checkpoints(tmp_path, [9000, 10000])
    path, step = ev.find_checkpoint(tmp_path, 9000)
    assert (path.name, step) == ("model_s9000.pt", 9000)


def test_find_checkpoint_raises_for_a_missing_step(tmp_path):
    """
    A step with no file raises FileNotFoundError.
    """
    touch_checkpoints(tmp_path, [9000])
    with pytest.raises(FileNotFoundError):
        ev.find_checkpoint(tmp_path, 8000)


def test_find_checkpoint_raises_with_no_checkpoints(tmp_path):
    """
    A folder with no checkpoints (or no checkpoints folder) raises
    FileNotFoundError.
    """
    with pytest.raises(FileNotFoundError):
        ev.find_checkpoint(tmp_path)
    (tmp_path / "checkpoints").mkdir()
    with pytest.raises(FileNotFoundError):
        ev.find_checkpoint(tmp_path)


def test_load_run_reads_the_folder(make_run):
    """
    load_run reads the algorithm and training seed from config.yaml and picks
    the newest checkpoint; a folder outside the repo is named by its absolute
    path.
    """
    folder = make_run(algorithm="heist_maa2c", seed=4, steps=(200, 3000))
    run = ev.load_run(folder)
    assert run.algorithm == "heist_maa2c"
    assert run.seed == 4
    assert run.checkpoint_step == 3000
    assert run.checkpoint == folder.resolve() / "checkpoints" / "model_s3000.pt"
    assert run.folder == folder.resolve()
    assert run.name == folder.resolve().as_posix()
    assert ev.load_run(folder, 200).checkpoint_step == 200


def test_load_run_names_a_folder_in_the_repo_relative_to_it(make_run, monkeypatch):
    """
    A run folder inside the repo is named relative to the repo root, with
    forward slashes, so the CSV reads the same on every machine.
    """
    folder = make_run(name="seed1/8_full")
    monkeypatch.setattr(ev, "REPO_ROOT", folder.resolve().parents[1])
    assert ev.load_run(folder).name == "seed1/8_full"


def test_load_run_raises_without_config(tmp_path):
    """
    A folder with no config.yaml is not a run folder.
    """
    touch_checkpoints(tmp_path, [100])
    with pytest.raises(FileNotFoundError):
        ev.load_run(tmp_path)


def test_load_run_refuses_a_non_actor_critic_run(make_run):
    """
    QMIX's checkpoints are a different model, so its runs are refused.
    """
    folder = make_run()
    config = OmegaConf.load(folder / "config.yaml")
    config.algorithm._target_ = "dqn.train.main"
    OmegaConf.save(config, folder / "config.yaml")
    with pytest.raises(ValueError):
        ev.load_run(folder)


# --- The environment for each map ------------------------------------------------


def stage_env(**changes):
    """
    A run's env block as the last stage of a curriculum saved it: the spec's
    with STAGE_SETTINGS and the given changes.
    """
    return run_config(**STAGE_SETTINGS, **changes).env


def test_eval_env_config_is_the_spec_not_the_run():
    """
    Every curriculum stage setting in the run's config is ignored: the map's
    environment is configs/env/heist.yaml with only the map changed and the
    metrics wrapper taken out.
    """
    config = ev.eval_env_config(stage_env(), ABLATION_KEYS, "eval_no_alarms")
    expected = dict(SPEC_ENV, map="eval_no_alarms", wrappers=["FlattenObservation"])
    for key, value in expected.items():
        assert config[key] == value, key


def test_eval_env_config_has_the_codebase_keys():
    """
    The codebase's own env keys are there for make_env, with the values a
    training run uses, and nothing Hydra-only (_target_) or for parallel
    training (parallel_envs).
    """
    config = ev.eval_env_config(stage_env(), ABLATION_KEYS, "baseline")
    assert config["clear_info"] is False
    assert config["observe_id"] is False
    assert config["standardise_rewards"] is False
    assert config["time_limit_wrapper"] is False
    assert config["pass_gamma"] is True
    assert config["time_limit"] == 432
    assert "_target_" not in config
    assert "parallel_envs" not in config


def test_eval_env_config_copies_the_run_ablation_switch():
    """
    Each ablation key takes the run's value: the no-communication and
    full-duplex switches, and the single-exit-reward ablation's step cost,
    rewards and shaping scale.
    """
    rewards = {
        "win": 1,
        "caught": 0,
        "timeout": 0,
        "early_exit": 0,
        "safe_exit": 0,
        "alarm_triggered": 0,
        "steal": 0,
    }
    run_env = stage_env(
        no_communication=True,
        full_duplex=True,
        step_cost=0,
        rewards=rewards,
        shaping_scale=0,
    )
    config = ev.eval_env_config(run_env, ABLATION_KEYS, "baseline")
    assert config["no_communication"] is True
    assert config["full_duplex"] is True
    assert config["step_cost"] == 0
    assert config["rewards"] == rewards
    assert config["shaping_scale"] == 0
    # The stage's settings are still ignored.
    assert config["guard"] is True


def test_eval_env_config_copies_only_the_dotted_key():
    """
    A dotted ablation key copies that one reward and leaves the rest of the
    block as the spec's.
    """
    run_env = stage_env(**{"rewards.alarm_triggered": 0, "rewards.steal": 0})
    config = ev.eval_env_config(run_env, ["rewards.alarm_triggered"], "baseline")
    assert config["rewards"] == dict(SPEC_ENV["rewards"], alarm_triggered=0)


def test_eval_env_config_returns_plain_values():
    """
    A DictConfig run env block gives plain dicts and lists, which gym.make
    and the CSV columns can use as they are.
    """
    config = ev.eval_env_config(stage_env(), ABLATION_KEYS, "baseline")
    assert type(config) is dict
    assert type(config["rewards"]) is dict
    assert type(config["wrappers"]) is list


def test_eval_env_config_changes_nothing_outside():
    """
    Changing a returned config changes neither the run's env block nor a
    later call's config.
    """
    run_env = stage_env()
    before = OmegaConf.to_container(run_env)
    first = ev.eval_env_config(run_env, ABLATION_KEYS, "baseline")
    first["rewards"]["win"] = 99
    first["wrappers"].append("Extra")
    second = ev.eval_env_config(run_env, ABLATION_KEYS, "baseline")
    assert second["rewards"] == SPEC_ENV["rewards"]
    assert second["wrappers"] == ["FlattenObservation"]
    assert OmegaConf.to_container(run_env) == before


def test_eval_env_config_raises_for_a_run_without_an_ablation_key():
    """
    A run trained before an ablation key existed has no value for it, which
    is an error rather than a silent spec default.
    """
    run_env = OmegaConf.to_container(stage_env())
    del run_env["full_duplex"]
    with pytest.raises(ValueError):
        ev.eval_env_config(run_env, ABLATION_KEYS, "baseline")


def test_make_eval_env_has_no_metrics_wrapper():
    """
    The environment is wrapped as for training (FlattenObservation, the
    codebase's episode statistics) but without HeistMetrics.
    """
    env = ev.make_eval_env(
        ev.eval_env_config(stage_env(), ABLATION_KEYS, "baseline"), 0.9
    )
    names = wrapper_names(env)
    assert "FlattenObservation" in names
    assert "HeistMetrics" not in names
    assert names[-1] == "HeistEnv"
    env.close()


def test_make_eval_env_uses_the_map_and_the_gamma():
    """
    The environment plays the given map, with the run's discount for reward
    shaping (pass_gamma), and with the run's ablation switch.
    """
    run_env = stage_env(no_communication=True)
    env = ev.make_eval_env(
        ev.eval_env_config(run_env, ABLATION_KEYS, "eval_two_alarms_avoidable"), 0.9
    )
    assert env.unwrapped.map == "eval_two_alarms_avoidable"
    assert env.unwrapped.gamma == 0.9
    assert env.unwrapped.no_communication is True
    assert env.unwrapped.guard_on is True
    env.close()


def test_make_eval_env_last_step_keeps_the_whole_metrics():
    """
    Without HeistMetrics, the last step's info["metrics"] is the
    environment's own dict, hold list included, and the observations are
    flat vectors.
    """
    env = ev.make_eval_env(
        ev.eval_env_config(stage_env(), ABLATION_KEYS, "baseline"), 0.999
    )
    rng = np.random.default_rng(0)
    obss, info = env.reset(seed=0)
    assert all(np.ndim(o) == 1 for o in obss)
    done = False
    while not done:
        actions = [rng.choice(np.flatnonzero(mask)) for mask in info["action_mask"]]
        obss, _, terminated, truncated, info = env.step(actions)
        done = terminated or truncated
    assert isinstance(info["metrics"], dict)
    assert isinstance(info["metrics"]["hold_lengths"], list)
    assert info["metrics"]["outcome"] in OUTCOMES
    env.close()


# --- The model -------------------------------------------------------------------


@pytest.fixture
def eval_env():
    """
    Fixture for the baseline map's evaluation environment, with the spec's
    config and the algorithm config's discount.
    """
    env = ev.make_eval_env(
        ev.eval_env_config(stage_env(), ABLATION_KEYS, "baseline"), 0.999
    )
    yield env
    env.close()


@pytest.mark.parametrize("algorithm", ["heist_ia2c", "heist_maa2c"])
def test_build_model_loads_the_checkpoint(make_run, eval_env, algorithm):
    """
    The model has the checkpoint's weights, on the CPU, for both algorithms
    (MAA2C's critics read the true state, so their size comes from info).
    """
    run = ev.load_run(make_run(algorithm=algorithm))
    model = ev.build_model(run, eval_env, "cpu")
    saved = torch.load(run.checkpoint, weights_only=True)
    loaded = model.state_dict()
    assert loaded.keys() == saved.keys()
    for key in saved:
        assert torch.equal(loaded[key], saved[key]), key
        assert loaded[key].device.type == "cpu"
    assert not model.training


def test_build_model_leaves_the_run_config_alone(make_run, eval_env):
    """
    The device and the target are changed on a copy: the run's config still
    says "cuda" and ac.model.A2CNetwork.
    """
    run = ev.load_run(make_run())
    ev.build_model(run, eval_env, "cpu")
    assert run.config.algorithm.model.device == "cuda"
    assert run.config.algorithm.model._target_ == "ac.model.A2CNetwork"


def test_build_model_refuses_a_checkpoint_that_does_not_fit(make_run, eval_env):
    """
    An IA2C checkpoint does not fit an MAA2C model (its critics are smaller),
    which raises rather than playing a model that was only partly loaded.
    """
    folder = make_run(algorithm="heist_maa2c")
    ia2c = make_run(name="ia2c", algorithm="heist_ia2c")
    (folder / "checkpoints" / "model_s1000.pt").write_bytes(
        (ia2c / "checkpoints" / "model_s1000.pt").read_bytes()
    )
    with pytest.raises(RuntimeError):
        ev.build_model(ev.load_run(folder), eval_env, "cpu")


# --- Playing an episode ----------------------------------------------------------


@pytest.fixture
def model(make_run, eval_env):
    """
    Fixture for an IA2C model with a checkpoint's weights.
    """
    return ev.build_model(ev.load_run(make_run()), eval_env, "cpu")


def test_play_episode_gives_the_return_steps_and_metrics(eval_env, model):
    """
    An episode gives a float return, at least one step, and the environment's
    metrics dict.
    """
    result = ev.play_episode(eval_env, model, 5, "cpu")
    assert isinstance(result, EpisodeResult)
    assert isinstance(result.episode_return, float)
    assert result.steps >= 1
    assert result.metrics["outcome"] in OUTCOMES
    assert isinstance(result.metrics["hold_lengths"], list)


def test_play_episode_return_is_the_summed_reward(eval_env, model, monkeypatch):
    """
    The return is agent 0's rewards summed over every step, and steps counts
    the env.step calls.
    """
    rewards = []
    step = eval_env.step

    def spy(actions):
        result = step(actions)
        rewards.append(result[1][0])
        return result

    monkeypatch.setattr(eval_env, "step", spy)
    result = ev.play_episode(eval_env, model, 5, "cpu")
    assert result.steps == len(rewards)
    assert result.episode_return == pytest.approx(float(np.sum(rewards)))


def test_play_episode_same_seed_same_episode(eval_env, model):
    """
    The same seed plays the same episode, even after other episodes and with
    the global random state changed in between.
    """
    first = ev.play_episode(eval_env, model, 5, "cpu")
    ev.play_episode(eval_env, model, 6, "cpu")
    torch.manual_seed(1234)
    np.random.seed(1234)
    again = ev.play_episode(eval_env, model, 5, "cpu")
    assert again == first


def test_play_episode_resets_with_the_seed(eval_env, model, monkeypatch):
    """
    The episode's reset uses its seed, so every run meets the same guard
    start in episode i.
    """
    seeds = []
    reset = eval_env.reset

    def spy(*, seed=None, options=None):
        seeds.append(seed)
        return reset(seed=seed, options=options)

    monkeypatch.setattr(eval_env, "reset", spy)
    ev.play_episode(eval_env, model, 42, "cpu")
    assert seeds == [42]


def test_play_episode_acts_with_the_policy_and_the_masks(eval_env, model, monkeypatch):
    """
    Each step's actions come from model.act (which samples, as in training),
    given the current step's masks, one per agent, padded to 12.
    """
    masks = []
    act = model.act

    def spy(obss, hiddens, action_mask=None):
        masks.append(action_mask)
        assert [o.shape[0] for o in obss] == [1, 1, 1]
        return act(obss, hiddens, action_mask)

    monkeypatch.setattr(model, "act", spy)
    result = ev.play_episode(eval_env, model, 5, "cpu")
    assert len(masks) == result.steps
    assert all(tuple(mask.shape) == (3, 12) for mask in masks)


# --- Rows ------------------------------------------------------------------------


def sample_run():
    """
    A Run for the row tests; nothing is read from disk.
    """
    return Run(
        name="outputs/curriculum/x/heist_maa2c/seed2/8_full",
        folder=Path("/nowhere"),
        config=OmegaConf.create({}),
        algorithm="heist_maa2c",
        seed=2,
        checkpoint=Path("/nowhere/checkpoints/model_s90000.pt"),
        checkpoint_step=90000,
    )


def test_metric_columns_are_flatten_metrics_keys():
    """
    METRIC_COLUMNS is flatten_metrics' keys without the prefix, in its
    order, so the CSV has every training-log metric.
    """
    keys = [key[len(PREFIX) :] for key in flatten_metrics(SAMPLE_METRICS)]
    assert list(ev.METRIC_COLUMNS) == keys


def test_episode_row_holds_every_column():
    """
    A row has exactly COLUMNS, in order, with the run's and the episode's
    values, every flattened metric and the hold list as JSON.
    """
    result = EpisodeResult(episode_return=1.25, steps=57, metrics=SAMPLE_METRICS)
    row = ev.episode_row(sample_run(), "eval_no_alarms", 7, 18, result)
    assert list(row) == list(ev.COLUMNS)
    assert row["run"] == "outputs/curriculum/x/heist_maa2c/seed2/8_full"
    assert row["algorithm"] == "heist_maa2c"
    assert row["seed"] == 2
    assert row["checkpoint_step"] == 90000
    assert row["map"] == "eval_no_alarms"
    assert row["episode"] == 7
    assert row["episode_seed"] == 18
    assert row["return"] == 1.25
    assert row["steps"] == 57
    assert row["outcome"] == "win"
    for key, value in flatten_metrics(SAMPLE_METRICS).items():
        assert row[key[len(PREFIX) :]] == value
    assert json.loads(row["hold_lengths"]) == [3, 5]


def test_episode_row_with_no_hold_and_a_loss():
    """
    No hold gives "[]", and a loss gives win 0 and win_steps 0.
    """
    metrics = dict(
        SAMPLE_METRICS,
        outcome="caught",
        caught=True,
        steps_to_win=None,
        hold_lengths=[],
    )
    result = EpisodeResult(episode_return=-1.1, steps=12, metrics=metrics)
    row = ev.episode_row(sample_run(), "baseline", 0, 0, result)
    assert row["hold_lengths"] == "[]"
    assert (row["win"], row["caught"], row["win_steps"]) == (0.0, 1.0, 0.0)
    assert row["holds"] == 0.0


# --- Evaluating a run ------------------------------------------------------------


@pytest.fixture
def fake_policy(monkeypatch):
    """
    Fixture that swaps the model and the episode for stand-ins, so a run's
    whole evaluation takes no play time: build_model returns a marker and
    play_episode records each call's map, seed and environment settings and
    returns a result made from the seed. Returns the list of calls.
    """
    calls = []
    built = []

    def build_model(run, env, device):
        built.append(device)
        return "model"

    def play_episode(env, model, seed, device):
        env = env.unwrapped
        calls.append(
            {
                "map": env.map,
                "seed": seed,
                "guard": env.guard_on,
                "no_communication": env.no_communication,
            }
        )
        metrics = dict(SAMPLE_METRICS, hold_lengths=[seed % 4])
        if seed % 2:
            metrics.update(outcome="caught", caught=True, steps_to_win=None)
        return EpisodeResult(episode_return=seed / 10, steps=seed + 1, metrics=metrics)

    monkeypatch.setattr(ev, "build_model", build_model)
    monkeypatch.setattr(ev, "play_episode", play_episode)
    return calls, built


def test_seven_maps_of_500_give_3500_rows_in_order(make_run, fake_policy):
    """
    The done-when count with a stand-in policy: 7 maps of 500 episodes give
    3,500 rows, map by map in the config's order, episode i with seed
    base_seed + i on every map, and the model built once.
    """
    calls, built = fake_policy
    run = ev.load_run(make_run())
    config = EvalConfig(SEVEN_MAPS, 500, 1000, list(ABLATION_KEYS), "cpu")
    rows = ev.evaluate_run(run, config, out=lambda line: None)
    assert len(rows) == 3500
    assert built == ["cpu"]
    for index, row in enumerate(rows):
        map_name = SEVEN_MAPS[index // 500]
        episode = index % 500
        assert (row["map"], row["episode"], row["episode_seed"]) == (
            map_name,
            episode,
            1000 + episode,
        )
        assert calls[index]["map"] == map_name
        assert calls[index]["seed"] == 1000 + episode


def test_evaluate_run_plays_the_spec_with_the_run_ablation(make_run, fake_policy):
    """
    A run whose last stage had the guard off still plays with the guard, and
    a no-communication run plays with no communication.
    """
    calls, _ = fake_policy
    run = ev.load_run(make_run(guard=False, no_communication=True))
    ev.evaluate_run(run, SMALL, out=lambda line: None)
    assert all(call["guard"] is True for call in calls)
    assert all(call["no_communication"] is True for call in calls)


def test_evaluate_run_prints_one_line_per_map(make_run, fake_policy):
    """
    One progress line per map, with the run, the step, the map and its win
    rate to 3 decimals (the stand-in wins on even seeds only: 1 of seeds 11,
    12, 13).
    """
    lines = []
    run = ev.load_run(make_run(steps=(777,)))
    ev.evaluate_run(run, SMALL, out=lines.append)
    assert len(lines) == 2
    for line, map_name in zip(lines, SMALL.maps):
        assert run.name in line
        assert "777" in line
        assert map_name in line
        assert "win rate 0.333 over 3 episodes" in line


def test_evaluate_run_real_episodes_repeat(make_run):
    """
    Real play: the same run and config give the same rows twice, and each
    row is the episode play_episode gives for its seed.
    """
    run = ev.load_run(make_run())
    first = ev.evaluate_run(run, SMALL, out=lambda line: None)
    second = ev.evaluate_run(run, SMALL, out=lambda line: None)
    assert len(first) == 6
    assert first == second


def test_evaluate_run_does_not_depend_on_the_map_order(make_run):
    """
    Episode i on a map is the same whichever maps were played before it,
    because each episode seeds itself.
    """
    run = ev.load_run(make_run())
    both = ev.evaluate_run(run, SMALL, out=lambda line: None)
    alone = ev.evaluate_run(
        run,
        EvalConfig(["eval_no_alarms"], 3, 11, list(ABLATION_KEYS), "cpu"),
        out=lambda line: None,
    )
    assert both[3:] == alone


# --- The CSV ---------------------------------------------------------------------


def test_write_rows_writes_the_header_and_the_rows(tmp_path):
    """
    A new file gets the COLUMNS header and one line per row, in a folder made
    for it.
    """
    result = EpisodeResult(episode_return=1.25, steps=57, metrics=SAMPLE_METRICS)
    rows = [ev.episode_row(sample_run(), "baseline", i, i, result) for i in range(3)]
    path = tmp_path / "new" / "episodes.csv"
    ev.write_rows(path, rows, append=False)
    header, read = read_csv(path)
    assert header == list(ev.COLUMNS)
    assert [row["episode"] for row in read] == ["0", "1", "2"]
    assert json.loads(read[0]["hold_lengths"]) == [3, 5]


def test_write_rows_appends_without_a_header_and_replaces_otherwise(tmp_path):
    """
    append=True adds rows under the old ones with no second header;
    append=False starts the file again.
    """
    result = EpisodeResult(episode_return=0.0, steps=1, metrics=SAMPLE_METRICS)
    rows = [ev.episode_row(sample_run(), "baseline", i, i, result) for i in range(2)]
    path = tmp_path / "episodes.csv"
    ev.write_rows(path, rows, append=False)
    ev.write_rows(path, rows, append=True)
    _, read = read_csv(path)
    assert len(read) == 4
    assert path.read_text(encoding="utf-8").count("run,algorithm") == 1
    ev.write_rows(path, rows[:1], append=False)
    assert len(read_csv(path)[1]) == 1


# --- The command line ------------------------------------------------------------


def test_main_writes_one_csv_for_several_runs(make_run, tmp_path):
    """
    Two runs on two maps of 2 episodes give 8 rows under one header, the
    first run's rows first.
    """
    first = make_run(name="a", seed=1)
    second = make_run(name="b", seed=2, algorithm="heist_maa2c")
    out = tmp_path / "out" / "episodes.csv"
    argv = [str(first), str(second), "--maps", "baseline", "eval_no_alarms"]
    assert ev.main(argv + ["--episodes", "2", "--out", str(out)]) == 0
    header, rows = read_csv(out)
    assert header == list(ev.COLUMNS)
    assert len(rows) == 8
    assert [row["seed"] for row in rows] == ["1"] * 4 + ["2"] * 4
    assert [row["algorithm"] for row in rows[4:]] == ["heist_maa2c"] * 4


def test_main_same_seed_same_file(make_run, tmp_path):
    """
    Running the same command twice gives the same file, byte for byte.
    """
    folder = make_run()
    argv = [str(folder), "--maps", "eval_one_alarm_unavoidable", "--episodes", "3"]
    ev.main(argv + ["--out", str(tmp_path / "one.csv")])
    ev.main(argv + ["--out", str(tmp_path / "two.csv")])
    assert (tmp_path / "one.csv").read_bytes() == (tmp_path / "two.csv").read_bytes()


def test_main_picks_the_given_step(make_run, tmp_path):
    """
    --step evaluates that checkpoint rather than the newest.
    """
    folder = make_run(steps=(100, 200))
    out = tmp_path / "episodes.csv"
    ev.main(
        [
            str(folder),
            "--maps",
            "baseline",
            "--episodes",
            "1",
            "--step",
            "100",
            "--out",
            str(out),
        ]
    )
    assert read_csv(out)[1][0]["checkpoint_step"] == "100"


@pytest.mark.parametrize(
    "extra",
    [
        ["--maps", "eval_no_such_map"],
        ["--maps", "baseline", "baseline"],
        ["--episodes", "0"],
    ],
)
def test_main_checks_command_line_overrides(make_run, tmp_path, extra):
    """
    --maps and --episodes are checked like the file's values.
    """
    folder = make_run()
    with pytest.raises(ValueError):
        ev.main([str(folder), "--out", str(tmp_path / "x.csv")] + extra)


def test_main_checks_every_run_before_playing(make_run, tmp_path, monkeypatch):
    """
    A bad last run folder fails before any episode is played or any CSV is
    written, so a typo does not cost hours of play.
    """
    played = []
    monkeypatch.setattr(ev, "play_episode", lambda *args: played.append(args))
    good = make_run()
    out = tmp_path / "episodes.csv"
    with pytest.raises(FileNotFoundError):
        ev.main([str(good), str(tmp_path / "no_such_run"), "--out", str(out)])
    assert played == []
    assert not out.exists()


@pytest.mark.slow
@pytest.mark.skipif(
    not os.environ.get("HEIST_EVAL_DONE_WHEN"),
    reason="7,000 real episodes (about 13 minutes): set HEIST_EVAL_DONE_WHEN=1",
)
def test_one_checkpoint_and_seven_maps_give_3500_rows_twice(make_run, tmp_path):
    """
    The card's done-when: one checkpoint and 7 map names give 3,500 rows,
    and the same seed gives the same rows again.
    """
    folder = make_run()
    argv = [str(folder), "--maps", *SEVEN_MAPS, "--episodes", "500"]
    ev.main(argv + ["--out", str(tmp_path / "one.csv")])
    header, rows = read_csv(tmp_path / "one.csv")
    assert header == list(ev.COLUMNS)
    assert len(rows) == 3500
    assert [row["map"] for row in rows[::500]] == SEVEN_MAPS
    ev.main(argv + ["--out", str(tmp_path / "two.csv")])
    assert (tmp_path / "one.csv").read_bytes() == (tmp_path / "two.csv").read_bytes()
