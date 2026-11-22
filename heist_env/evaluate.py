"""
The evaluation script (roadmap step 1.7, change 10.4): play one run's
checkpoint on every map of configs/eval/heist.yaml, and write one row per
episode to one CSV (--out) and one row of metrics per map to another
(--summary).

For each map it builds the environment from configs/env/heist.yaml, with the
map set and the run's own ablation switch (the config's ablation_keys, copied
from the run's config.yaml), loads the checkpoint into a model built from the
run's algorithm config, and plays the episodes without the HeistMetrics
wrapper, so each episode's info["metrics"] arrives whole, hold list included.
Episode i on a map is reset with seed base_seed + i, and the policy's action
sampling is seeded with the same number: every run meets the same guard
starts, and the same checkpoint gives the same rows again.

Run it from the repo root:

    python -m heist_env.evaluate outputs/curriculum/<name>/heist_maa2c/seed1/8_full
    python -m heist_env.evaluate <run> [<run> ...] --out outputs/eval/episodes.csv
    python -m heist_env.evaluate <run> --maps baseline --episodes 20 --step 3000000

Without --out and --summary, each run's CSVs go in its own folder,
<run>/eval/s<step>/episodes.csv and maps.csv (run_outputs), so evaluating
another run or checkpoint never replaces an earlier result. With both, every
run's rows go into those two files, which are replaced.

Actions are sampled from the policy, as in training, not taken greedily.

A run is a folder one training run wrote (its hydra.run.dir): config.yaml and
checkpoints/model_s<step>.pt. For a curriculum seed, that is a stage folder
from its manifest.json; the last stage's folder holds the final model, and an
earlier stage's folder shows what the curriculum had learned by then.

Each row is one episode (COLUMNS): which run, algorithm, training seed and
checkpoint step; the map, the episode's index and seed; the return (agent 0's
summed rewards, the same for every agent), the steps it lasted and its outcome;
every metric flatten_metrics gives, without the "heist/" prefix; and the hold
list as JSON. Any metric can be split by any other.

Each summary row is one run, checkpoint and map (SUMMARY_COLUMNS, from
summarize_rows): the mean of every episode column (mean_win is the win rate)
and the ratios heist_env/metrics.py describes (steps to win, drop rates, mean
hold length, unshaped return). The 6 evaluation maps give 6 rows per
checkpoint; the primary result is the mean of mean_win over the 5 seeds.

Only actor-critic runs (IA2C, MAA2C, IPPO, MAPPO: ac/train.py) can be
evaluated. QMIX's checkpoints are a different model.
"""

import argparse
import copy
import csv
import dataclasses
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import gymnasium as gym
import hydra
import numpy as np
import torch
import yaml
from marlbase.ac.train import load_checkpoint, state_space_from_info
from marlbase.utils.envs import make_env
from omegaconf import DictConfig, OmegaConf

from heist_env.metrics import PREFIX, flatten_metrics

REPO_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_CONFIG = REPO_ROOT / "configs" / "eval" / "heist.yaml"
ENV_CONFIG = REPO_ROOT / "configs" / "env" / "heist.yaml"

# The codebase's own env defaults (clear_info, observe_id, ...), which
# configs/env/heist.yaml merges into for a training run. make_env needs them.
CODEBASE_DEFAULTS = REPO_ROOT / "codebase" / "marlbase" / "configs" / "default.yaml"

# The map files, one per map name.
MAPS_DIR = REPO_ROOT / "heist_env" / "maps"

# Without --out and --summary, each run's CSVs go in its own folder, one
# folder per checkpoint: <run>/eval/s<step>/episodes.csv and maps.csv
# (run_outputs). A second evaluation of another run or checkpoint then never
# replaces the first.
EVAL_FOLDER = "eval"
EPISODES_NAME = "episodes.csv"
SUMMARY_NAME = "maps.csv"

# The wrapper the training config adds to flatten info["metrics"]. Evaluation
# leaves it out, so the last step's info["metrics"] keeps the hold list.
METRICS_WRAPPER = "heist_env.metrics:HeistMetrics"

# The keys configs/eval/heist.yaml must hold, and nothing else.
CONFIG_KEYS = {"maps", "episodes", "base_seed", "ablation_keys", "device"}

# The training loop's target for every actor-critic algorithm. Anything else
# (QMIX's dqn.train.main) is refused.
AC_TARGET = "ac.train.main"

# The codebase's modules are importable as marlbase.*, not as the bare ac.*
# that a run's config.yaml names (run.py runs from inside codebase/marlbase).
MARLBASE_PREFIX = "marlbase."

# One row's columns, in order.
RUN_COLUMNS = (
    "run",  # the run folder, relative to the repo root where it can be
    "algorithm",  # the run's algorithm.name
    "seed",  # the run's training seed
    "checkpoint_step",  # the step in the checkpoint's file name
    "map",
    "episode",  # 0 to episodes - 1, per map
    "episode_seed",  # base_seed + episode
    "return",  # agent 0's rewards summed over the episode
    "steps",  # env.step calls the episode took
    "outcome",  # "win", "caught", "timeout" or "early_exit"
)
# flatten_metrics' keys, in its order, without PREFIX.
METRIC_COLUMNS = (
    "win",
    "caught",
    "timeout",
    "early_exit",
    "win_steps",
    "alarm_trips",
    "trip_count",
    "thief_sent",
    "thief_dropped",
    "hacker_sent",
    "hacker_dropped",
    "communicator_sent",
    "communicator_dropped",
    "holds",
    "hold_steps",
    "shaping",
    "steal",
)
COLUMNS = RUN_COLUMNS + METRIC_COLUMNS + ("hold_lengths",)

# One summary row's columns, in order: one row per run, checkpoint and map
# (summarize_rows). mean_<column> is the mean of that episode column over the
# map's episodes, so mean_win is the win rate. The last six are the ratios
# heist_env/metrics.py describes, empty when the denominator is 0 (no win, no
# message sent, no hold).
SUMMARY_COLUMNS = (
    ("run", "algorithm", "seed", "checkpoint_step", "map", "episodes")
    + tuple(f"mean_{name}" for name in ("return", "steps") + METRIC_COLUMNS)
    + (
        "unshaped_return",  # mean_return - mean_shaping
        "steps_to_win",  # mean_win_steps / mean_win
        "thief_drop_rate",  # mean_thief_dropped / mean_thief_sent
        "hacker_drop_rate",
        "communicator_drop_rate",
        "mean_hold_length",  # mean_hold_steps / mean_holds
    )
)


@dataclass(frozen=True)
class EvalConfig:
    """
    configs/eval/heist.yaml.

    Attributes:
        maps: Map names (files in heist_env/maps/ without ".txt"), in the
            order they are played. At least one, none twice.
        episodes: Episodes per map, 1 or more.
        base_seed: Episode i is seeded with base_seed + i. 0 or more.
        ablation_keys: Env keys copied from the run's config, each a key of
            configs/env/heist.yaml, dotted for a key inside a block
            ("rewards.alarm_triggered").
        device: Where the model runs ("cpu" or "cuda").
    """

    maps: list[str]
    episodes: int
    base_seed: int
    ablation_keys: list[str]
    device: str


@dataclass(frozen=True)
class Run:
    """
    One run folder, with the checkpoint to evaluate.

    Attributes:
        name: The folder, relative to the repo root with forward slashes when
            it is inside the repo, otherwise its absolute path.
        folder: The folder's absolute path.
        config: The run's config.yaml (the whole Hydra config: seed,
            algorithm, env).
        algorithm: config.algorithm.name.
        seed: config.seed.
        checkpoint: The checkpoint file's absolute path.
        checkpoint_step: The step in its name (model_s<step>.pt).
    """

    name: str
    folder: Path
    config: DictConfig
    algorithm: str
    seed: int
    checkpoint: Path
    checkpoint_step: int


@dataclass(frozen=True)
class EpisodeResult:
    """
    What one played episode gave.

    Attributes:
        episode_return: Agent 0's rewards summed over the episode.
        steps: How many env.step calls it took.
        metrics: The last step's info["metrics"] (HeistEnv._metrics).
    """

    episode_return: float
    steps: int
    metrics: dict[str, Any]


def load_eval_config(path: Path = DEFAULT_CONFIG) -> EvalConfig:
    """
    Read and check an evaluation config file.

    Parameters:
        path: The YAML file.

    Returns:
        EvalConfig: The file's settings.

    Raises:
        ValueError: If a key is missing or unknown (CONFIG_KEYS), maps is
            empty, names a map twice or names one with no file in MAPS_DIR,
            episodes is not a whole number of 1 or more, base_seed is not a
            whole number of 0 or more, an ablation key is not a key of
            configs/env/heist.yaml, or device is not a string.
    """
    eval_config_dict = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(eval_config_dict, dict):
        raise ValueError("Config file is not a valid YAML dictionary.")

    missing = CONFIG_KEYS - eval_config_dict.keys()
    unknown = eval_config_dict.keys() - CONFIG_KEYS
    if missing:
        raise ValueError(f"Missing keys in config: {', '.join(sorted(missing))}")
    if unknown:
        raise ValueError(f"Unknown keys in config: {', '.join(sorted(unknown))}")

    config = EvalConfig(
        maps=eval_config_dict["maps"],
        episodes=eval_config_dict["episodes"],
        base_seed=eval_config_dict["base_seed"],
        ablation_keys=eval_config_dict["ablation_keys"],
        device=eval_config_dict["device"],
    )
    _check_config(config)

    return dataclasses.replace(
        config, maps=list(config.maps), ablation_keys=list(config.ablation_keys)
    )


def _check_config(config: EvalConfig) -> None:
    """
    Check an evaluation config's values, from the file or with the command
    line's --maps and --episodes in place of the file's.

    Parameters:
        config: The config to check.

    Raises:
        ValueError: As load_eval_config describes.
    """
    # check maps
    if not isinstance(config.maps, list):
        raise ValueError("maps must be a list.")
    if not config.maps:
        raise ValueError("maps must not be empty.")
    for name in config.maps:
        if not isinstance(name, str):
            raise ValueError(f"Map name must be a string: {name}")
        map_file = MAPS_DIR / f"{name}.txt"
        if not map_file.is_file():
            raise ValueError(f"Map file does not exist: {map_file}")
    if len(config.maps) != len(set(config.maps)):
        raise ValueError("maps must not contain duplicate names.")

    # check episodes and base_seed. bool is a subclass of int, so refuse it.
    if (
        isinstance(config.episodes, bool)
        or not isinstance(config.episodes, int)
        or config.episodes < 1
    ):
        raise ValueError("episodes must be an integer >= 1.")
    if (
        isinstance(config.base_seed, bool)
        or not isinstance(config.base_seed, int)
        or config.base_seed < 0
    ):
        raise ValueError("base_seed must be an integer >= 0.")

    # check ablation_keys
    if not isinstance(config.ablation_keys, list):
        raise ValueError("ablation_keys must be a list.")
    env_config = yaml.safe_load(ENV_CONFIG.read_text(encoding="utf-8"))
    for key in config.ablation_keys:
        if not isinstance(key, str):
            raise ValueError(f"Ablation key must be a string: {key}")
        try:
            _get_dotted(env_config, key)
        except KeyError:
            raise ValueError(f"Ablation key not found in env config: {key}")

    # check device
    if not isinstance(config.device, str):
        raise ValueError("device must be a string.")


def _get_dotted(config: Mapping[str, Any], key: str) -> Any:
    """
    Read a dotted key ("rewards.alarm_triggered") from nested mappings.

    Parameters:
        config: The mapping, e.g. an env block.
        key: Keys joined by ".", outermost first.

    Returns:
        The value.

    Raises:
        KeyError: If any part of the key is missing.
    """
    parts = key.split(".")
    current = config
    for part in parts:
        # "in", not get(): a key whose value is None (map, hall_alarm_cap) is
        # still there.
        if not isinstance(current, Mapping) or part not in current:
            raise KeyError(key)
        current = current[part]
    return current


def _set_dotted(config: dict[str, Any], key: str, value: Any) -> None:
    """
    Set a dotted key in nested dicts, in place. Every part but the last must
    already exist.

    Parameters:
        config: The dict to change.
        key: Keys joined by ".", outermost first.
        value: The new value.

    Raises:
        KeyError: If a part before the last is missing.
    """
    for part in key.split(".")[:-1]:
        if part not in config or not isinstance(config[part], dict):
            raise KeyError(f"Missing key in config: {part}")
        config = config[part]
    config[key.split(".")[-1]] = value


def find_checkpoint(folder: Path, step: Optional[int] = None) -> tuple[Path, int]:
    """
    The checkpoint to evaluate in a run folder.

    Every run ends by saving checkpoints/model_s<step>.pt (finish_run, change
    10.16), so the newest is its last model. With save_interval set, a run
    also has earlier ones.

    Parameters:
        folder: The run folder.
        step: The checkpoint's step, or None for the newest (largest step).

    Returns:
        (path, step): The checkpoint file and its step.

    Raises:
        FileNotFoundError: If folder has no checkpoints/model_s*.pt, or none
            for the given step.
    """

    checkpoints = list((folder / "checkpoints").glob("model_s*.pt"))

    checkpoints.sort(key=lambda x: int(x.stem.split("s")[1]), reverse=True)

    if not checkpoints:
        raise FileNotFoundError(f"No checkpoints found in {folder / 'checkpoints'}")
    if step is None:
        return checkpoints[0], int(checkpoints[0].stem.split("s")[1])
    for checkpoint in checkpoints:
        if int(checkpoint.stem.split("s")[1]) == step:
            return checkpoint, step
    raise FileNotFoundError(
        f"No checkpoint found for step {step} in {folder / 'checkpoints'}"
    )


def load_run(folder: Path, step: Optional[int] = None) -> Run:
    """
    Read a run folder: its config.yaml and the checkpoint to evaluate.

    Parameters:
        folder: The run folder (relative to the current folder, or absolute).
        step: The checkpoint's step, or None for the newest.

    Returns:
        Run: The run.

    Raises:
        FileNotFoundError: If folder has no config.yaml, or from
            find_checkpoint.
        ValueError: If the run's algorithm is not an actor-critic one (its
            algorithm._target_ is not AC_TARGET).
    """
    folder = folder.resolve()
    config = OmegaConf.load(folder / "config.yaml")

    # Check that the run is an actor-critic run.
    if config.algorithm._target_ != AC_TARGET:
        raise ValueError(
            f"Run {folder} is not an actor-critic run: "
            f"algorithm._target_ = {config.algorithm._target_}"
        )
    # Find the checkpoint to evaluate
    checkpoint_path, checkpoint_step = find_checkpoint(folder, step)

    # Determine the run name relative to the repo root if possible
    name = (
        folder.relative_to(REPO_ROOT).as_posix()
        if folder.is_relative_to(REPO_ROOT)
        else folder.as_posix()
    )

    return Run(
        name=name,
        folder=folder,
        config=config,
        algorithm=config.algorithm.name,
        seed=config.seed,
        checkpoint=checkpoint_path,
        checkpoint_step=checkpoint_step,
    )


def eval_env_config(
    run_env: Mapping[str, Any], ablation_keys: Sequence[str], map_name: str
) -> dict[str, Any]:
    """
    The env block one map is played with: the spec's, never the run's.

    It is the codebase's env defaults (CODEBASE_DEFAULTS, without _target_)
    with configs/env/heist.yaml on top, then each ablation key's value from
    the run's env block, then map = map_name, and with METRICS_WRAPPER taken
    out of wrappers (FlattenObservation stays, so the model gets the
    observations it was trained on). Every other setting of the run (guard,
    guard_sight_radius, hall_alarm_cap, ...) is ignored.

    Parameters:
        run_env: The run's config.yaml env block.
        ablation_keys: The keys to copy from it (EvalConfig.ablation_keys).
        map_name: The map.

    Returns:
        dict: Plain Python values (no DictConfig), ready for
        make_eval_env. Changing it changes neither the files nor run_env.

    Raises:
        ValueError: If run_env lacks an ablation key.
    """

    # get the codebase defaults and update with heist.yaml
    config = yaml.safe_load(CODEBASE_DEFAULTS.read_text(encoding="utf-8"))["env"]
    # _target_ is for Hydra only; gym.make would pass it to HeistEnv.
    config.pop("_target_")
    config.update(yaml.safe_load(ENV_CONFIG.read_text(encoding="utf-8")))

    if isinstance(run_env, DictConfig):
        run_env = OmegaConf.to_container(run_env)

    for key in ablation_keys:
        # _get_dotted, not "in": a dotted key is inside a block.
        try:
            value = _get_dotted(run_env, key)
        except KeyError:
            raise ValueError(
                f"Run config is missing ablation key: {key} (the run predates it)"
            )
        if isinstance(value, dict):
            value = copy.deepcopy(value)
        _set_dotted(config, key, value)

    config["map"] = map_name
    config["wrappers"] = [w for w in config["wrappers"] if w != METRICS_WRAPPER]

    return config


def make_eval_env(env_config: Mapping[str, Any], gamma: float) -> gym.Env:
    """
    Build one map's environment the way run.py builds a training run's.

    Parameters:
        env_config: From eval_env_config.
        gamma: The run's algorithm.gamma, which the codebase hands to the
            environment for reward shaping (pass_gamma, change 10.10), so the
            returns match the run's own.

    Returns:
        gym.Env: One environment (no parallel_envs), wrapped as for training
        except for METRICS_WRAPPER, with no render mode.
    """

    return make_env(seed=None, gamma=gamma, **env_config)


def build_model(run: Run, env: gym.Env, device: str) -> torch.nn.Module:
    """
    Build the run's model and load its checkpoint, as ac/eval.py does.

    Parameters:
        run: The run (its config.algorithm and checkpoint).
        env: An environment from make_eval_env, for the spaces and the
            true-state size.
        device: Where the model runs. It replaces the run's
            algorithm.model.device (a run trained on "cuda" loads on "cpu").

    Returns:
        The model (A2CNetwork or PPONetwork) with the checkpoint's weights,
        in eval mode.

    Raises:
        RuntimeError: From load_checkpoint, if the checkpoint does not fit
            the model.
    """

    # Copy the algorithm block, so we can change the device and the model's
    # _target_ to marlbase.* without changing run.config. Back to a
    # DictConfig, because the model reads cfg.gamma and the rest as
    # attributes.
    algorithm = OmegaConf.create(
        OmegaConf.to_container(run.config.algorithm, resolve=True)
    )
    algorithm.model.device = device
    algorithm.model._target_ = MARLBASE_PREFIX + algorithm.model._target_

    # get the state space from the environment's reset info, for the model's
    # init
    _, info = env.reset()
    state_space = state_space_from_info(info)

    # create the model with the environment's observation and action spaces,
    # the algorithm config, and the state space
    model = hydra.utils.instantiate(
        algorithm.model,
        env.observation_space,
        env.action_space,
        algorithm,
        state_space=state_space,
    )

    # load the checkpoint into the model
    load_checkpoint(model, run.checkpoint, device)
    model.eval()
    return model


def play_episode(
    env: gym.Env, model: torch.nn.Module, seed: int, device: str
) -> EpisodeResult:
    """
    Play one episode with the model's policy, sampled as in training.

    torch.manual_seed(seed) comes first and the reset uses the same seed, so
    the episode depends only on the model and the seed, not on the episodes
    played before it.

    Parameters:
        env: An environment from make_eval_env.
        model: From build_model.
        seed: The episode's seed (base_seed + episode).
        device: The model's device.

    Returns:
        EpisodeResult: The return, the steps and the last step's
        info["metrics"].
    """

    torch.manual_seed(seed)
    obss, info = env.reset(seed=seed)
    hiddens = model.init_actor_hiddens(1)
    episode_return = 0.0
    steps = 0

    with torch.no_grad():
        while True:
            # This step's masks: info is replaced by every env.step below.
            mask = torch.tensor(
                np.stack(info["action_mask"], dtype=np.float32), device=device
            )
            obs_tensors = [
                torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
                for obs in obss
            ]
            actions, hiddens = model.act(obs_tensors, hiddens, mask)
            obss, rewards, terminated, truncated, info = env.step(
                [a.item() for a in actions]
            )
            episode_return += rewards[0]
            steps += 1
            if terminated or truncated:
                break

    # The last info holds "metrics" (no HeistMetrics wrapper).
    return EpisodeResult(float(episode_return), steps, info["metrics"])


def episode_row(
    run: Run, map_name: str, episode: int, seed: int, result: EpisodeResult
) -> dict[str, Any]:
    """
    One episode's CSV row.

    Parameters:
        run: The run.
        map_name: The map it was played on.
        episode: Its index on that map, from 0.
        seed: Its seed.
        result: From play_episode.

    Returns:
        dict: Exactly the COLUMNS keys. The metric columns are
        flatten_metrics(result.metrics) without PREFIX; hold_lengths is the
        hold list as JSON ("[3, 5]", "[]" with no hold).
    """

    # Indexing, not get(): a missing metric is a bug, not an empty cell.
    outcome = result.metrics["outcome"]

    flattened_metrics = {
        key[len(PREFIX) :]: value
        for key, value in flatten_metrics(result.metrics).items()
    }

    hold_lengths = json.dumps(result.metrics["hold_lengths"])

    # In COLUMNS order. seed is the run's training seed; the episode's own
    # seed is episode_seed.
    return {
        "run": run.name,
        "algorithm": run.algorithm,
        "seed": run.seed,
        "checkpoint_step": run.checkpoint_step,
        "map": map_name,
        "episode": episode,
        "episode_seed": seed,
        "return": result.episode_return,
        "steps": result.steps,
        "outcome": outcome,
        **flattened_metrics,
        "hold_lengths": hold_lengths,
    }


def evaluate_run(
    run: Run, config: EvalConfig, out: Callable[[str], None] = print
) -> list[dict[str, Any]]:
    """
    Play every map of the config with one run's checkpoint.

    Each map gets a new environment (make_eval_env of eval_env_config) and
    its episodes in order, episode i with seed config.base_seed + i. The
    model is built once, on the first map's environment: every map has the
    same spaces, since observations are padded to the 16x12 frame.

    After each map, one line goes to out: f"{run.name} step
    {run.checkpoint_step}: {map_name}: win rate {rate:.3f} over {episodes}
    episodes", with rate the mean of that map's win column.

    Parameters:
        run: From load_run.
        config: The evaluation config.
        out: Where the progress lines go.

    Returns:
        list[dict]: len(config.maps) * config.episodes rows (episode_row),
        map by map in config order, episodes in order within each.
    """
    rows = []
    gamma = run.config.algorithm.gamma
    model = None

    for map_name in config.maps:
        env_config = eval_env_config(run.config.env, config.ablation_keys, map_name)
        env = make_eval_env(env_config, gamma)

        # Every map has the same spaces, so one model serves them all.
        if model is None:
            model = build_model(run, env, config.device)

        map_rows = []
        for episode in range(config.episodes):
            seed = config.base_seed + episode
            result = play_episode(env, model, seed, config.device)
            map_rows.append(episode_row(run, map_name, episode, seed, result))
        env.close()

        win_rate = np.mean([row["win"] for row in map_rows])
        out(
            f"{run.name} step {run.checkpoint_step}: {map_name}: win rate "
            f"{win_rate:.3f} over {config.episodes} episodes"
        )
        rows.extend(map_rows)

    return rows


def _ratio(numerator: float, denominator: float) -> Optional[float]:
    """
    numerator / denominator, or None (an empty CSV cell) when the
    denominator is 0.
    """
    return numerator / denominator if denominator else None


def summarize_rows(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """
    One row of metrics per run, checkpoint and map: the card's per-map
    result, worked out from the episode rows.

    Parameters:
        rows: Episode rows (episode_row), for example from evaluate_run.

    Returns:
        list[dict]: Exactly the SUMMARY_COLUMNS keys, one per (run,
        checkpoint_step, map) in the order each first appears in rows.
    """
    # Group the episodes by run, checkpoint and map, keeping their order.
    groups: dict[tuple, list[Mapping[str, Any]]] = {}
    for row in rows:
        key = (row["run"], row["checkpoint_step"], row["map"])
        groups.setdefault(key, []).append(row)

    summaries = []
    for episodes in groups.values():
        first = episodes[0]
        summary = {
            "run": first["run"],
            "algorithm": first["algorithm"],
            "seed": first["seed"],
            "checkpoint_step": first["checkpoint_step"],
            "map": first["map"],
            "episodes": len(episodes),
        }
        mean = {}
        for name in ("return", "steps") + METRIC_COLUMNS:
            mean[name] = float(np.mean([episode[name] for episode in episodes]))
            summary[f"mean_{name}"] = mean[name]

        summary["unshaped_return"] = mean["return"] - mean["shaping"]
        summary["steps_to_win"] = _ratio(mean["win_steps"], mean["win"])
        for agent in ("thief", "hacker", "communicator"):
            summary[f"{agent}_drop_rate"] = _ratio(
                mean[f"{agent}_dropped"], mean[f"{agent}_sent"]
            )
        summary["mean_hold_length"] = _ratio(mean["hold_steps"], mean["holds"])
        summaries.append(summary)

    return summaries


def write_rows(
    path: Path,
    rows: Sequence[Mapping[str, Any]],
    append: bool,
    columns: Sequence[str] = COLUMNS,
) -> None:
    """
    Write rows to a CSV with the columns as its header.

    Parameters:
        path: The CSV file. Its folder is made if missing.
        rows: From evaluate_run (or summarize_rows, with SUMMARY_COLUMNS).
        append: False starts a new file with the header (replacing any old
            file); True adds the rows to the end of an existing file, with no
            header.
        columns: The header, in order: COLUMNS for episode rows,
            SUMMARY_COLUMNS for summary rows.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a" if append else "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        if not append:
            writer.writeheader()
        writer.writerows(rows)


def run_outputs(run: Run) -> tuple[Path, Path]:
    """
    Where one run's CSVs go when the command line gives no --out and
    --summary: a folder of the run's own, per checkpoint.

    Parameters:
        run: From load_run.

    Returns:
        (episodes, summary): run.folder / EVAL_FOLDER / f"s{step}" /
        EPISODES_NAME and the same folder / SUMMARY_NAME, step being
        run.checkpoint_step. For outputs/.../seed1/7_full at step 30000000:
        outputs/.../seed1/7_full/eval/s30000000/episodes.csv and maps.csv.
    """
    # TODO (Ethan, Aiden's Nov 22 review note on evaluate's outputs): build the
    # folder from the docstring and return the two paths. No folder is made
    # here; write_rows makes it.
    raise NotImplementedError


def build_parser() -> argparse.ArgumentParser:
    """
    The command line: python -m heist_env.evaluate --help.

    Returns:
        argparse.ArgumentParser: runs (one or more folders), --config
        (default DEFAULT_CONFIG), --out and --summary (default None: each
        run's own folder, run_outputs), --step (default: each run's newest
        checkpoint), --maps and --episodes (default: the config's).
    """
    parser = argparse.ArgumentParser(
        prog="python -m heist_env.evaluate",
        description="Play run checkpoints on every evaluation map, one CSV row "
        "per episode.",
    )
    parser.add_argument(
        "runs",
        type=Path,
        nargs="+",
        help="run folders, each with config.yaml and checkpoints/",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help="evaluation config (default: configs/eval/heist.yaml)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        help="one episode CSV for every run, with --summary; replaced "
        "(default: <run>/eval/s<step>/episodes.csv for each run)",
    )
    parser.add_argument(
        "--summary",
        type=Path,
        help="one per-map summary CSV for every run, with --out; replaced "
        "(default: <run>/eval/s<step>/maps.csv for each run)",
    )
    parser.add_argument(
        "--step",
        type=int,
        help="checkpoint step (default: each run's newest checkpoint)",
    )
    parser.add_argument(
        "--maps",
        nargs="+",
        help="map names to play instead of the config's",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        help="episodes per map instead of the config's",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """
    Evaluate runs from the command line, into one episode CSV (--out) and one
    summary CSV (--summary) for all the runs, or, with neither given, into
    each run's own pair (run_outputs). Giving only one of the two exits with
    a usage error (code 2).

    Once every run folder has loaded, every CSV this command writes is
    started fresh (the header alone, replacing any old file), and each run's
    rows are added as soon as that run is done. A crash therefore keeps the
    runs before it, and never leaves an old evaluation's rows behind looking
    like this command's.

    Parameters:
        argv: The arguments, without the program name. None reads sys.argv.

    Returns:
        int: 0, the exit code.

    Raises:
        ValueError: From load_eval_config, including for a --maps or
            --episodes value it would refuse in the file.
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    config = load_eval_config(args.config)

    # --maps and --episodes replace the file's, and are checked the same way.
    if args.maps is not None:
        config = dataclasses.replace(config, maps=list(args.maps))
    if args.episodes is not None:
        config = dataclasses.replace(config, episodes=args.episodes)
    _check_config(config)

    # Load every run first, so a typo in the last folder fails before any play.
    runs = [load_run(folder, args.step) for folder in args.runs]

    # TODO (Ethan, Aiden's Nov 22 review note on evaluate's outputs):
    #   1. Exactly one of args.out and args.summary given -> parser.error(...),
    #      before any file is written.
    #   2. pairs = for each run, (args.out, args.summary) when both are given,
    #      otherwise run_outputs(run).
    #   3. Before any play, start every pair's two files fresh, as the two
    #      write_rows calls below do for one pair. (A pair shared by every run
    #      can be started once or once per run: an empty file rewritten is
    #      the same file.)
    #   4. Then the loop below, each run's rows going to its own pair.
    # Gotcha: the "replace before any play" rule must hold for every run's
    # pair, not just the first, or a crash leaves a later run's old rows.
    if args.out is None or args.summary is None:
        raise NotImplementedError

    # Replace the old files before any play: a checkpoint that fails to load
    # or an episode that raises must not leave them looking like this result.
    write_rows(args.out, [], append=False)
    write_rows(args.summary, [], append=False, columns=SUMMARY_COLUMNS)

    for run in runs:
        rows = evaluate_run(run, config)
        write_rows(args.out, rows, append=True)
        write_rows(
            args.summary, summarize_rows(rows), append=True, columns=SUMMARY_COLUMNS
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
