"""
The curriculum driver (roadmap step 1.6): train one seed through every stage
of configs/curriculum/heist.yaml, each stage starting from the last one's
model.

For each seed and stage it builds one run.py command from the file's common
overrides, the stage's overrides, the stage's step cap, the gate, the last
stage's checkpoint (algorithm.load_path, change 10.15) and a fixed
hydra.run.dir. It runs the command, reads the gate.json the run wrote (change
10.16) and adds the stage to the seed's manifest.json: the stage, the steps it
used, the gate result, the checkpoint and the git commit. The manifest is what
the report cites.

Run it from the repo root:

    python -m heist_env.curriculum --algorithm heist_maa2c
    python -m heist_env.curriculum --algorithm heist_maa2c --seeds 1 2 --dry-run

--dry-run prints the commands and runs nothing. A rerun skips the stages a
seed's manifest already holds, so a crashed or stopped curriculum carries on
where it ended.

To start one seed at a later stage from a checkpoint, from an earlier
curriculum, another run or the other PC (the stages before it are not run):

    python -m heist_env.curriculum --algorithm heist_mappo --seeds 1 \
        --start-from <path>/checkpoints/model_s20000000.pt --start-stage hold

Folders, relative to the repo root:

    outputs/curriculum/<name>/<algorithm>/seed<seed>/manifest.json
    outputs/curriculum/<name>/<algorithm>/seed<seed>/<k>_<stage>/   (k from 1)

Each stage folder is that stage's hydra.run.dir: config.yaml, results.csv,
gate.json, checkpoints/.
"""

import argparse
import dataclasses
import json
import math
import re
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_CONFIG = REPO_ROOT / "configs" / "curriculum" / "heist.yaml"

# run.py and the config folder, relative to the folder the commands run in.
RUN_PY = "codebase/marlbase/run.py"
CONFIG_DIR = "configs"

# Where every curriculum's folders go, relative to the same folder.
OUTPUT_ROOT = Path("outputs") / "curriculum"

MANIFEST_NAME = "manifest.json"
GATE_NAME = "gate.json"

# How often write_manifest tries to put the new manifest in place, and the
# seconds between tries, while Windows refuses it (another program has the
# file open).
MANIFEST_REPLACE_TRIES = 10
MANIFEST_REPLACE_WAIT = 0.5

# The keys a curriculum file and each of its stages may hold. A typo such as
# "gates" would otherwise be dropped without a word.
TOP_LEVEL_KEYS = {
    "name",
    "total_steps",
    "seeds",
    "on_cap",
    "gate_window",
    "gate_min_steps",
    "last_stage_gets_rest",
    "last_stage_min_steps",
    "common",
    "stages",
}
STAGE_KEYS = {"name", "max_steps", "overrides", "gate"}

# The overrides the driver sets itself. A common or stage override of one of
# these is an error, since Hydra refuses a key given twice and the driver's
# value must win.
DRIVER_KEYS = (
    "seed",
    "algorithm.total_steps",
    "algorithm.load_path",
    "algorithm.stop_when",
    "hydra.run.dir",
)

# A gate condition holds a metric and exactly one of these bounds, the keys
# Gate (codebase utils/gate.py) takes.
BOUND_KEYS = ("at_least", "at_most")

# What results.csv puts before an episode metric's last part: heist/mean_win
# is the CSV's mean of heist/win. A gate names the episode metric, so a metric
# starting this way is the CSV's name by mistake and the run would stop on it.
MEAN_PREFIX = "mean_"

ON_CAP_CHOICES = ("continue", "stop")

# What a curriculum or stage name may hold. Each name becomes one folder under
# OUTPUT_ROOT, so a separator, "..", a drive letter or an absolute path would
# send runs (and move_aside's renames) outside it.
NAME_PATTERN = re.compile(r"[A-Za-z0-9_-]+")

# A string made only of these characters goes into an override unquoted
# (_format_string). Hydra takes more unquoted, but these are the ones the
# driver's own values use (names, "heist/win", posix paths with a drive
# letter), so every command without an odd path stays as it was.
UNQUOTED_PATTERN = re.compile(r"[A-Za-z0-9_./:-]+")

# A seed's manifest status.
STATUS_RUNNING = "running"
STATUS_DONE = "done"  # every stage ran
STATUS_STOPPED_AT_CAP = "stopped_at_cap"  # on_cap: stop, and a gate failed
STATUS_BUDGET_SPENT = "budget_spent"  # no steps left for the next stage

# Where prior_steps found the steps a start-from checkpoint already trained.
SOURCE_MANIFEST = "manifest"  # its seed's manifest.json, plus its file name
SOURCE_CHECKPOINT_NAME = "checkpoint name"  # its file name alone

# A checkpoint's file name: finish_run (codebase ac/train.py) saves
# checkpoints/model_s<step>.pt, step being the run's own environment steps.
CHECKPOINT_NAME_PATTERN = re.compile(r"model_s(\d+)\.pt")

# What --dry-run puts in load_path for a stage that has not run yet.
DRY_RUN_CHECKPOINT = "<checkpoint:{folder}>"

# Runs one command in a folder; raises if the command fails.
Runner = Callable[[list[str], Path], None]


@dataclass(frozen=True)
class Stage:
    """
    One stage of the curriculum file.

    Attributes:
        name: The stage's name, unique in the file.
        max_steps: The stage's step cap before the budget is applied, or None
            (allowed only for the last stage, with last_stage_gets_rest).
        overrides: Hydra override key -> value, on top of the common ones.
        gate: The stop_when conditions, in the file's order, each
            {"metric": "heist/win", "at_least": 0.95} (or "at_most"), with
            the bound a float; or None for no gate.
    """

    name: str
    max_steps: Optional[int]
    overrides: dict[str, Any]
    gate: Optional[list[dict[str, Any]]]


@dataclass(frozen=True)
class StartFrom:
    """
    Where a seed starts when it does not start at stage 1 from scratch: a
    checkpoint to load into the named stage (--start-from, --start-stage).

    Attributes:
        checkpoint: The checkpoint file (model_s<step>.pt), relative to the
            folder the driver runs in, or absolute. It may come from another
            curriculum, another run or another PC.
        stage: The name of the first stage to run. The stages before it are
            not run.
    """

    checkpoint: Path
    stage: str


@dataclass(frozen=True)
class Curriculum:
    """
    The whole curriculum file.

    Attributes:
        name: The curriculum's name, the folder its runs go in.
        total_steps: The step budget for one seed, over every stage.
        seeds: The seeds to train, in order.
        on_cap: "continue" (a stage that reaches its cap without passing
            its gate hands its model on) or "stop" (the seed ends there).
        gate_window: Environment steps each gate averages over
            (stop_when.window).
        gate_min_steps: Environment steps before which no gate can pass
            (stop_when.min_steps).
        last_stage_gets_rest: Whether the last stage's cap is the whole
            budget left (its max_steps, if any, is ignored).
        last_stage_min_steps: The least the last stage gets even when every
            earlier stage trains to its cap; the file is refused otherwise
            (_check_last_stage_budget).
        common: Hydra override key -> value for every stage.
        stages: The stages, in order. At least one.
    """

    name: str
    total_steps: int
    seeds: list[int]
    on_cap: str
    gate_window: int
    gate_min_steps: int
    last_stage_gets_rest: bool
    last_stage_min_steps: int
    common: dict[str, Any]
    stages: list[Stage]


def load_curriculum(path: Path) -> Curriculum:
    """
    Read and check a curriculum file.

    Parameters:
        path: The YAML file (configs/curriculum/heist.yaml layout).

    Returns:
        Curriculum: The file's settings, with every step count an int.

    Raises:
        ValueError: If the file breaks a rule: a missing or unknown top-level
            key, the curriculum's or a stage's name not matching
            NAME_PATTERN, no stages, a stage without a name or with a key
            outside STAGE_KEYS, two stages with one name, on_cap not in
            ON_CAP_CHOICES, total_steps, gate_window or a max_steps not above
            0, gate_min_steps below 0, a stage other than the last without
            max_steps (or the last without one while last_stage_gets_rest is
            false), the budget leaving the last stage less than
            last_stage_min_steps (_check_last_stage_budget), common or
            a stage's overrides not a mapping or setting a DRIVER_KEYS key, or
            a gate _check_gate refuses.
    """
    with open(path, encoding="utf-8") as file:
        data = yaml.safe_load(file)

    if not isinstance(data, dict):
        raise ValueError(f"{path} must hold a mapping of curriculum settings")

    # 1. The top-level keys, exactly.
    missing = TOP_LEVEL_KEYS - set(data)
    unknown = set(data) - TOP_LEVEL_KEYS
    if missing:
        raise ValueError(f"missing top-level keys: {sorted(missing)}")

    if unknown:
        raise ValueError(f"unknown top-level keys: {sorted(unknown)}")

    # 2. The plain settings.
    _check_name(data["name"], "the curriculum's name")
    total_steps = _whole_number(data["total_steps"], "total_steps")
    gate_window = _whole_number(data["gate_window"], "gate_window")
    gate_min_steps = _whole_number(data["gate_min_steps"], "gate_min_steps")
    if total_steps <= 0:
        raise ValueError("total_steps must be above 0")

    if gate_window <= 0:
        raise ValueError("gate_window must be above 0")

    if gate_min_steps < 0:
        raise ValueError("gate_min_steps must be 0 or more")

    if data["on_cap"] not in ON_CAP_CHOICES:
        raise ValueError(f"on_cap must be one of {ON_CAP_CHOICES}")
    last_stage_gets_rest = data["last_stage_gets_rest"]

    if not isinstance(last_stage_gets_rest, bool):
        raise ValueError("last_stage_gets_rest must be true or false")

    common = data["common"] or {}
    _check_overrides(common, "common")

    # 3. The stages.
    if not data["stages"]:
        raise ValueError("the file needs at least one stage")

    stages = []

    for entry in data["stages"]:
        if not isinstance(entry, dict) or "name" not in entry:
            raise ValueError(f"every stage needs a name, got {entry!r}")
        name = entry["name"]
        _check_name(name, "a stage's name")

        unknown = set(entry) - STAGE_KEYS
        if unknown:
            raise ValueError(f"stage {name} has unknown keys: {sorted(unknown)}")

        if any(stage.name == name for stage in stages):
            raise ValueError(f"two stages are named {name}")

        max_steps = entry.get("max_steps")

        if max_steps is not None:
            max_steps = _whole_number(max_steps, f"stage {name}: max_steps")
            if max_steps <= 0:
                raise ValueError(f"stage {name}: max_steps must be above 0")

        overrides = entry.get("overrides") or {}
        _check_overrides(overrides, f"stage {name}")

        gate = _check_gate(entry.get("gate"), f"stage {name}")

        stages.append(Stage(name, max_steps, overrides, gate))

    # 4. Every stage but the last needs max_steps, and so does the last one
    # unless it gets the rest of the budget.
    for stage in stages[:-1]:
        if stage.max_steps is None:
            raise ValueError(f"stage {stage.name} needs max_steps")

    if stages[-1].max_steps is None and not last_stage_gets_rest:
        raise ValueError(
            f"stage {stages[-1].name} needs max_steps, "
            "since last_stage_gets_rest is false"
        )

    # 5. The budget must leave the last stage at least last_stage_min_steps.
    last_stage_min_steps = _whole_number(
        data["last_stage_min_steps"], "last_stage_min_steps"
    )
    _check_last_stage_budget(
        stages, total_steps, last_stage_gets_rest, last_stage_min_steps
    )

    return Curriculum(
        name=data["name"],
        total_steps=total_steps,
        seeds=data["seeds"],
        on_cap=data["on_cap"],
        gate_window=gate_window,
        gate_min_steps=gate_min_steps,
        last_stage_gets_rest=last_stage_gets_rest,
        last_stage_min_steps=last_stage_min_steps,
        common=common,
        stages=stages,
    )


def _check_last_stage_budget(
    stages: list[Stage],
    total_steps: int,
    last_stage_gets_rest: bool,
    last_stage_min_steps: int,
) -> None:
    """
    Check that the last stage always gets at least last_stage_min_steps, even
    when every earlier stage trains to its cap.

    The check is on the file, so it holds before any run starts: the steps
    the last stage can count on are total_steps minus the max_steps of every
    earlier stage, and with last_stage_gets_rest false, also no more than its
    own max_steps. (A run can go a rollout past its cap, so in a real run the
    last stage can get a few thousand steps less.)

    With the Nov 21 file, nine_stage_v2, the stages before the last add up to
    1.05e8 of 1.1e8, so the last stage could get only 5e6.

    Parameters:
        stages: The file's stages, each but the last with max_steps (checked
            before this is called).
        total_steps: The budget for one seed.
        last_stage_gets_rest: The file's setting.
        last_stage_min_steps: The least the last stage may get.

    Raises:
        ValueError: If last_stage_min_steps is below 1; if total_steps minus
            the earlier stages' max_steps is below last_stage_min_steps (the
            message names last_stage_min_steps, total_steps and the steps the
            earlier stages use); or, with last_stage_gets_rest false, if the
            last stage's own max_steps is below last_stage_min_steps.
    """

    if last_stage_min_steps < 1:
        raise ValueError("last_stage_min_steps must be 1 or more")

    steps_before_last = 0
    for stage in stages[:-1]:
        if stage.max_steps is not None:
            steps_before_last += stage.max_steps

    steps_left = total_steps - steps_before_last

    if steps_left < last_stage_min_steps:
        raise ValueError(
            f"total_steps {total_steps} leaves {steps_left} steps for the last "
            f"stage after the earlier stages use {steps_before_last}, below "
            f"last_stage_min_steps {last_stage_min_steps}"
        )

    if (
        not last_stage_gets_rest
        and stages[-1].max_steps is not None
        and stages[-1].max_steps < last_stage_min_steps
    ):
        raise ValueError(
            f"stage {stages[-1].name} max_steps {stages[-1].max_steps} "
            f"below last_stage_min_steps {last_stage_min_steps}"
        )


def _whole_number(value: Any, label: str) -> int:
    """
    Turn a step count into an int. YAML reads 9.0e+7 as a float, so 1.5e+7 is
    fine and 1.5 is not.

    Parameters:
        value: The value as YAML read it.
        label: What the value is, for the error message.

    Returns:
        int: The value as an int.

    Raises:
        ValueError: If value is not a whole number. The message names label.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a number, not {value!r}")
    if not math.isfinite(value):
        raise ValueError(f"{label} must be a finite number, not {value}")
    if int(value) != value:
        raise ValueError(f"{label} must be a whole number, not {value}")
    return int(value)


def _check_name(name: Any, label: str) -> None:
    """
    Check a curriculum or stage name: it becomes one folder of every run's
    path, so it must stay a single, plain folder name.

    Parameters:
        name: The name as YAML read it.
        label: Whose name it is, for the error message.

    Raises:
        ValueError: If name is not a string made only of letters, digits, "_"
            and "-" (NAME_PATTERN), so ".", "..", "a/b" and "C:" all fail.
    """
    if not isinstance(name, str) or not NAME_PATTERN.fullmatch(name):
        raise ValueError(
            f"{label} must be letters, digits, _ and - only (one folder name), "
            f"not {name!r}"
        )


def _check_overrides(overrides: Any, where: str) -> None:
    """
    Check a block of overrides (common, or a stage's) before anything runs:
    stage_overrides needs a mapping, and the driver's own keys are its alone.

    Parameters:
        overrides: The block as YAML read it.
        where: Which block it is, for the error message.

    Raises:
        ValueError: If overrides is not a mapping, or sets a key the driver
            sets itself (DRIVER_KEYS).
    """
    if not isinstance(overrides, dict):
        raise ValueError(
            f"{where} overrides must be a mapping of key: value, " f"not {overrides!r}"
        )
    for key in overrides:
        if key in DRIVER_KEYS:
            raise ValueError(f"{where} sets {key}, which the driver sets itself")


def _check_gate(gate: Any, where: str) -> Optional[list[dict[str, Any]]]:
    """
    Check a stage's gate before anything runs, so a bad one fails at load
    rather than when its stage starts, maybe many hours into a seed (and a
    fix to the file would then block the resume).

    A gate is a list of stop_when conditions (codebase utils/gate.py), each
    a metric and exactly one bound:
        [{"metric": "heist/win", "at_least": 0.95},
         {"metric": "heist/alarm_trips", "at_most": 0.1}]

    Parameters:
        gate: The stage's gate as YAML read it.
        where: Which stage it is, for the error message.

    Returns:
        list or None: The conditions in the file's order, each a new dict
        with "metric" first and the bound as a float; None when gate is None.

    Raises:
        ValueError: If gate is not a non-empty list, a condition is not a
            mapping, has a key other than "metric" and BOUND_KEYS, has no
            metric, has a metric whose last part starts with MEAN_PREFIX (the
            CSV's name), does not have exactly one bound, or has a bound that
            is not a finite number (nan never passes, inf always or never
            does). The message names the stage and the metric.
    """
    if gate is None:
        return None

    if not isinstance(gate, list) or not gate:
        raise ValueError(
            f"{where}: gate must be a list of conditions such as "
            f"[{{metric: heist/win, at_least: 0.9}}], or null, not {gate!r}"
        )

    conditions = []
    for condition in gate:
        if not isinstance(condition, dict):
            raise ValueError(
                f"{where}: each gate condition must be a mapping, not {condition!r}"
            )

        unknown = set(condition) - {"metric", *BOUND_KEYS}
        if unknown:
            raise ValueError(
                f"{where}: a gate condition has unknown keys {sorted(unknown)}"
            )

        metric = condition.get("metric")
        if not isinstance(metric, str) or not metric:
            raise ValueError(
                f"{where}: every gate condition needs a metric, not {condition!r}"
            )

        # "heist/mean_win" -> head "heist/", last "mean_win": the CSV's name
        # for heist/win, which no episode holds.
        head, slash, last = metric.rpartition("/")
        if last.startswith(MEAN_PREFIX):
            episode_metric = head + slash + last[len(MEAN_PREFIX) :]
            raise ValueError(
                f"{where}: gate metric {metric} is the name results.csv logs; "
                f"name the episode metric, {episode_metric}"
            )

        bounds = [key for key in BOUND_KEYS if key in condition]
        if len(bounds) != 1:
            raise ValueError(
                f"{where}: gate metric {metric} needs exactly one of {BOUND_KEYS}"
            )

        bound = condition[bounds[0]]
        # bool before the number check: isinstance(True, int) is True.
        if (
            isinstance(bound, bool)
            or not isinstance(bound, (int, float))
            or not math.isfinite(bound)
        ):
            raise ValueError(
                f"{where}: gate metric {metric}: {bounds[0]} must be a finite "
                f"number, not {bound!r}"
            )

        conditions.append({"metric": metric, bounds[0]: float(bound)})

    return conditions


def stop_when(curriculum: Curriculum, stage: Stage) -> Optional[dict[str, Any]]:
    """
    The algorithm.stop_when value one stage runs with (codebase
    utils/gate.py): the curriculum's window and min_steps around the stage's
    conditions.

    With gate_window 1e6, gate_min_steps 1e6 and the hold stage's gate:
        {"window": 1000000, "min_steps": 1000000, "conditions": [
            {"metric": "heist/win", "at_least": 0.95},
            {"metric": "heist/holds", "at_least": 0.8},
            {"metric": "heist/alarm_trips", "at_most": 0.1}]}

    Parameters:
        curriculum: The curriculum.
        stage: One of its stages.

    Returns:
        dict or None: The stop_when value, or None when the stage has no
        gate.
    """
    if stage.gate is None:
        return None

    return {
        "window": curriculum.gate_window,
        "min_steps": curriculum.gate_min_steps,
        "conditions": [dict(condition) for condition in stage.gate],
    }


def format_override(key: str, value: Any) -> str:
    """
    Write one Hydra override, key=value.

    Parameters:
        key: The config key, e.g. "env.guard".
        value: A bool, None, int, float or str from the curriculum file, or
            a dict or list (stop_when).

    Returns:
        str: "env.guard=false", "algorithm.load_path=null",
        "env.rewards.alarm_triggered=-0.125", and for a dict or list Hydra's
        own syntax with no spaces:
        "algorithm.stop_when={window:1000000,min_steps:0,conditions:[{metric:heist/win,at_least:0.95}]}".

    Raises:
        ValueError: If value, or a value inside it, is of another type.
    """
    return f"{key}={_format_value(value, key)}"


def _format_value(value: Any, key: str) -> str:
    """
    Write one value the way Hydra reads it back, calling itself on each item
    of a dict or list.

    Parameters:
        value: A bool, None, int, float, str, dict or list.
        key: The override's key, for the error message.

    Returns:
        str: The value in Hydra's override syntax, with no spaces.

    Raises:
        ValueError: If value, or a value inside it, is of another type.
    """
    match value:
        # bool before int: isinstance(True, int) is True.
        case bool():
            return "true" if value else "false"
        case None:
            return "null"
        case int() | float():
            return str(value)
        case str():
            return _format_string(value)
        case dict():
            items = (f"{k}:{_format_value(v, key)}" for k, v in value.items())
            return "{" + ",".join(items) + "}"
        case list():
            return "[" + ",".join(_format_value(v, key) for v in value) + "]"
        case _:
            raise ValueError(f"unsupported value type for {key}: {type(value)}")


def _format_string(value: str) -> str:
    """
    Write one string the way Hydra reads it back: as it is when every
    character is one Hydra takes unquoted (UNQUOTED_PATTERN), otherwise in
    single quotes.

    A checkpoint path can hold characters Hydra's override grammar refuses
    unquoted ("[", "]", "=", ",", a space, a quote), and the run would then
    fail before training. Inside single quotes Hydra reads \\' as a quote, and
    a backslash as itself except in a run of backslashes right before a quote
    (or the closing quote), where \\\\ is one backslash.

    Parameters:
        value: The string, e.g. "heist/win" or a checkpoint's path.

    Returns:
        str: "heist/win" -> "heist/win",
        "C:/runs/a[1]/model_s5.pt" -> "'C:/runs/a[1]/model_s5.pt'",
        "it's" -> "'it\\'s'", "x\\" -> "'x\\\\'". Hydra's parser gives value
        back for each.
    """
    if UNQUOTED_PATTERN.fullmatch(value):
        return value

    # Escape backslashes and quotes for single quotes
    # Double every run of backslashes before ' or at the end, the whole run.
    escaped = re.sub(r"(\\+)(?='|$)", lambda match: match.group(1) * 2, value)
    escaped = escaped.replace("'", r"\'")  # escape single quotes

    return f"'{escaped}'"


def stage_overrides(curriculum: Curriculum, stage: Stage) -> dict[str, Any]:
    """
    The overrides one stage runs with: the common ones, then the stage's own,
    which win when both set a key.

    Parameters:
        curriculum: The curriculum.
        stage: One of its stages.

    Returns:
        dict: Override key -> value, each key once, the common keys first in
        the file's order, then the stage's new keys.
    """
    # A stage key that is also common keeps the common key's place and takes
    # the stage's value.
    return {**curriculum.common, **stage.overrides}


def step_cap(curriculum: Curriculum, index: int, steps_used: int) -> int:
    """
    The budget arithmetic: the most steps stage `index` may train for.

    A stage's cap is the smaller of its max_steps and the budget left,
    total_steps - steps_used. With last_stage_gets_rest the last stage's cap
    is the whole budget left. A run can go a little past its cap, since it
    stops only after a whole rollout, so steps_used can exceed total_steps:
    the cap is then 0, never negative.

    With the default file and every earlier stage at its cap, the last stage
    gets 1.1e8 - 1.05e8 = 5e6 steps.

    Parameters:
        curriculum: The curriculum.
        index: The stage's position in curriculum.stages, from 0.
        steps_used: The steps the earlier stages used, from their gate.json.

    Returns:
        int: The cap, 0 or more. 0 means the budget is spent.
    """
    if index < 0 or index >= len(curriculum.stages):
        raise ValueError(
            f"index {index} is out of range for {len(curriculum.stages)} stages"
        )

    left = max(curriculum.total_steps - steps_used, 0)
    stage = curriculum.stages[index]
    if index == len(curriculum.stages) - 1 and curriculum.last_stage_gets_rest:
        return left
    return min(stage.max_steps, left)


def run_dir(curriculum: Curriculum, algorithm: str, seed: int, index: int) -> Path:
    """
    The folder one stage of one seed runs in (its hydra.run.dir).

    Parameters:
        curriculum: The curriculum.
        algorithm: The algorithm config's name, e.g. "heist_maa2c".
        seed: The seed.
        index: The stage's position in curriculum.stages, from 0.

    Returns:
        Path: Relative to the folder the commands run in:
        OUTPUT_ROOT / name / algorithm / f"seed{seed}" / f"{index + 1}_{stage}".
        seed_dir is this path's parent.
    """
    return (
        seed_dir(curriculum, algorithm, seed)
        / f"{index + 1}_{curriculum.stages[index].name}"
    )


def seed_dir(curriculum: Curriculum, algorithm: str, seed: int) -> Path:
    """
    The folder one seed's stage folders and manifest.json go in.

    Parameters:
        curriculum: The curriculum.
        algorithm: The algorithm config's name.
        seed: The seed.

    Returns:
        Path: OUTPUT_ROOT / name / algorithm / f"seed{seed}", relative to the
        folder the commands run in.
    """
    return OUTPUT_ROOT / curriculum.name / algorithm / f"seed{seed}"


def build_command(
    curriculum: Curriculum,
    algorithm: str,
    seed: int,
    index: int,
    cap: int,
    load_path: Optional[str],
    python: str = sys.executable,
) -> list[str]:
    """
    The run.py command for one stage of one seed.

    The command is, in this order:
        python RUN_PY --config-dir CONFIG_DIR +env=heist +algorithm=<algorithm>
        seed=<seed>
        <stage_overrides, in order>
        algorithm.total_steps=<cap>
        algorithm.stop_when=<stop_when of the stage, or null>
        algorithm.load_path=<load_path, or null>
        hydra.run.dir=<run_dir, with forward slashes>

    Parameters:
        curriculum: The curriculum.
        algorithm: The algorithm config's name, e.g. "heist_maa2c".
        seed: The seed.
        index: The stage's position in curriculum.stages, from 0.
        cap: The stage's step cap (step_cap).
        load_path: The checkpoint to start from, an absolute path with
            forward slashes, or None for the first stage.
        python: The Python to run run.py with.

    Returns:
        list[str]: The command, one argument per item, ready for
        subprocess.run without a shell.
    """
    command = [
        python,
        RUN_PY,
        "--config-dir",
        CONFIG_DIR,
        "+env=heist",
        f"+algorithm={algorithm}",
        f"seed={seed}",
    ]
    stage = curriculum.stages[index]
    command += [
        format_override(k, v) for k, v in stage_overrides(curriculum, stage).items()
    ]

    gate = stop_when(curriculum, stage)
    folder = run_dir(curriculum, algorithm, seed, index).as_posix()
    command += [
        format_override("algorithm.total_steps", cap),
        format_override("algorithm.stop_when", gate),
        format_override("algorithm.load_path", load_path),
        format_override("hydra.run.dir", folder),
    ]
    return command


def git_commit(cwd: Path) -> dict[str, Any]:
    """
    The git commit the code runs from, for the manifest.

    Parameters:
        cwd: A folder inside the repo.

    Returns:
        dict: {"commit": the 40-character hash of HEAD, "dirty": whether
        tracked or untracked files differ from it (outputs/ is ignored, so
        the runs themselves do not count)}.

    Raises:
        subprocess.CalledProcessError: If git fails (not a repo).
    """
    response = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()

    dirty = (
        subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=cwd,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        != ""
    )

    return {"commit": response, "dirty": dirty}


def read_gate(root: Path, folder: Path) -> dict[str, Any]:
    """
    Read the gate.json a finished run wrote (codebase ac/train.py,
    finish_run).

    Parameters:
        root: The folder the commands run in.
        folder: The run's folder, relative to root (run_dir).

    Returns:
        dict: {"steps_used": gate.json's steps, "passed": its passed (True,
        False, or None with no gate), "means": its means, "checkpoint": the
        checkpoint's absolute path with forward slashes}.

    Raises:
        FileNotFoundError: If the run wrote no gate.json, or the checkpoint
            it names does not exist.
    """

    gate_path = root / folder / GATE_NAME
    with open(gate_path, encoding="utf-8") as f:
        gate_data = json.load(f)

    checkpoint_path = (root / folder / gate_data["checkpoint"]).resolve()
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"{gate_path} names a checkpoint that does not exist: {checkpoint_path}"
        )

    return {
        "steps_used": gate_data["steps"],
        "passed": gate_data["passed"],
        "means": gate_data["means"],
        "checkpoint": checkpoint_path.as_posix(),
    }


def load_manifest(path: Path) -> Optional[dict[str, Any]]:
    """
    Read a seed's manifest.json, or None when there is none yet.

    Parameters:
        path: The manifest's path.

    Returns:
        dict or None: The manifest (layout in run_seed).
    """
    manifest = None
    if path.exists():
        with open(path, encoding="utf-8") as file:
            manifest = json.load(file)

    return manifest


def write_manifest(path: Path, manifest: dict[str, Any]) -> None:
    """
    Write a seed's manifest.json, so it is never left half written.

    Write to a file next to it (path.with_suffix(".json.tmp")), then
    os.replace it onto path: a crash mid-write leaves the old manifest whole,
    and the resume depends on it.

    Windows refuses the replace (PermissionError, WinError 5) while another
    program, such as a virus scanner, has either file open, and the two
    writes at the end of run_seed are milliseconds apart. So the replace is
    tried up to MANIFEST_REPLACE_TRIES times, MANIFEST_REPLACE_WAIT seconds
    apart, before the error is raised.

    Parameters:
        path: The manifest's path. Its folder is made if missing.
        manifest: The manifest.

    Raises:
        PermissionError: If every try is refused.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    with open(temporary, "w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=2)

    for attempt in range(MANIFEST_REPLACE_TRIES):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            if attempt == MANIFEST_REPLACE_TRIES - 1:
                raise
            time.sleep(MANIFEST_REPLACE_WAIT)


def prior_steps(checkpoint: Path) -> tuple[int, Optional[str]]:
    """
    The steps a checkpoint has already trained for, so a seed that starts
    from it is charged for them against total_steps.

    The checkpoint's own run trained for the step in its file name
    (model_s<step>.pt). When that run is a stage of a curriculum seed (its
    folder's parent holds a manifest.json with an entry whose folder has the
    same name as the run's), the stages before that entry trained too, and
    so did any checkpoint that seed itself started from (the manifest's
    start_from.steps_used). Folders are matched by name, not by path, so a
    seed folder copied from another PC still counts.

    Parameters:
        checkpoint: The checkpoint file, absolute.

    Returns:
        (steps, source):
            - (start_from steps + the earlier entries' steps_used + the file
              name's step, SOURCE_MANIFEST) when a manifest entry matches;
            - (the file name's step, SOURCE_CHECKPOINT_NAME) otherwise, when
              the name fits CHECKPOINT_NAME_PATTERN;
            - (0, None) when it does not (a renamed file).
    """
    name_match = CHECKPOINT_NAME_PATTERN.fullmatch(checkpoint.name)

    if not name_match:
        return 0, None

    name_steps = int(name_match.group(1))

    run = checkpoint.parent.parent
    manifest_path = run.parent / MANIFEST_NAME

    # if the manifest exists, check for a matching entry
    if manifest_path.exists():
        manifest = load_manifest(manifest_path)
        if manifest and "stages" in manifest:
            steps_used = 0
            for entry in manifest["stages"]:
                if Path(entry["folder"]).name == run.name:
                    start_from_steps = manifest.get("start_from", {}).get(
                        "steps_used", 0
                    )
                    return start_from_steps + steps_used + name_steps, SOURCE_MANIFEST
                steps_used += entry.get("steps_used", 0)

    # No manifest, or no entry for this run: only the file name is known.
    return name_steps, SOURCE_CHECKPOINT_NAME


def resolve_start(curriculum: Curriculum, start_from: StartFrom, root: Path) -> dict:
    """
    Check a StartFrom against the curriculum and the files, and give the
    manifest's start_from record.

    Parameters:
        curriculum: The curriculum.
        start_from: The checkpoint and stage from the command line.
        root: The folder the driver runs in; a relative checkpoint is
            relative to it.

    Returns:
        dict: {"stage": the stage's name, "checkpoint": the checkpoint's
        absolute path with forward slashes (resolved), "steps_used" and
        "source": from prior_steps}.

    Raises:
        ValueError: If no stage of the curriculum has that name.
        FileNotFoundError: If the checkpoint file does not exist.
    """

    stage_names = [stage.name for stage in curriculum.stages]
    if start_from.stage not in stage_names:
        raise ValueError(
            f"stage {start_from.stage} is not in the curriculum; "
            f"valid stages are: {', '.join(stage_names)}"
        )

    # Resolve the checkpoint path relative to root, and check it exists.
    checkpoint = (root / start_from.checkpoint).resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"checkpoint file {checkpoint} does not exist")

    # Read the checkpoint's prior steps and source (manifest or file name).
    steps, source = prior_steps(checkpoint)
    return {
        "stage": start_from.stage,
        "checkpoint": checkpoint.as_posix(),
        "steps_used": steps,
        "source": source,
    }


def start_of(
    manifest: dict[str, Any],
    curriculum: Curriculum,
    start_from: Optional[StartFrom],
    root: Path,
) -> Optional[dict]:
    """
    Where a seed starts: None for stage 1 from scratch, otherwise the
    manifest's start_from record (resolve_start's dict).

    A new manifest (no stages yet) takes start_from's record, which is then
    written with it. A manifest that already has a record keeps it, so a
    rerun resumes without --start-from; one given again must name the same
    stage and checkpoint.

    Parameters:
        manifest: The seed's manifest, new or loaded. Changed in place: a new
            record goes under manifest["start_from"].
        curriculum: The curriculum.
        start_from: From the command line, or None.
        root: The folder the driver runs in.

    Returns:
        dict or None: The record, or None when neither start_from nor the
        manifest has one.

    Raises:
        ValueError: If start_from is given for a manifest that already holds
            stages but no record (the seed started from scratch), or for one
            whose record names another stage or checkpoint.
        From resolve_start.
    """
    if start_from is None and "start_from" not in manifest:
        # A seed from scratch: the driver's normal path.
        return None

    # If start_from is None, get the
    # record from the manifest.
    recorded = manifest.get("start_from")
    if start_from is None:
        return recorded

    given = resolve_start(curriculum, start_from, root)

    # if no record yet, but the manifest already has stages, raise ValueError
    if recorded is None and manifest["stages"]:
        raise ValueError(
            "manifest already has stages but no start_from record; "
            "this seed started from scratch: use a new curriculum name"
        )

    # if a record exists, check that it matches the given start_from
    if recorded is not None:
        if (
            recorded["stage"] != given["stage"]
            or recorded["checkpoint"] != given["checkpoint"]
        ):
            raise ValueError(
                f"manifest start_from record {recorded} differs from "
                f"given start_from {given}"
            )
        return recorded

    # if no record exists, store the given start_from in the manifest
    manifest["start_from"] = given
    return given


def run_command(command: list[str], cwd: Path) -> None:
    """
    The default Runner: run the command in cwd and raise if it fails.

    Parameters:
        command: The command (build_command).
        cwd: The folder to run it in.

    Raises:
        subprocess.CalledProcessError: If the command exits with an error.
    """
    subprocess.run(command, cwd=cwd, check=True)


def run_seed(
    curriculum: Curriculum,
    algorithm: str,
    seed: int,
    root: Path = REPO_ROOT,
    dry_run: bool = False,
    runner: Runner = run_command,
    out: Callable[[str], None] = print,
    start_from: Optional[StartFrom] = None,
) -> dict[str, Any]:
    """
    Train one seed through the curriculum, or print its commands.

    With start_from (or a manifest that recorded one, start_of), the seed
    starts at that stage: the stages before it are not run and print
    nothing, the first stage run loads the start checkpoint, and the
    checkpoint's prior steps count against the budget. One line comes first,
    "# seed <seed>: starting at stage <k>_<name> from <checkpoint>, <steps>
    steps before it (<source>)". The manifest's "stages" then holds only the
    stages from that one on, and "start_from" holds the record.

    Each stage in turn:
        - If the manifest already holds it, it is skipped: its steps count
          against the budget and its checkpoint is the next stage's
          load_path.
        - Otherwise its cap comes from step_cap. A cap of 0 ends the seed
          (status budget_spent).
        - Its command is printed as a comment line, "# seed <seed>, stage
          <k>_<name>, cap <cap> steps", and the command itself on the next
          line (subprocess.list2cmdline). A skipped stage prints one comment
          line, "# seed <seed>, stage <k>_<name>: finished, <steps> steps,
          passed <passed>".
        - With dry_run nothing runs: the stage counts as using its whole cap
          and its checkpoint is DRY_RUN_CHECKPOINT.
        - Otherwise a leftover folder from a run that did not finish (it
          exists but the manifest does not hold the stage) is renamed to
          <folder>_incomplete<n> (n from 1, the first free name), never
          deleted. Then the runner runs the command, read_gate reads the
          result and the stage is added to the manifest, which is written at
          once.
        - A stage whose gate failed (passed is False) ends the seed when
          on_cap is "stop" (status stopped_at_cap). passed None (no gate)
          never does.

    The manifest (seed_dir / MANIFEST_NAME):
        {"curriculum": name, "config": the file's settings as loaded
         (dataclasses.asdict), "algorithm": algorithm, "seed": seed,
         "status": one of the STATUS_ values,
         "start_from": start_of's record (only for a seed that started from a
                       checkpoint),
         "stages": [{"stage": name, "folder": run_dir with forward slashes,
                     "step_cap": cap, "steps_used": ..., "passed": ...,
                     "means": ..., "checkpoint": ..., "git": git_commit(root)
                     taken just before the stage ran}, ...]}

    Parameters:
        curriculum: The curriculum.
        algorithm: The algorithm config's name.
        seed: The seed.
        root: The folder commands run in and every path is relative to (the
            repo root; tests pass a temporary folder).
        dry_run: Print the commands and run nothing. Nothing is written.
        runner: Runs one command (run_command; tests pass a fake).
        out: Where the printed lines go.
        start_from: The checkpoint and stage to start from, or None.

    Returns:
        dict: The manifest as it ends. With dry_run, the manifest a real run
        would build from here on (not written).

    Raises:
        ValueError: If the manifest's stages do not match the file's first
            stages by name, or its config differs from the file's settings
            (the file changed under a run: use a new name).
        subprocess.CalledProcessError: From the runner, if a run fails. The
            manifest keeps every stage before it, so a rerun resumes.
        FileNotFoundError: From read_gate, if a run wrote no gate.json.
    """
    manifest_path = root / seed_dir(curriculum, algorithm, seed) / MANIFEST_NAME
    manifest = load_manifest(manifest_path)
    if manifest is None:
        manifest = {
            "curriculum": curriculum.name,
            "config": dataclasses.asdict(curriculum),
            "algorithm": algorithm,
            "seed": seed,
            "status": STATUS_RUNNING,
            "stages": [],
        }

    # Where the seed starts: None from scratch, else the start_from record.
    start = start_of(manifest, curriculum, start_from, root)
    if start is not None and not dry_run:
        write_manifest(manifest_path, manifest)

    if start is not None:
        first = [stage.name for stage in curriculum.stages].index(start["stage"])
        steps_used = start["steps_used"]
        load_path = start["checkpoint"]

        out(
            f"# seed {seed}: starting at stage {first + 1}_{start['stage']} "
            f"from {load_path}, {steps_used} steps before it "
            f"({start['source']})"
        )

    else:
        first = 0
        steps_used = 0
        load_path = None

    # The stages the manifest holds must be the file's stages from the start
    # stage on (the first stage for a seed from scratch).
    entries = manifest["stages"]
    done_names = [entry["stage"] for entry in entries]
    file_names = [stage.name for stage in curriculum.stages]
    if done_names != file_names[first : first + len(done_names)]:
        raise ValueError(
            f"the manifest's stages {done_names} are not the first stages of "
            f"the file {file_names}: the file changed under a run, so give "
            "the curriculum a new name"
        )

    # The manifest is what the report cites, so its config must be the one
    # every stage ran with. A resume after any edit to the file (an override,
    # a gate, the budget) would otherwise run under settings the manifest
    # does not show.
    if manifest["config"] != dataclasses.asdict(curriculum):
        raise ValueError(
            f"the curriculum file's settings differ from the ones in "
            f"{manifest_path}, which this seed started with: the file changed "
            "under a run, so give the curriculum a new name"
        )

    # Recomputed on every pass, never trusted from the old manifest.
    manifest["status"] = STATUS_RUNNING
    status = STATUS_DONE

    # For each stage, either skip it (the manifest already holds it) or run it
    for index, stage in enumerate(curriculum.stages):
        if index < first:
            continue  # skip stages before the start_from stage

        folder = run_dir(curriculum, algorithm, seed, index)
        label = f"# seed {seed}, stage {folder.name}"

        if index - first < len(entries):
            # Finished on an earlier pass: skip it.
            entry = entries[index - first]
            out(
                f"{label}: finished, {entry['steps_used']} steps, "
                f"passed {entry['passed']}"
            )
        else:
            # get the stage's step cap, which may be 0 if the budget is spent
            cap = step_cap(curriculum, index, steps_used)
            if cap == 0:
                status = STATUS_BUDGET_SPENT
                break

            # Build the command and run it (or dry-run).
            command = build_command(curriculum, algorithm, seed, index, cap, load_path)
            out(f"{label}, cap {cap} steps")
            out(subprocess.list2cmdline(command))

            if dry_run:
                # Nothing runs: pretend the stage used its whole cap.
                entry = {
                    "stage": stage.name,
                    "folder": folder.as_posix(),
                    "step_cap": cap,
                    "steps_used": cap,
                    "passed": None,
                    "means": None,
                    "checkpoint": DRY_RUN_CHECKPOINT.format(folder=folder.name),
                    "git": None,
                }
                entries.append(entry)
            else:
                move_aside(root / folder)
                git = git_commit(root)
                runner(command, root)
                gate = read_gate(root, folder)
                entry = {
                    "stage": stage.name,
                    "folder": folder.as_posix(),
                    "step_cap": cap,
                    "steps_used": gate["steps_used"],
                    "passed": gate["passed"],
                    "means": gate["means"],
                    "checkpoint": gate["checkpoint"],
                    "git": git,
                }
                entries.append(entry)
                write_manifest(manifest_path, manifest)

        steps_used += entry["steps_used"]
        load_path = entry["checkpoint"]

        # A failed gate ends the seed only with on_cap stop. passed None (no
        # gate) never does.
        if entry["passed"] is False and curriculum.on_cap == "stop":
            status = STATUS_STOPPED_AT_CAP
            break

    manifest["status"] = status
    if not dry_run:
        write_manifest(manifest_path, manifest)
    return manifest


def move_aside(folder: Path) -> None:
    """
    Rename a leftover folder from a run that did not finish to
    <folder>_incomplete<n> (n from 1, the first free name), so it is never
    deleted. Does nothing when the folder does not exist.

    Parameters:
        folder: The stage's folder.
    """
    if not folder.exists():
        return
    n = 1
    while folder.with_name(f"{folder.name}_incomplete{n}").exists():
        n += 1
    folder.rename(folder.with_name(f"{folder.name}_incomplete{n}"))


def build_parser() -> argparse.ArgumentParser:
    """
    The command line: python -m heist_env.curriculum --help.

    Returns:
        argparse.ArgumentParser: --algorithm (required), --config (default
        DEFAULT_CONFIG), --seeds (default: the file's), --dry-run.
    """
    parser = argparse.ArgumentParser(
        prog="python -m heist_env.curriculum",
        description="Train each seed through every stage of a curriculum file.",
    )
    parser.add_argument(
        "--algorithm",
        required=True,
        help="algorithm config name, e.g. heist_maa2c or heist_ia2c",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help="curriculum file (default: configs/curriculum/heist.yaml)",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        help="seeds to train (default: the file's seeds)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print the commands and run nothing",
    )
    parser.add_argument(
        "--start-from",
        type=Path,
        metavar="CHECKPOINT",
        help="checkpoint (model_s<step>.pt) the --start-stage stage loads; "
        "the stages before it are not run. Needs --start-stage and one seed",
    )
    parser.add_argument(
        "--start-stage",
        metavar="STAGE",
        help="name of the first stage to run, with --start-from",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """
    Run the curriculum from the command line.

    Seeds run one after another (two training jobs at once run out of
    Windows paging file; see the README).

    Parameters:
        argv: The arguments, without the program name. None reads sys.argv.

    Returns:
        int: 0, the exit code.
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    curriculum = load_curriculum(args.config)
    seeds = args.seeds if args.seeds is not None else curriculum.seeds

    start_from = None
    if (args.start_from is None) != (args.start_stage is None):
        parser.error("--start-from and --start-stage must be given together")
    if args.start_from is not None:
        if len(seeds) != 1:
            parser.error(
                "--start-from and --start-stage require exactly one seed, "
                f"but got {len(seeds)} seeds"
            )
        start_from = StartFrom(args.start_from, args.start_stage)

    for seed in seeds:
        run_seed(
            curriculum,
            args.algorithm,
            seed,
            dry_run=args.dry_run,
            start_from=start_from,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
