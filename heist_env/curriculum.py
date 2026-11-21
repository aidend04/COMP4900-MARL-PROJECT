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

Folders, relative to the repo root:

    outputs/curriculum/<name>/<algorithm>/seed<seed>/manifest.json
    outputs/curriculum/<name>/<algorithm>/seed<seed>/<k>_<stage>/   (k from 1)

Each stage folder is that stage's hydra.run.dir: config.yaml, results.csv,
gate.json, checkpoints/.
"""

import argparse
import subprocess
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import yaml  # noqa: F401  (load_curriculum, load_manifest)

REPO_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_CONFIG = REPO_ROOT / "configs" / "curriculum" / "heist.yaml"

# run.py and the config folder, relative to the folder the commands run in.
RUN_PY = "codebase/marlbase/run.py"
CONFIG_DIR = "configs"

# Where every curriculum's folders go, relative to the same folder.
OUTPUT_ROOT = Path("outputs") / "curriculum"

MANIFEST_NAME = "manifest.json"
GATE_NAME = "gate.json"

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

# A gate bound's operator -> the key Gate (codebase utils/gate.py) takes.
OPERATORS = {">=": "at_least", "<=": "at_most"}

# The prefix a gate key's last part starts with: heist/mean_win is the CSV's
# name for the mean of the episode metric heist/win.
MEAN_PREFIX = "mean_"

ON_CAP_CHOICES = ("continue", "stop")

# A seed's manifest status.
STATUS_RUNNING = "running"
STATUS_DONE = "done"  # every stage ran
STATUS_STOPPED_AT_CAP = "stopped_at_cap"  # on_cap: stop, and a gate failed
STATUS_BUDGET_SPENT = "budget_spent"  # no steps left for the next stage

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
        gate: Gate key -> bound as written in the file ("heist/mean_win" ->
            ">= 0.95"), or None for no gate.
    """

    name: str
    max_steps: Optional[int]
    overrides: dict[str, Any]
    gate: Optional[dict[str, str]]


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
        gate_window: Environment steps each gate averages over.
        last_stage_gets_rest: Whether the last stage's cap is the whole
            budget left (its max_steps, if any, is ignored).
        common: Hydra override key -> value for every stage.
        stages: The stages, in order. At least one.
    """

    name: str
    total_steps: int
    seeds: list[int]
    on_cap: str
    gate_window: int
    last_stage_gets_rest: bool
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
            key, no stages, two stages with one name, on_cap not in
            ON_CAP_CHOICES, total_steps or gate_window not above 0, a stage
            other than the last without max_steps (or the last without one
            while last_stage_gets_rest is false), the max_steps of every
            stage but the last adding up to total_steps or more (the last
            stage could get no steps), a DRIVER_KEYS key in common or a
            stage's overrides, or a gate parse_gate refuses.
    """
    # TODO (Ethan, 1.6):
    # 1. yaml.safe_load the file (encoding="utf-8"). Check the top-level keys
    #    are exactly name, total_steps, seeds, on_cap, gate_window,
    #    last_stage_gets_rest, common, stages: a typo such as "gate_windw"
    #    would otherwise be dropped without a word.
    # 2. YAML reads 9.0e+7 as a float. Turn total_steps, gate_window and each
    #    max_steps into an int, after checking it is a whole number (int(x)
    #    == x), so 1.5e+7 is fine and 1.5 is not.
    # 3. Build one Stage per entry. overrides defaults to {} and gate to None
    #    when the key is missing. Check names are unique.
    # 4. Check each rule in the Raises list. For the budget rule, sum
    #    max_steps over stages[:-1] and compare with total_steps.
    # 5. Call parse_gate on every stage's gate, only to raise early on a bad
    #    one (the Stage keeps the gate as written).
    # 6. Check no key in common or any stage's overrides is in DRIVER_KEYS.
    # Gotcha: bool is a subclass of int, so check the type of
    # last_stage_gets_rest with isinstance(x, bool), not int.
    raise NotImplementedError


def parse_gate(gate: Optional[dict[str, str]], window: int) -> Optional[dict[str, Any]]:
    """
    Turn a stage's gate, as the curriculum file writes it, into the
    algorithm.stop_when value the run's Gate reads (codebase utils/gate.py).

    {"heist/mean_win": ">= 0.95", "heist/mean_alarm_trips": "<= 0.1"} with a
    window of 1,000,000 becomes
        {"window": 1000000, "min_steps": 0, "conditions": [
            {"metric": "heist/win", "at_least": 0.95},
            {"metric": "heist/alarm_trips", "at_most": 0.1}]}

    min_steps is 0 because Gate already waits for a full window.

    Parameters:
        gate: Gate key -> bound, or None.
        window: The curriculum's gate_window.

    Returns:
        dict or None: The stop_when value, or None when gate is None.

    Raises:
        ValueError: If gate is an empty dict, a key's last part does not
            start with MEAN_PREFIX, or a bound is not an operator from
            OPERATORS followed by a number. The message names the key.
    """
    # TODO (Ethan, 1.6):
    # 1. None -> None. {} -> ValueError (write null for no gate).
    # 2. For each key, split off the last "/" part. It must start with
    #    MEAN_PREFIX; drop the prefix to get the metric
    #    ("heist/mean_win" -> "heist/win").
    # 3. Each bound is an operator and a number, with or without a space
    #    between: ">= 0.95" and ">=0.95" both work. Strip, take the first two
    #    characters as the operator, look it up in OPERATORS, and float() the
    #    rest. A failed float() is a ValueError already; re-raise it with the
    #    stage's key in the message.
    # 4. Keep the conditions in the file's order (dicts keep insertion order).
    raise NotImplementedError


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
    """
    # TODO (Ethan, 1.6):
    # 1. Write a helper that formats one value: True/False -> "true"/"false",
    #    None -> "null", int and float -> str(value), str -> the string,
    #    dict -> "{k:v,...}" and list -> "[v,...]" by calling itself on
    #    each item.
    # 2. Return f"{key}={helper(value)}".
    # Gotcha: check bool before int, since isinstance(True, int) is True.
    # Hydra parses heist/win and C:/Users/... without quotes (checked with
    # its OverridesParser), so strings need no quoting.
    raise NotImplementedError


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
    # TODO (Ethan, 1.6): one line. Each key must appear only once, since
    # Hydra refuses a key given twice on the command line.
    raise NotImplementedError


def step_cap(curriculum: Curriculum, index: int, steps_used: int) -> int:
    """
    The budget arithmetic: the most steps stage `index` may train for.

    A stage's cap is the smaller of its max_steps and the budget left,
    total_steps - steps_used. With last_stage_gets_rest the last stage's cap
    is the whole budget left. A run can go a little past its cap, since it
    stops only after a whole rollout, so steps_used can exceed total_steps:
    the cap is then 0, never negative.

    With the default file and every earlier stage at its cap, the last stage
    gets 9e7 - 8.5e7 = 5e6 steps.

    Parameters:
        curriculum: The curriculum.
        index: The stage's position in curriculum.stages, from 0.
        steps_used: The steps the earlier stages used, from their gate.json.

    Returns:
        int: The cap, 0 or more. 0 means the budget is spent.
    """
    # TODO (Ethan, 1.6):
    # 1. left = max(curriculum.total_steps - steps_used, 0).
    # 2. The last stage with last_stage_gets_rest -> left.
    # 3. Otherwise min(stage.max_steps, left). load_curriculum has made sure
    #    max_steps is set in that case.
    raise NotImplementedError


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
    # TODO (Ethan, 1.6): one line, using seed_dir.
    raise NotImplementedError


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
    # TODO (Ethan, 1.6): one line.
    raise NotImplementedError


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
        algorithm.stop_when=<parse_gate of the stage's gate, or null>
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
    # TODO (Ethan, 1.6):
    # 1. Start with [python, RUN_PY, "--config-dir", CONFIG_DIR, "+env=heist",
    #    f"+algorithm={algorithm}"], then seed.
    # 2. Add format_override for each stage_overrides item, then the four
    #    driver keys in the order above.
    # 3. Use run_dir(...).as_posix() so the command reads the same on
    #    Windows and Linux.
    raise NotImplementedError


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
    # TODO (Ethan, 1.6):
    # 1. subprocess.run(["git", "rev-parse", "HEAD"], cwd=cwd,
    #    capture_output=True, text=True, check=True).stdout.strip().
    # 2. dirty = the output of ["git", "status", "--porcelain"] is not empty.
    raise NotImplementedError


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
    # TODO (Ethan, 1.6):
    # 1. json.load root / folder / GATE_NAME (add `import json` up top).
    # 2. gate.json's checkpoint is relative to the run's folder (Hydra had
    #    changed into it). Make it absolute: (root / folder / checkpoint)
    #    .resolve(), check it exists, and use .as_posix(), the form
    #    load_path takes.
    raise NotImplementedError


def load_manifest(path: Path) -> Optional[dict[str, Any]]:
    """
    Read a seed's manifest.json, or None when there is none yet.

    Parameters:
        path: The manifest's path.

    Returns:
        dict or None: The manifest (layout in run_seed).
    """
    # TODO (Ethan, 1.6): two lines; json.load with encoding="utf-8".
    raise NotImplementedError


def write_manifest(path: Path, manifest: dict[str, Any]) -> None:
    """
    Write a seed's manifest.json, so it is never left half written.

    Write to a file next to it (path.with_suffix(".json.tmp")), then
    os.replace it onto path: a crash mid-write leaves the old manifest whole,
    and the resume depends on it.

    Parameters:
        path: The manifest's path. Its folder is made if missing.
        manifest: The manifest.
    """
    # TODO (Ethan, 1.6): mkdir(parents=True, exist_ok=True), json.dump with
    # indent=2, then os.replace.
    raise NotImplementedError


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
) -> dict[str, Any]:
    """
    Train one seed through the curriculum, or print its commands.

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

    Returns:
        dict: The manifest as it ends. With dry_run, the manifest a real run
        would build from here on (not written).

    Raises:
        ValueError: If the manifest's stages do not match the file's first
            stages by name (the file changed under a run: use a new name).
        subprocess.CalledProcessError: From the runner, if a run fails. The
            manifest keeps every stage before it, so a rerun resumes.
        FileNotFoundError: From read_gate, if a run wrote no gate.json.
    """
    # TODO (Ethan, 1.6):
    # 1. manifest_path = root / seed_dir(...) / MANIFEST_NAME. load_manifest;
    #    if None, start a new one with status STATUS_RUNNING and no stages.
    #    Check its stages' names match the first stages of the file.
    # 2. Loop over the stages with their index, keeping steps_used (sum of
    #    the stages so far) and load_path (the last stage's checkpoint, None
    #    at the start).
    # 3. For a stage the manifest holds: print the finished line, add its
    #    steps_used, set load_path, then apply the on_cap rule (a resumed
    #    seed that had stopped stays stopped).
    # 4. Otherwise: cap via step_cap (0 -> status budget_spent, stop the
    #    loop); build_command; print the two lines; then dry run or real run
    #    as in the list above. Real run: take git_commit(root) first, then
    #    runner(command, root), then read_gate, append the entry and
    #    write_manifest.
    # 5. After the loop, set status to done unless it was set to
    #    stopped_at_cap or budget_spent; write the manifest unless dry_run.
    # Gotcha: status must be recomputed on every pass (not trusted from the
    # old manifest), so a rerun after a crash ends as done.
    raise NotImplementedError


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
    # TODO (Ethan, 1.6): build_parser().parse_args(argv), load_curriculum,
    # then run_seed for each seed (args.seeds, or the file's), passing
    # dry_run. Return 0.
    raise NotImplementedError


if __name__ == "__main__":
    sys.exit(main())
