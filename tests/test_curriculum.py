"""
Tests for the curriculum driver (heist_env/curriculum.py, roadmap step 1.6).

Done when: --dry-run on a two-stage file prints the two expected commands, and
a real two-stage run chains them. The dry run is
test_dry_run_prints_the_two_expected_commands; the real run is
test_real_two_stage_run_chains_the_stages (marked slow). The rest cover the
budget arithmetic, the commands, the manifest and the resume, with a fake
runner that writes the gate.json and checkpoint a real run would.
"""

import json
import shutil
import subprocess
import sys
import uuid
from pathlib import Path

import pytest
import yaml

from heist_env import curriculum as cur
from heist_env.curriculum import Curriculum, Stage

REPO_ROOT = Path(__file__).resolve().parents[1]

ALGORITHM = "heist_maa2c"

FAKE_GIT = {"commit": "a" * 40, "dirty": False}

# The two-stage file the done-when check uses.
TWO_STAGE = {
    "name": "two_stage_test",
    "total_steps": 3.0e6,
    "seeds": [7],
    "on_cap": "continue",
    "gate_window": 1.0e5,
    "gate_min_steps": 2.0e5,
    "last_stage_gets_rest": True,
    "last_stage_min_steps": 1.0e6,
    "common": {"env.rewards.alarm_triggered": -0.125},
    "stages": [
        {
            "name": "first",
            "max_steps": 1.0e6,
            "overrides": {"env.map": "baseline", "env.guard": False},
            "gate": [{"metric": "heist/win", "at_least": 0.95}],
        },
        {
            "name": "second",
            "overrides": {"env.guard": False, "algorithm.entropy_coef": 0.01},
            "gate": None,
        },
    ],
}

PREFIX = [
    sys.executable,
    "codebase/marlbase/run.py",
    "--config-dir",
    "configs",
    "+env=heist",
    f"+algorithm={ALGORITHM}",
    "seed=7",
]

FIRST_COMMAND = PREFIX + [
    "env.rewards.alarm_triggered=-0.125",
    "env.map=baseline",
    "env.guard=false",
    "algorithm.total_steps=1000000",
    "algorithm.stop_when={window:100000,min_steps:200000,"
    "conditions:[{metric:heist/win,at_least:0.95}]}",
    "algorithm.load_path=null",
    "hydra.run.dir=outputs/curriculum/two_stage_test/heist_maa2c/seed7/1_first",
]

SECOND_DIR = "outputs/curriculum/two_stage_test/heist_maa2c/seed7/2_second"


def second_command(cap, load_path):
    """
    The second stage's command, for a cap and a load_path.
    """
    return PREFIX + [
        "env.rewards.alarm_triggered=-0.125",
        "env.guard=false",
        "algorithm.entropy_coef=0.01",
        f"algorithm.total_steps={cap}",
        "algorithm.stop_when=null",
        f"algorithm.load_path={load_path}",
        f"hydra.run.dir={SECOND_DIR}",
    ]


def write_curriculum(tmp_path, data, name="curriculum.yaml"):
    """
    Write a curriculum file and return its path.
    """
    path = tmp_path / name
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return path


def changed(**changes):
    """
    A copy of TWO_STAGE with top-level keys changed.
    """
    data = json.loads(json.dumps(TWO_STAGE))
    data.update(changes)
    return data


def removed(key):
    """
    A copy of TWO_STAGE without one top-level key.
    """
    data = json.loads(json.dumps(TWO_STAGE))
    del data[key]
    return data


def gate_of(gate):
    """
    A copy of TWO_STAGE whose first stage has this gate.
    """
    return changed_stage(0, gate=gate)


def changed_stage(index, **changes):
    """
    A copy of TWO_STAGE with one stage's keys changed (None removes a key).
    """
    data = json.loads(json.dumps(TWO_STAGE))
    for key, value in changes.items():
        if value is None:
            data["stages"][index].pop(key, None)
        else:
            data["stages"][index][key] = value
    return data


@pytest.fixture
def two_stage(tmp_path):
    """
    Fixture for the loaded two-stage curriculum.
    """
    return cur.load_curriculum(write_curriculum(tmp_path, TWO_STAGE))


@pytest.fixture(autouse=True)
def fake_git(monkeypatch, request):
    """
    Fixture that swaps git_commit for a fixed answer, since the tests' root is
    a temporary folder with no repo. Tests marked real_git keep the real one.
    """
    if "real_git" not in request.keywords:
        monkeypatch.setattr(cur, "git_commit", lambda cwd: dict(FAKE_GIT))


def overrides_of(command):
    """
    The key=value arguments of a command, as a dict.
    """
    return dict(arg.split("=", 1) for arg in command if "=" in arg)


class FakeRunner:
    """
    Stands in for run.py: records each command and writes the gate.json and
    checkpoint the run would, in the command's hydra.run.dir.

    Attributes:
        root: The folder commands run in.
        steps: Folder name (e.g. "1_first") -> steps the run uses. Missing:
            the run uses its whole cap.
        passed: Folder name -> the gate result. Missing: True with a gate,
            None without.
        fail: Folder names whose run fails (raises CalledProcessError).
        commands: Every command run, in order.
    """

    def __init__(self, root, steps=None, passed=None, fail=()):
        self.root = root
        self.steps = steps or {}
        self.passed = passed or {}
        self.fail = set(fail)
        self.commands = []

    def __call__(self, command, cwd):
        assert Path(cwd) == self.root
        self.commands.append(command)
        overrides = overrides_of(command)
        folder = self.root / overrides["hydra.run.dir"]
        name = folder.name
        if name in self.fail:
            folder.mkdir(parents=True, exist_ok=True)
            raise subprocess.CalledProcessError(1, command)

        steps = self.steps.get(name, int(overrides["algorithm.total_steps"]))
        has_gate = overrides["algorithm.stop_when"] != "null"
        passed = self.passed.get(name, True if has_gate else None)
        checkpoint = f"checkpoints/model_s{steps}.pt"
        (folder / "checkpoints").mkdir(parents=True, exist_ok=True)
        (folder / checkpoint).write_bytes(b"model")
        gate = {
            "steps": steps,
            "passed": passed,
            "means": {"heist/win": 0.5} if has_gate else None,
            "checkpoint": checkpoint,
        }
        (folder / "gate.json").write_text(json.dumps(gate), encoding="utf-8")

    def load_paths(self):
        """
        Each command's algorithm.load_path, in order.
        """
        return [overrides_of(c)["algorithm.load_path"] for c in self.commands]


def checkpoint_of(root, folder, steps):
    """
    The absolute checkpoint path read_gate gives for a fake run.
    """
    return (root / folder / f"checkpoints/model_s{steps}.pt").resolve().as_posix()


def manifest_path(root, curriculum, seed=7):
    """
    A seed's manifest path.
    """
    return root / cur.seed_dir(curriculum, ALGORITHM, seed) / cur.MANIFEST_NAME


def command_lines(lines):
    """
    The printed lines that are commands (not # comments).
    """
    return [line for line in lines if not line.startswith("#")]


# --- The curriculum file -------------------------------------------------------


def test_default_file_loads():
    """
    configs/curriculum/heist.yaml loads with its nine stages in order and
    every step count an int.
    """
    curriculum = cur.load_curriculum(cur.DEFAULT_CONFIG)
    assert curriculum.name == "nine_stage_v2"
    assert curriculum.total_steps == 110_000_000
    assert isinstance(curriculum.total_steps, int)
    assert curriculum.gate_window == 1_000_000
    assert isinstance(curriculum.gate_window, int)
    assert curriculum.gate_min_steps == 1_000_000
    assert isinstance(curriculum.gate_min_steps, int)
    assert curriculum.seeds == [1, 2, 3, 4, 5]
    assert curriculum.on_cap == "continue"
    assert curriculum.last_stage_gets_rest is True
    assert curriculum.last_stage_min_steps == 5_000_000
    assert isinstance(curriculum.last_stage_min_steps, int)
    assert [stage.name for stage in curriculum.stages] == [
        "steal_and_return",
        "hold",
        "random_maps",
        "one_hall_alarm",
        "two_hall_alarms",
        "guard_blind",
        "guard_slow",
        "guard_spec",
        "full",
    ]
    assert curriculum.stages[2].max_steps == 15_000_000
    assert all(isinstance(stage.max_steps, int) for stage in curriculum.stages[:-1])
    assert curriculum.stages[-1].max_steps is None
    assert curriculum.stages[-1].gate is None
    assert curriculum.common == {
        "env.rewards.alarm_triggered": -0.125,
        "algorithm.entropy_coef": 0.01,
        "env.rewards.caught": -1,
        "env.rewards.timeout": -1,
        "env.rewards.steal": 0.5,
        "env.guard_patrol_move_probability": 0.5,
    }


def test_default_file_gates_all_build():
    """
    Every gate in the default file becomes a stop_when value with the file's
    window and min_steps, and each metric is one a finished Heist episode
    holds (heist_env/metrics.py).
    """
    curriculum = cur.load_curriculum(cur.DEFAULT_CONFIG)
    known = {"heist/win", "heist/holds", "heist/alarm_trips"}
    for stage in curriculum.stages[:-1]:
        gate = cur.stop_when(curriculum, stage)
        assert gate["window"] == 1_000_000
        assert gate["min_steps"] == 1_000_000
        for condition in gate["conditions"]:
            assert condition["metric"] in known


@pytest.mark.parametrize(
    "path",
    sorted((REPO_ROOT / "configs" / "curriculum").glob("*.yaml")),
    ids=lambda path: path.name,
)
def test_every_curriculum_file_loads(path):
    """
    Every file in configs/curriculum/ loads, so none is left in an older
    layout the driver no longer reads.
    """
    curriculum = cur.load_curriculum(path)
    assert curriculum.stages


def test_default_file_commands_are_valid_hydra_overrides():
    """
    Every override the default file gives, for every stage, parses with
    Hydra's own override parser, so no run fails on a malformed argument.
    """
    parser_module = pytest.importorskip("hydra.core.override_parser.overrides_parser")
    parser = parser_module.OverridesParser.create()
    curriculum = cur.load_curriculum(cur.DEFAULT_CONFIG)
    load_path = (REPO_ROOT / "outputs" / "x" / "model_s1.pt").as_posix()
    for index in range(len(curriculum.stages)):
        command = cur.build_command(
            curriculum, ALGORITHM, 1, index, 1_000_000, load_path
        )
        overrides = [arg for arg in command if "=" in arg and arg[0] != "+"]
        parsed = parser.parse_overrides(overrides)
        keys = [override.key_or_group for override in parsed]
        assert len(keys) == len(set(keys)), "a key given twice"


@pytest.mark.parametrize(
    "data, match",
    [
        (changed(on_cap="skip"), "on_cap"),
        (changed(total_steps=0), "total_steps"),
        (changed(gate_window=0), "gate_window"),
        (changed(gate_min_steps=-1), "gate_min_steps"),
        (changed(gate_min_steps=1.5), "gate_min_steps"),
        (removed("gate_min_steps"), "gate_min_steps"),
        (changed(total_steps=1.5), "total_steps"),
        (changed(stages=[]), "stage"),
        (changed(gate_windw=1.0e5), "gate_windw"),
        (changed(common={"seed": 3}), "seed"),
        (changed_stage(0, overrides={"algorithm.total_steps": 5}), "total_steps"),
        (changed_stage(0, overrides={"hydra.run.dir": "x"}), "hydra.run.dir"),
        (changed_stage(1, overrides={"algorithm.load_path": "x"}), "load_path"),
        (changed_stage(0, overrides={"algorithm.stop_when": None}), "stop_when"),
        (changed_stage(0, max_steps=None), "max_steps"),
        (changed_stage(0, max_steps=3.0e6), "total_steps"),
        (changed_stage(1, name="first"), "first"),
        # Gates: a list of {metric, at_least | at_most}.
        (gate_of({"heist/mean_win": ">= 0.9"}), "list of conditions"),  # old v1
        (gate_of([]), "list of conditions"),
        (gate_of(["heist/win >= 0.9"]), "mapping"),
        (gate_of([{"at_least": 0.9}]), "needs a metric"),
        (gate_of([{"metric": "", "at_least": 0.9}]), "needs a metric"),
        (gate_of([{"metric": "heist/win"}]), "heist/win needs exactly one"),
        (
            gate_of([{"metric": "heist/win", "at_least": 0.5, "at_most": 0.9}]),
            "heist/win needs exactly one",
        ),
        (gate_of([{"metric": "heist/win", "at_lest": 0.9}]), "at_lest"),
        (gate_of([{"metric": "heist/win", "at_least": ">= 0.9"}]), "at_least"),
        (gate_of([{"metric": "heist/win", "at_least": True}]), "at_least"),
        (gate_of([{"metric": "heist/mean_win", "at_least": 0.9}]), "heist/win"),
        # Review fixes: each of these got past load_curriculum before.
        (changed_stage(0, gates=[{"metric": "heist/win", "at_least": 0.9}]), "gates"),
        (changed_stage(0, max_steps=0), "max_steps"),
        (changed_stage(0, max_steps=-1.0e6), "max_steps"),
        (changed_stage(1, overrides=["env.guard=false"]), "second"),
        (changed(common=["env.guard=false"]), "common"),
        (changed_stage(0, name=None), "name"),
        # Names become folders, so each must be one plain folder name.
        (changed(name="../other"), "curriculum's name"),
        (changed(name="/tmp/prod"), "curriculum's name"),
        (changed(name="C:prod"), "curriculum's name"),
        (changed(name=""), "curriculum's name"),
        (changed(name=7), "curriculum's name"),
        (changed_stage(0, name=".."), "stage's name"),
        (changed_stage(0, name="."), "stage's name"),
        (changed_stage(1, name="a/b"), "stage's name"),
        (changed_stage(1, name="a\\b"), "stage's name"),
        (changed_stage(1, name=3), "stage's name"),
        # Non-finite numbers: nan never passes a gate, inf always or never does.
        (gate_of([{"metric": "heist/win", "at_least": float("nan")}]), "finite"),
        (gate_of([{"metric": "heist/win", "at_least": float("inf")}]), "finite"),
        (gate_of([{"metric": "heist/win", "at_most": float("-inf")}]), "finite"),
        (changed(total_steps=float("inf")), "total_steps"),
        (changed_stage(0, max_steps=float("nan")), "max_steps"),
        # The last stage's guaranteed minimum (Aiden's Nov 22 review note).
        (removed("last_stage_min_steps"), "last_stage_min_steps"),
        (changed(last_stage_min_steps=0), "last_stage_min_steps"),
        (changed(last_stage_min_steps=-1.0e6), "last_stage_min_steps"),
        (changed(last_stage_min_steps=1.5), "last_stage_min_steps"),
        (changed(last_stage_min_steps=2.5e6), "last_stage_min_steps"),
    ],
)
def test_bad_file_raises(tmp_path, data, match):
    """
    A file that breaks a rule raises ValueError naming the key at fault,
    before anything runs.
    """
    with pytest.raises(ValueError, match=match):
        cur.load_curriculum(write_curriculum(tmp_path, data))


def test_file_that_is_not_a_mapping_raises(tmp_path):
    """
    An empty file, or one holding a list, raises ValueError rather than a
    TypeError from deep inside the checks.
    """
    for text in ("", "- name: first\n"):
        path = tmp_path / "bad.yaml"
        path.write_text(text, encoding="utf-8")
        with pytest.raises(ValueError, match="mapping"):
            cur.load_curriculum(path)


def test_csv_name_without_a_slash_is_refused(tmp_path):
    """
    A CSV name with no slash (mean_win) is refused too, and the message names
    the episode metric with no stray slash.
    """
    data = gate_of([{"metric": "mean_win", "at_least": 0.9}])
    with pytest.raises(ValueError, match="episode metric, win$"):
        cur.load_curriculum(write_curriculum(tmp_path, data))


def test_last_stage_needs_max_steps_without_the_rest(tmp_path):
    """
    With last_stage_gets_rest false the last stage must say its own cap.
    """
    data = changed(last_stage_gets_rest=False)
    with pytest.raises(ValueError, match="max_steps"):
        cur.load_curriculum(write_curriculum(tmp_path, data))


def test_last_stage_minimum_met_exactly_loads(tmp_path):
    """
    A minimum equal to what the earlier caps leave (3e6 - 1e6) is allowed,
    and loads as an int.
    """
    data = changed(last_stage_min_steps=2.0e6)
    curriculum = cur.load_curriculum(write_curriculum(tmp_path, data))
    assert curriculum.last_stage_min_steps == 2_000_000
    assert isinstance(curriculum.last_stage_min_steps, int)


def test_last_stage_minimum_one_step_short_raises(tmp_path):
    """
    One step more than the earlier caps leave is refused, and the message
    names the key, total_steps and the steps the earlier stages use.
    """
    data = changed(last_stage_min_steps=2_000_001)
    with pytest.raises(ValueError, match="last_stage_min_steps") as error:
        cur.load_curriculum(write_curriculum(tmp_path, data))
    assert "total_steps" in str(error.value)
    assert "1000000" in str(error.value)


def test_last_stage_own_cap_below_the_minimum_raises(tmp_path):
    """
    With last_stage_gets_rest false, the last stage's own max_steps must
    reach the minimum too, though the budget would leave enough.
    """
    data = changed_stage(1, max_steps=5.0e5)
    data["last_stage_gets_rest"] = False
    with pytest.raises(ValueError, match="last_stage_min_steps"):
        cur.load_curriculum(write_curriculum(tmp_path, data))


def test_one_stage_file_gets_the_whole_budget(tmp_path):
    """
    With one stage there are no earlier caps, so a minimum of the whole
    budget loads.
    """
    data = changed(last_stage_min_steps=3.0e6, stages=[TWO_STAGE["stages"][1]])
    curriculum = cur.load_curriculum(write_curriculum(tmp_path, data))
    assert [stage.name for stage in curriculum.stages] == ["second"]


def test_missing_overrides_and_gate_default(tmp_path):
    """
    A stage without overrides or gate gets {} and None.
    """
    data = changed_stage(1, overrides=None, gate=None)
    curriculum = cur.load_curriculum(write_curriculum(tmp_path, data))
    assert curriculum.stages[1].overrides == {}
    assert curriculum.stages[1].gate is None


# --- Gates ---------------------------------------------------------------------


def test_stop_when_of_the_hold_stage():
    """
    The default file's hold stage gives three conditions in the file's order,
    inside the file's window and min_steps.
    """
    curriculum = cur.load_curriculum(cur.DEFAULT_CONFIG)
    hold = curriculum.stages[1]
    assert hold.name == "hold"
    assert cur.stop_when(curriculum, hold) == {
        "window": 1_000_000,
        "min_steps": 1_000_000,
        "conditions": [
            {"metric": "heist/win", "at_least": 0.95},
            {"metric": "heist/holds", "at_least": 0.8},
            {"metric": "heist/alarm_trips", "at_most": 0.1},
        ],
    }


def test_stop_when_none_and_whole_number_bound(tmp_path):
    """
    A stage with no gate gives None; a whole-number bound loads as a float,
    with metric first in each condition.
    """
    data = gate_of([{"at_least": 1, "metric": "heist/win"}])
    curriculum = cur.load_curriculum(write_curriculum(tmp_path, data))
    assert cur.stop_when(curriculum, curriculum.stages[1]) is None
    conditions = cur.stop_when(curriculum, curriculum.stages[0])["conditions"]
    assert conditions == [{"metric": "heist/win", "at_least": 1.0}]
    assert isinstance(conditions[0]["at_least"], float)
    assert list(conditions[0]) == ["metric", "at_least"]


def test_stop_when_gives_a_copy(two_stage):
    """
    Changing a stop_when value leaves the stage's gate as it was, so the
    manifest's config never picks up the change.
    """
    gate = cur.stop_when(two_stage, two_stage.stages[0])
    gate["conditions"][0]["at_least"] = 0.0
    assert two_stage.stages[0].gate == [{"metric": "heist/win", "at_least": 0.95}]


def test_stop_when_matches_the_codebase_gate(tmp_path):
    """
    A stop_when value builds the codebase's Gate without error, so the run
    will accept what the driver sends.
    """
    gate_module = pytest.importorskip("marlbase.utils.gate")
    data = gate_of(
        [
            {"metric": "heist/win", "at_least": 0.9},
            {"metric": "heist/caught", "at_most": 0.1},
        ]
    )
    curriculum = cur.load_curriculum(write_curriculum(tmp_path, data))
    gate = gate_module.Gate(**cur.stop_when(curriculum, curriculum.stages[0]))
    assert gate.metrics == ["heist/win", "heist/caught"]
    assert gate.min_steps == 200_000


# --- Overrides -----------------------------------------------------------------


@pytest.mark.parametrize(
    "key, value, expected",
    [
        ("env.guard", False, "env.guard=false"),
        ("env.guard", True, "env.guard=true"),
        ("algorithm.load_path", None, "algorithm.load_path=null"),
        ("env.rewards.alarm_triggered", -0.125, "env.rewards.alarm_triggered=-0.125"),
        ("env.hall_alarm_cap", 0, "env.hall_alarm_cap=0"),
        ("env.map", "baseline", "env.map=baseline"),
        ("a", [1, "x", False], "a=[1,x,false]"),
        (
            "algorithm.stop_when",
            {"window": 5, "conditions": [{"metric": "heist/win", "at_most": 0.5}]},
            "algorithm.stop_when={window:5,"
            "conditions:[{metric:heist/win,at_most:0.5}]}",
        ),
        # Plain paths stay unquoted; odd ones are quoted (Aiden's Nov 22 note).
        ("x", "C:/runs/a-b_c.1/model_s5.pt", "x=C:/runs/a-b_c.1/model_s5.pt"),
        ("x", "C:/runs/a[1]/m=2.pt", "x='C:/runs/a[1]/m=2.pt'"),
        ("x", "C:/My Runs/model_s5.pt", "x='C:/My Runs/model_s5.pt'"),
        ("x", "it's", "x='it\\'s'"),
        ("x", "a\\", "x='a\\\\'"),
        ("x", "a\\b", "x='a\\b'"),
        ("x", "a\\'b", "x='a\\\\\\'b'"),
        ("x", "", "x=''"),
        ("a", ["ok", "a b"], "a=[ok,'a b']"),
    ],
)
def test_format_override(key, value, expected):
    """
    Each value type is written the way Hydra reads it back.
    """
    assert cur.format_override(key, value) == expected


ODD_STRINGS = [
    "C:/runs/a[1]/m=2.pt",
    "C:/My Runs/model_s5.pt",
    "C:/runs/x=1,y=2/model_s5.pt",
    "C:/runs/{a:1}/model_s5.pt",
    "it's",
    "a\\'b",
    "a\\\\'b",
    "x\\",
    "x\\\\",
    "x\\y",
    "'",
    "",
    "${env.map}",
]


@pytest.mark.parametrize("value", ODD_STRINGS)
def test_odd_strings_round_trip_through_hydra(value):
    """
    Hydra's own override parser reads every odd string back exactly, so a
    checkpoint path with brackets, "=", ",", a space, a quote or a backslash
    no longer stops the run before it trains.
    """
    parser_module = pytest.importorskip("hydra.core.override_parser.overrides_parser")
    parser = parser_module.OverridesParser.create()
    (parsed,) = parser.parse_overrides(
        [cur.format_override("algorithm.load_path", value)]
    )
    assert parsed.value() == value


def test_command_with_a_bracket_path_parses(two_stage):
    """
    A whole stage command whose load_path holds brackets and "=" parses with
    Hydra's parser, the path coming back unchanged.
    """
    parser_module = pytest.importorskip("hydra.core.override_parser.overrides_parser")
    parser = parser_module.OverridesParser.create()
    load_path = "C:/runs/test[2]/lr=1e-4/checkpoints/model_s5.pt"
    command = cur.build_command(two_stage, ALGORITHM, 7, 1, 2_000_000, load_path)
    parsed = parser.parse_overrides([arg for arg in command if "=" in arg])
    values = {override.key_or_group: override.value() for override in parsed}
    assert values["algorithm.load_path"] == load_path


def test_stage_overrides_win_over_common():
    """
    steal_and_return sets the alarm penalty to 0 over the common -0.125, once,
    in the common key's place, and keeps the common entropy_coef.
    """
    curriculum = cur.load_curriculum(cur.DEFAULT_CONFIG)
    overrides = cur.stage_overrides(curriculum, curriculum.stages[0])
    assert overrides == {
        "env.rewards.alarm_triggered": 0,
        "algorithm.entropy_coef": 0.01,
        "env.rewards.caught": -1,
        "env.rewards.timeout": -1,
        "env.rewards.steal": 0.5,
        "env.guard_patrol_move_probability": 0.5,
        "env.map": "baseline",
        "env.guard": False,
    }
    assert list(overrides) == [
        "env.rewards.alarm_triggered",
        "algorithm.entropy_coef",
        "env.rewards.caught",
        "env.rewards.timeout",
        "env.rewards.steal",
        "env.guard_patrol_move_probability",
        "env.map",
        "env.guard",
    ]


# --- Budget arithmetic -----------------------------------------------------------


def test_first_stage_cap_is_its_max_steps():
    """
    With nothing used, a stage's cap is its own max_steps.
    """
    curriculum = cur.load_curriculum(cur.DEFAULT_CONFIG)
    assert cur.step_cap(curriculum, 1, 0) == 10_000_000
    assert cur.step_cap(curriculum, 5, 0) == 20_000_000


def test_last_stage_gets_the_rest():
    """
    The last stage gets the whole budget left: 5e6 when every earlier stage
    used its cap, more when the gates stopped them early.
    """
    curriculum = cur.load_curriculum(cur.DEFAULT_CONFIG)
    caps = sum(stage.max_steps for stage in curriculum.stages[:-1])
    assert caps == 105_000_000
    assert cur.step_cap(curriculum, 8, caps) == 5_000_000
    assert cur.step_cap(curriculum, 8, 30_000_000) == 80_000_000


def test_budget_left_lowers_a_cap():
    """
    A stage's cap is the budget left when that is below its max_steps.
    """
    curriculum = cur.load_curriculum(cur.DEFAULT_CONFIG)
    assert cur.step_cap(curriculum, 5, 95_000_000) == 15_000_000


def test_spent_budget_gives_zero_never_negative():
    """
    A run can go past its cap by part of a rollout, so the steps used can pass
    total_steps; the cap is then 0.
    """
    curriculum = cur.load_curriculum(cur.DEFAULT_CONFIG)
    assert cur.step_cap(curriculum, 7, 110_000_000) == 0
    assert cur.step_cap(curriculum, 8, 110_020_736) == 0


def test_last_stage_keeps_its_cap_without_the_rest(tmp_path):
    """
    With last_stage_gets_rest false, the last stage is capped like the others.
    """
    data = changed_stage(1, max_steps=1.5e6)
    data["last_stage_gets_rest"] = False
    curriculum = cur.load_curriculum(write_curriculum(tmp_path, data))
    assert cur.step_cap(curriculum, 1, 200_000) == 1_500_000
    assert cur.step_cap(curriculum, 1, 2_000_000) == 1_000_000


# --- Commands ------------------------------------------------------------------


def test_first_stage_command(two_stage):
    """
    The first stage's command, argument by argument.
    """
    command = cur.build_command(two_stage, ALGORITHM, 7, 0, 1_000_000, None)
    assert command == FIRST_COMMAND


def test_second_stage_command_loads_the_checkpoint(two_stage):
    """
    The second stage's command carries the checkpoint and no gate.
    """
    load_path = "C:/runs/1_first/checkpoints/model_s1000000.pt"
    command = cur.build_command(two_stage, ALGORITHM, 7, 1, 2_000_000, load_path)
    assert command == second_command(2_000_000, load_path)


def test_run_dir_and_seed_dir(two_stage):
    """
    A stage's folder sits in its seed's folder, numbered from 1.
    """
    seed = Path("outputs/curriculum/two_stage_test/heist_maa2c/seed7")
    assert cur.seed_dir(two_stage, ALGORITHM, 7) == seed
    assert cur.run_dir(two_stage, ALGORITHM, 7, 1) == seed / "2_second"


# --- Dry run -------------------------------------------------------------------


def test_dry_run_prints_the_two_expected_commands(two_stage, tmp_path):
    """
    Done when: --dry-run on a two-stage file prints the two expected commands.
    The second stage gets the rest of the budget, assuming the first used its
    whole cap, and a placeholder for the checkpoint. Nothing runs and nothing
    is written.
    """
    lines = []
    runner = FakeRunner(tmp_path)
    cur.run_seed(
        two_stage,
        ALGORITHM,
        7,
        root=tmp_path,
        dry_run=True,
        runner=runner,
        out=lines.append,
    )
    assert command_lines(lines) == [
        subprocess.list2cmdline(FIRST_COMMAND),
        # The placeholder holds "<" and ">", so it is quoted like any odd path.
        subprocess.list2cmdline(second_command(2_000_000, "'<checkpoint:1_first>'")),
    ]
    assert lines[0].startswith("# seed 7, stage 1_first, cap 1000000 steps")
    assert runner.commands == []
    assert list(tmp_path.iterdir()) == [tmp_path / "curriculum.yaml"]


def test_main_dry_run(tmp_path, capsys):
    """
    The command line's --dry-run prints both commands for each seed given.
    """
    path = write_curriculum(tmp_path, TWO_STAGE)
    assert (
        cur.main(
            [
                "--algorithm",
                ALGORITHM,
                "--config",
                str(path),
                "--seeds",
                "7",
                "8",
                "--dry-run",
            ]
        )
        == 0
    )
    printed = command_lines(capsys.readouterr().out.splitlines())
    assert len(printed) == 4
    assert "seed=7" in printed[0] and "seed=8" in printed[2]


def test_module_help_runs():
    """
    python -m heist_env.curriculum --help works from the repo root.
    """
    result = subprocess.run(
        [sys.executable, "-m", "heist_env.curriculum", "--help"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0
    assert "--dry-run" in result.stdout


# --- A run, with the fake runner -------------------------------------------------


def test_two_stage_run_chains_and_writes_the_manifest(two_stage, tmp_path):
    """
    Two stages run in order, the second loads the first's checkpoint, and the
    manifest records each stage's steps, gate result, checkpoint and commit.
    """
    runner = FakeRunner(tmp_path, steps={"1_first": 400_000})
    manifest = cur.run_seed(
        two_stage, ALGORITHM, 7, root=tmp_path, runner=runner, out=lambda line: None
    )

    first_checkpoint = checkpoint_of(
        tmp_path,
        "outputs/curriculum/two_stage_test/heist_maa2c/seed7/1_first",
        400_000,
    )
    assert runner.commands == [
        FIRST_COMMAND,
        second_command(2_600_000, first_checkpoint),
    ]

    assert manifest == json.loads(
        manifest_path(tmp_path, two_stage).read_text(encoding="utf-8")
    )
    assert manifest["status"] == cur.STATUS_DONE
    assert manifest["curriculum"] == "two_stage_test"
    assert manifest["algorithm"] == ALGORITHM
    assert manifest["seed"] == 7
    assert manifest["config"]["total_steps"] == 3_000_000
    first, second = manifest["stages"]
    assert first["stage"] == "first"
    assert first["folder"] == (
        "outputs/curriculum/two_stage_test/heist_maa2c/seed7/1_first"
    )
    assert first["step_cap"] == 1_000_000
    assert first["steps_used"] == 400_000
    assert first["passed"] is True
    assert first["means"] == {"heist/win": 0.5}
    assert first["checkpoint"] == first_checkpoint
    assert first["git"] == FAKE_GIT
    assert second["stage"] == "second"
    assert second["step_cap"] == 2_600_000
    assert second["passed"] is None
    assert Path(second["checkpoint"]).is_file()


def test_failed_gate_continues_with_on_cap_continue(two_stage, tmp_path):
    """
    A stage that ends at its cap without passing still hands its model on.
    """
    runner = FakeRunner(tmp_path, passed={"1_first": False})
    manifest = cur.run_seed(
        two_stage, ALGORITHM, 7, root=tmp_path, runner=runner, out=lambda line: None
    )
    assert len(runner.commands) == 2
    assert manifest["stages"][0]["passed"] is False
    assert manifest["status"] == cur.STATUS_DONE


def test_failed_gate_stops_with_on_cap_stop(tmp_path):
    """
    With on_cap stop, a failed gate ends the seed after that stage.
    """
    curriculum = cur.load_curriculum(write_curriculum(tmp_path, changed(on_cap="stop")))
    runner = FakeRunner(tmp_path, passed={"1_first": False})
    manifest = cur.run_seed(
        curriculum, ALGORITHM, 7, root=tmp_path, runner=runner, out=lambda line: None
    )
    assert len(runner.commands) == 1
    assert manifest["status"] == cur.STATUS_STOPPED_AT_CAP
    assert len(manifest["stages"]) == 1


def test_spent_budget_ends_the_seed(tmp_path):
    """
    A stage that uses the whole budget leaves the next with a cap of 0, so it
    does not run.
    """
    curriculum = cur.load_curriculum(write_curriculum(tmp_path, TWO_STAGE))
    runner = FakeRunner(tmp_path, steps={"1_first": 3_000_000})
    manifest = cur.run_seed(
        curriculum, ALGORITHM, 7, root=tmp_path, runner=runner, out=lambda line: None
    )
    assert len(runner.commands) == 1
    assert manifest["status"] == cur.STATUS_BUDGET_SPENT


def test_missing_gate_json_raises(two_stage, tmp_path):
    """
    A run that exits cleanly but writes no gate.json stops the driver.
    """

    def runner(command, cwd):
        (cwd / overrides_of(command)["hydra.run.dir"]).mkdir(parents=True)

    with pytest.raises(FileNotFoundError):
        cur.run_seed(
            two_stage, ALGORITHM, 7, root=tmp_path, runner=runner, out=lambda line: None
        )


# --- Resume --------------------------------------------------------------------


def test_rerun_after_a_full_run_runs_nothing(two_stage, tmp_path):
    """
    A rerun skips every finished stage and leaves the manifest as it was.
    """
    cur.run_seed(
        two_stage,
        ALGORITHM,
        7,
        root=tmp_path,
        runner=FakeRunner(tmp_path),
        out=lambda line: None,
    )
    before = manifest_path(tmp_path, two_stage).read_text(encoding="utf-8")

    lines = []
    runner = FakeRunner(tmp_path)
    cur.run_seed(
        two_stage, ALGORITHM, 7, root=tmp_path, runner=runner, out=lines.append
    )
    assert runner.commands == []
    assert command_lines(lines) == []
    assert lines[0].startswith("# seed 7, stage 1_first: finished")
    assert manifest_path(tmp_path, two_stage).read_text(encoding="utf-8") == before


def test_rerun_after_a_failed_stage_resumes_there(two_stage, tmp_path):
    """
    When the second run fails, the manifest keeps the first stage, and a
    rerun runs only the second, from the first's checkpoint. The failed run's
    folder is moved aside, not deleted.
    """
    runner = FakeRunner(tmp_path, steps={"1_first": 700_000}, fail={"2_second"})
    with pytest.raises(subprocess.CalledProcessError):
        cur.run_seed(
            two_stage, ALGORITHM, 7, root=tmp_path, runner=runner, out=lambda line: None
        )
    manifest = json.loads(manifest_path(tmp_path, two_stage).read_text("utf-8"))
    assert [stage["stage"] for stage in manifest["stages"]] == ["first"]
    assert manifest["status"] == cur.STATUS_RUNNING

    marker = tmp_path / SECOND_DIR / "partial.txt"
    marker.write_text("left by the failed run", encoding="utf-8")

    runner = FakeRunner(tmp_path)
    manifest = cur.run_seed(
        two_stage, ALGORITHM, 7, root=tmp_path, runner=runner, out=lambda line: None
    )
    first_checkpoint = checkpoint_of(
        tmp_path,
        "outputs/curriculum/two_stage_test/heist_maa2c/seed7/1_first",
        700_000,
    )
    assert runner.commands == [second_command(2_300_000, first_checkpoint)]
    assert manifest["status"] == cur.STATUS_DONE
    assert [stage["stage"] for stage in manifest["stages"]] == ["first", "second"]
    moved = tmp_path / (SECOND_DIR + "_incomplete1") / "partial.txt"
    assert moved.read_text(encoding="utf-8") == "left by the failed run"


def test_dry_run_after_a_finished_stage_uses_its_real_checkpoint(two_stage, tmp_path):
    """
    A dry run of a half-done seed prints the finished stage as skipped and
    the next command with the real checkpoint and the real budget left.
    """
    runner = FakeRunner(tmp_path, steps={"1_first": 500_000}, fail={"2_second"})
    with pytest.raises(subprocess.CalledProcessError):
        cur.run_seed(
            two_stage, ALGORITHM, 7, root=tmp_path, runner=runner, out=lambda line: None
        )

    lines = []
    cur.run_seed(
        two_stage,
        ALGORITHM,
        7,
        root=tmp_path,
        dry_run=True,
        runner=FakeRunner(tmp_path),
        out=lines.append,
    )
    first_checkpoint = checkpoint_of(
        tmp_path,
        "outputs/curriculum/two_stage_test/heist_maa2c/seed7/1_first",
        500_000,
    )
    assert lines[0] == "# seed 7, stage 1_first: finished, 500000 steps, passed True"
    assert command_lines(lines) == [
        subprocess.list2cmdline(second_command(2_500_000, first_checkpoint))
    ]


def test_resumed_stopped_seed_stays_stopped(tmp_path):
    """
    A seed that stopped at a failed gate (on_cap stop) does not start the
    next stage on a rerun.
    """
    curriculum = cur.load_curriculum(write_curriculum(tmp_path, changed(on_cap="stop")))
    cur.run_seed(
        curriculum,
        ALGORITHM,
        7,
        root=tmp_path,
        runner=FakeRunner(tmp_path, passed={"1_first": False}),
        out=lambda line: None,
    )
    runner = FakeRunner(tmp_path)
    manifest = cur.run_seed(
        curriculum, ALGORITHM, 7, root=tmp_path, runner=runner, out=lambda line: None
    )
    assert runner.commands == []
    assert manifest["status"] == cur.STATUS_STOPPED_AT_CAP


def test_changed_file_under_a_run_raises(two_stage, tmp_path):
    """
    A manifest whose stages no longer match the file's raises, rather than
    resuming a different curriculum.
    """
    cur.run_seed(
        two_stage,
        ALGORITHM,
        7,
        root=tmp_path,
        runner=FakeRunner(tmp_path),
        out=lambda line: None,
    )
    renamed = changed_stage(0, name="renamed")
    curriculum = cur.load_curriculum(write_curriculum(tmp_path, renamed, "b.yaml"))
    with pytest.raises(ValueError, match="renamed|first"):
        cur.run_seed(
            curriculum,
            ALGORITHM,
            7,
            root=tmp_path,
            runner=FakeRunner(tmp_path),
            out=lambda line: None,
        )


def test_changed_settings_under_a_run_raise(two_stage, tmp_path):
    """
    A resume after an edit that keeps every stage name (here the common alarm
    penalty) raises, rather than running the next stage under settings the
    manifest's config does not show. The manifest is left as it was.
    """
    runner = FakeRunner(tmp_path, fail={"2_second"})
    with pytest.raises(subprocess.CalledProcessError):
        cur.run_seed(
            two_stage, ALGORITHM, 7, root=tmp_path, runner=runner, out=lambda line: None
        )
    before = manifest_path(tmp_path, two_stage).read_text(encoding="utf-8")

    edited = json.loads(json.dumps(TWO_STAGE))
    edited["common"]["env.rewards.alarm_triggered"] = 0
    curriculum = cur.load_curriculum(write_curriculum(tmp_path, edited, "b.yaml"))
    runner = FakeRunner(tmp_path)
    with pytest.raises(ValueError, match="settings differ"):
        cur.run_seed(
            curriculum,
            ALGORITHM,
            7,
            root=tmp_path,
            runner=runner,
            out=lambda line: None,
        )
    assert runner.commands == []
    assert manifest_path(tmp_path, two_stage).read_text(encoding="utf-8") == before


def test_manifest_round_trip(tmp_path):
    """
    write_manifest then load_manifest gives the same dict, leaves no temporary
    file, and load_manifest of a missing file is None.
    """
    path = tmp_path / "a" / "manifest.json"
    assert cur.load_manifest(path) is None
    manifest = {"status": "running", "stages": [{"stage": "first", "passed": None}]}
    cur.write_manifest(path, manifest)
    assert cur.load_manifest(path) == manifest
    assert sorted(p.name for p in path.parent.iterdir()) == ["manifest.json"]


def refusing_replace(monkeypatch, refusals):
    """
    Make Path.replace raise PermissionError (as Windows does while another
    program has the file open) the first `refusals` times, then work. Waits
    are recorded instead of slept. Returns (replace calls, waits).
    """
    calls, waits = [], []
    real_replace = Path.replace

    def replace(self, target):
        calls.append(self)
        if len(calls) <= refusals:
            raise PermissionError(13, "[WinError 5] Access is denied")
        return real_replace(self, target)

    monkeypatch.setattr(Path, "replace", replace)
    monkeypatch.setattr(cur.time, "sleep", waits.append)
    return calls, waits


def test_write_manifest_retries_a_refused_replace(tmp_path, monkeypatch):
    """
    A replace refused twice and then allowed writes the manifest on the third
    try, after two waits, and leaves no temporary file.
    """
    calls, waits = refusing_replace(monkeypatch, refusals=2)
    path = tmp_path / "manifest.json"
    manifest = {"status": "done", "stages": []}
    cur.write_manifest(path, manifest)
    assert cur.load_manifest(path) == manifest
    assert len(calls) == 3
    assert waits == [cur.MANIFEST_REPLACE_WAIT] * 2
    assert sorted(p.name for p in tmp_path.iterdir()) == ["manifest.json"]


def test_write_manifest_gives_up_after_its_tries(tmp_path, monkeypatch):
    """
    A replace refused every time raises after MANIFEST_REPLACE_TRIES tries,
    with a wait between tries but none after the last, and the old manifest
    stays whole.
    """
    path = tmp_path / "manifest.json"
    old = {"status": "running", "stages": []}
    cur.write_manifest(path, old)
    calls, waits = refusing_replace(monkeypatch, refusals=cur.MANIFEST_REPLACE_TRIES)
    with pytest.raises(PermissionError):
        cur.write_manifest(path, {"status": "done", "stages": []})
    assert len(calls) == cur.MANIFEST_REPLACE_TRIES
    assert len(waits) == cur.MANIFEST_REPLACE_TRIES - 1
    assert cur.load_manifest(path) == old


# --- Start from a checkpoint (Aiden's Nov 22 list item 2) ------------------------

SEED_DIR = "outputs/curriculum/two_stage_test/heist_maa2c/seed7"

# A three-stage file, so a start at the middle stage leaves stages on both
# sides of it.
THREE_STAGE = changed(
    name="three_stage_test",
    total_steps=6.0e6,
    stages=[
        {"name": "a", "max_steps": 1.0e6, "gate": None},
        {"name": "b", "max_steps": 2.0e6, "gate": None},
        {"name": "c", "gate": None},
    ],
)


def write_checkpoint(path):
    """
    Write a fake checkpoint file (and its folders) and return its path.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"model")
    return path


def other_checkpoint(tmp_path, steps=400_000):
    """
    A checkpoint from a run outside any curriculum (no manifest above it).
    """
    return write_checkpoint(
        tmp_path / "elsewhere" / "run" / "checkpoints" / f"model_s{steps}.pt"
    )


def full_two_stage_run(two_stage, tmp_path):
    """
    Run the two-stage file to the end with the fake runner: first uses
    400,000 steps, second its whole cap of 2,600,000.
    """
    cur.run_seed(
        two_stage,
        ALGORITHM,
        7,
        root=tmp_path,
        runner=FakeRunner(tmp_path, steps={"1_first": 400_000}),
        out=lambda line: None,
    )


def test_prior_steps_from_the_checkpoint_name(tmp_path):
    """
    A checkpoint with no manifest above it counts the step in its name.
    """
    checkpoint = other_checkpoint(tmp_path, steps=1234)
    assert cur.prior_steps(checkpoint) == (1234, cur.SOURCE_CHECKPOINT_NAME)


def test_prior_steps_of_a_renamed_file_is_zero(tmp_path):
    """
    A file whose name is not model_s<step>.pt counts 0, with no source.
    """
    for name in ("final.pt", "model_s12.pt.bak", "model_sx.pt"):
        checkpoint = write_checkpoint(tmp_path / "run" / "checkpoints" / name)
        assert cur.prior_steps(checkpoint) == (0, None)


def test_prior_steps_reads_the_seed_manifest(two_stage, tmp_path):
    """
    A curriculum stage's checkpoint counts the stages before it from the
    seed's manifest, plus its own step.
    """
    full_two_stage_run(two_stage, tmp_path)
    first = tmp_path / SEED_DIR / "1_first" / "checkpoints" / "model_s400000.pt"
    second = tmp_path / SEED_DIR / "2_second" / "checkpoints" / "model_s2600000.pt"
    assert cur.prior_steps(first) == (400_000, cur.SOURCE_MANIFEST)
    assert cur.prior_steps(second) == (3_000_000, cur.SOURCE_MANIFEST)


def test_prior_steps_counts_an_earlier_checkpoint_by_its_name(two_stage, tmp_path):
    """
    An earlier checkpoint of a stage (save_interval) counts its own step, not
    the stage's whole steps_used.
    """
    full_two_stage_run(two_stage, tmp_path)
    earlier = write_checkpoint(
        tmp_path / SEED_DIR / "2_second" / "checkpoints" / "model_s50000.pt"
    )
    assert cur.prior_steps(earlier) == (450_000, cur.SOURCE_MANIFEST)


def test_prior_steps_of_a_seed_folder_copied_from_another_pc(two_stage, tmp_path):
    """
    A seed folder copied elsewhere still matches its manifest by folder name,
    though the manifest's absolute paths point at the old place.
    """
    full_two_stage_run(two_stage, tmp_path)
    copy = tmp_path / "from_aiden" / "seed7"
    shutil.copytree(tmp_path / SEED_DIR, copy)
    checkpoint = copy / "2_second" / "checkpoints" / "model_s2600000.pt"
    assert cur.prior_steps(checkpoint) == (3_000_000, cur.SOURCE_MANIFEST)


def test_prior_steps_adds_the_manifests_own_start(tmp_path):
    """
    A seed that itself started from a checkpoint counts that checkpoint's
    steps too.
    """
    seed = tmp_path / "seed1"
    cur.write_manifest(
        seed / cur.MANIFEST_NAME,
        {
            "start_from": {"stage": "b", "steps_used": 1000},
            "stages": [
                {"folder": "x/seed1/2_b", "steps_used": 20},
                {"folder": "x/seed1/3_c", "steps_used": 300},
            ],
        },
    )
    checkpoint = write_checkpoint(seed / "3_c" / "checkpoints" / "model_s300.pt")
    assert cur.prior_steps(checkpoint) == (1320, cur.SOURCE_MANIFEST)


def test_prior_steps_without_a_matching_entry_uses_the_name(two_stage, tmp_path):
    """
    A folder next to a manifest that does not list it (a moved-aside run)
    counts only its file name.
    """
    full_two_stage_run(two_stage, tmp_path)
    checkpoint = write_checkpoint(
        tmp_path / SEED_DIR / "2_second_incomplete1" / "checkpoints" / "model_s7.pt"
    )
    assert cur.prior_steps(checkpoint) == (7, cur.SOURCE_CHECKPOINT_NAME)


def test_resolve_start_gives_the_record(two_stage, tmp_path):
    """
    A relative checkpoint is taken from root and given back absolute with
    forward slashes, with its prior steps and their source.
    """
    checkpoint = other_checkpoint(tmp_path)
    start = cur.StartFrom(Path("elsewhere/run/checkpoints/model_s400000.pt"), "second")
    assert cur.resolve_start(two_stage, start, tmp_path) == {
        "stage": "second",
        "checkpoint": checkpoint.resolve().as_posix(),
        "steps_used": 400_000,
        "source": cur.SOURCE_CHECKPOINT_NAME,
    }


def test_resolve_start_refuses_an_unknown_stage(two_stage, tmp_path):
    """
    A stage the file does not have is refused, and the message lists the
    file's stages.
    """
    start = cur.StartFrom(other_checkpoint(tmp_path), "thrid")
    with pytest.raises(ValueError, match="thrid") as error:
        cur.resolve_start(two_stage, start, tmp_path)
    assert "first" in str(error.value) and "second" in str(error.value)


def test_resolve_start_refuses_a_missing_checkpoint(two_stage, tmp_path):
    """
    A checkpoint that is not there, or is a folder, is refused before any
    run.
    """
    for path in (tmp_path / "nope.pt", tmp_path):
        with pytest.raises(FileNotFoundError):
            cur.resolve_start(two_stage, cur.StartFrom(path, "second"), tmp_path)


def test_start_at_the_second_stage(two_stage, tmp_path):
    """
    Done when: a run can start at a named stage from a checkpoint. Only the
    second stage runs, loading the checkpoint, its cap charged for the
    checkpoint's steps; the first stage's folder is never made; the manifest
    records where the checkpoint came from and holds only the second stage.
    """
    checkpoint = other_checkpoint(tmp_path)
    lines = []
    runner = FakeRunner(tmp_path)
    manifest = cur.run_seed(
        two_stage,
        ALGORITHM,
        7,
        root=tmp_path,
        runner=runner,
        out=lines.append,
        start_from=cur.StartFrom(checkpoint, "second"),
    )

    posix = checkpoint.resolve().as_posix()
    assert runner.commands == [second_command(2_600_000, posix)]
    assert lines[0] == (
        f"# seed 7: starting at stage 2_second from {posix}, "
        "400000 steps before it (checkpoint name)"
    )
    assert not (tmp_path / SEED_DIR / "1_first").exists()
    assert manifest == json.loads(
        manifest_path(tmp_path, two_stage).read_text(encoding="utf-8")
    )
    assert manifest["status"] == cur.STATUS_DONE
    assert manifest["start_from"] == {
        "stage": "second",
        "checkpoint": posix,
        "steps_used": 400_000,
        "source": cur.SOURCE_CHECKPOINT_NAME,
    }
    assert [entry["stage"] for entry in manifest["stages"]] == ["second"]
    assert manifest["stages"][0]["folder"] == f"{SEED_DIR}/2_second"
    assert manifest["stages"][0]["step_cap"] == 2_600_000


def test_start_at_the_first_stage_loads_the_checkpoint(two_stage, tmp_path):
    """
    Starting at stage 1 from a checkpoint runs every stage, the first one
    loading it (fine-tuning a model from elsewhere).
    """
    checkpoint = other_checkpoint(tmp_path, steps=2_500_000)
    runner = FakeRunner(tmp_path)
    manifest = cur.run_seed(
        two_stage,
        ALGORITHM,
        7,
        root=tmp_path,
        runner=runner,
        out=lambda line: None,
        start_from=cur.StartFrom(checkpoint, "first"),
    )
    assert runner.load_paths()[0] == checkpoint.resolve().as_posix()
    # 3e6 - 2.5e6 leaves 5e5 for the first stage, below its 1e6 max_steps,
    # and that spends the budget.
    assert overrides_of(runner.commands[0])["algorithm.total_steps"] == "500000"
    assert len(runner.commands) == 1
    assert manifest["status"] == cur.STATUS_BUDGET_SPENT


def test_start_from_a_checkpoint_over_the_budget_runs_nothing(two_stage, tmp_path):
    """
    A checkpoint that already trained for the whole budget leaves no steps,
    so nothing runs.
    """
    checkpoint = other_checkpoint(tmp_path, steps=3_000_000)
    runner = FakeRunner(tmp_path)
    manifest = cur.run_seed(
        two_stage,
        ALGORITHM,
        7,
        root=tmp_path,
        runner=runner,
        out=lambda line: None,
        start_from=cur.StartFrom(checkpoint, "second"),
    )
    assert runner.commands == []
    assert manifest["status"] == cur.STATUS_BUDGET_SPENT


def test_dry_run_from_a_checkpoint_writes_nothing(two_stage, tmp_path):
    """
    --dry-run with a start prints the start line and the one command, and
    writes nothing.
    """
    checkpoint = other_checkpoint(tmp_path)
    lines = []
    cur.run_seed(
        two_stage,
        ALGORITHM,
        7,
        root=tmp_path,
        dry_run=True,
        runner=FakeRunner(tmp_path),
        out=lines.append,
        start_from=cur.StartFrom(checkpoint, "second"),
    )
    posix = checkpoint.resolve().as_posix()
    assert lines[0].startswith("# seed 7: starting at stage 2_second from ")
    assert command_lines(lines) == [
        subprocess.list2cmdline(second_command(2_600_000, posix))
    ]
    assert not (tmp_path / "outputs").exists()


def test_rerun_of_a_started_seed_needs_no_start_from(two_stage, tmp_path):
    """
    A rerun without --start-from after a finished start-from seed reads the
    record from the manifest, runs nothing and leaves the manifest as it was.
    The same start given again does the same.
    """
    start = cur.StartFrom(other_checkpoint(tmp_path), "second")
    cur.run_seed(
        two_stage,
        ALGORITHM,
        7,
        root=tmp_path,
        runner=FakeRunner(tmp_path),
        out=lambda line: None,
        start_from=start,
    )
    before = manifest_path(tmp_path, two_stage).read_text(encoding="utf-8")
    for again in (None, start):
        lines = []
        runner = FakeRunner(tmp_path)
        cur.run_seed(
            two_stage,
            ALGORITHM,
            7,
            root=tmp_path,
            runner=runner,
            out=lines.append,
            start_from=again,
        )
        assert runner.commands == []
        assert lines[0].startswith("# seed 7: starting at stage 2_second")
        assert lines[1].startswith("# seed 7, stage 2_second: finished")
        after = manifest_path(tmp_path, two_stage).read_text(encoding="utf-8")
        assert after == before


def test_rerun_after_a_failed_stage_resumes_after_the_start(tmp_path):
    """
    Started at the middle stage, with the last stage failing: the rerun
    skips the finished middle stage and runs only the last, from the middle
    stage's checkpoint, its cap charged for the start and the middle stage.
    """
    curriculum = cur.load_curriculum(write_curriculum(tmp_path, THREE_STAGE))
    start = cur.StartFrom(other_checkpoint(tmp_path, steps=1_000_000), "b")
    seed = "outputs/curriculum/three_stage_test/heist_maa2c/seed7"
    with pytest.raises(subprocess.CalledProcessError):
        cur.run_seed(
            curriculum,
            ALGORITHM,
            7,
            root=tmp_path,
            runner=FakeRunner(tmp_path, steps={"2_b": 1_500_000}, fail={"3_c"}),
            out=lambda line: None,
            start_from=start,
        )

    lines = []
    runner = FakeRunner(tmp_path)
    manifest = cur.run_seed(
        curriculum, ALGORITHM, 7, root=tmp_path, runner=runner, out=lines.append
    )
    assert runner.load_paths() == [checkpoint_of(tmp_path, f"{seed}/2_b", 1_500_000)]
    assert overrides_of(runner.commands[0])["algorithm.total_steps"] == "3500000"
    assert overrides_of(runner.commands[0])["hydra.run.dir"] == f"{seed}/3_c"
    assert lines[1] == "# seed 7, stage 2_b: finished, 1500000 steps, passed None"
    assert [entry["stage"] for entry in manifest["stages"]] == ["b", "c"]
    assert (tmp_path / seed / "3_c_incomplete1").is_dir()


def test_rerun_after_the_start_stage_fails_resumes_at_the_start(tmp_path):
    """
    Started at the middle stage, with that very stage failing: the start
    record is already on disk, so the rerun without the flags runs the middle
    stage again from the start checkpoint, not the first stage from scratch.
    """
    curriculum = cur.load_curriculum(write_curriculum(tmp_path, THREE_STAGE))
    checkpoint = other_checkpoint(tmp_path, steps=1_000_000)
    start = cur.StartFrom(checkpoint, "b")
    seed = "outputs/curriculum/three_stage_test/heist_maa2c/seed7"
    with pytest.raises(subprocess.CalledProcessError):
        cur.run_seed(
            curriculum,
            ALGORITHM,
            7,
            root=tmp_path,
            runner=FakeRunner(tmp_path, fail={"2_b"}),
            out=lambda line: None,
            start_from=start,
        )

    # The record reached the disk before the stage ran.
    saved = cur.load_manifest(manifest_path(tmp_path, curriculum))
    assert saved is not None
    assert saved["start_from"]["stage"] == "b"
    assert saved["start_from"]["checkpoint"] == checkpoint.resolve().as_posix()
    assert saved["start_from"]["steps_used"] == 1_000_000
    assert saved["stages"] == []

    lines = []
    runner = FakeRunner(tmp_path)
    manifest = cur.run_seed(
        curriculum, ALGORITHM, 7, root=tmp_path, runner=runner, out=lines.append
    )
    assert lines[0].startswith("# seed 7: starting at stage 2_b from ")
    assert runner.load_paths()[0] == checkpoint.resolve().as_posix()
    assert overrides_of(runner.commands[0])["hydra.run.dir"] == f"{seed}/2_b"
    assert [entry["stage"] for entry in manifest["stages"]] == ["b", "c"]
    assert (tmp_path / seed / "2_b_incomplete1").is_dir()


def test_another_start_for_a_started_seed_raises(two_stage, tmp_path):
    """
    A start naming another stage or another checkpoint than the manifest's
    record is refused, and nothing runs.
    """
    checkpoint = other_checkpoint(tmp_path)
    cur.run_seed(
        two_stage,
        ALGORITHM,
        7,
        root=tmp_path,
        runner=FakeRunner(tmp_path),
        out=lambda line: None,
        start_from=cur.StartFrom(checkpoint, "second"),
    )
    other = write_checkpoint(tmp_path / "other" / "checkpoints" / "model_s1.pt")
    for start in (cur.StartFrom(checkpoint, "first"), cur.StartFrom(other, "second")):
        runner = FakeRunner(tmp_path)
        with pytest.raises(ValueError):
            cur.run_seed(
                two_stage,
                ALGORITHM,
                7,
                root=tmp_path,
                runner=runner,
                out=lambda line: None,
                start_from=start,
            )
        assert runner.commands == []


def test_start_for_a_seed_begun_from_scratch_raises(two_stage, tmp_path):
    """
    A seed whose manifest already holds stages run from scratch cannot take
    a start afterwards.
    """
    full_two_stage_run(two_stage, tmp_path)
    start = cur.StartFrom(other_checkpoint(tmp_path), "second")
    with pytest.raises(ValueError):
        cur.run_seed(
            two_stage,
            ALGORITHM,
            7,
            root=tmp_path,
            runner=FakeRunner(tmp_path),
            out=lambda line: None,
            start_from=start,
        )


def test_seed_from_scratch_has_no_start_record(two_stage, tmp_path):
    """
    A seed run without a start writes no start_from key, so manifests from
    before this change look the same.
    """
    full_two_stage_run(two_stage, tmp_path)
    manifest = cur.load_manifest(manifest_path(tmp_path, two_stage))
    assert "start_from" not in manifest


def test_main_start_from_dry_run(tmp_path, capsys):
    """
    The command line's --start-from and --start-stage reach run_seed.
    """
    path = write_curriculum(tmp_path, TWO_STAGE)
    checkpoint = other_checkpoint(tmp_path)
    assert (
        cur.main(
            [
                "--algorithm",
                ALGORITHM,
                "--config",
                str(path),
                "--seeds",
                "7",
                "--start-from",
                str(checkpoint),
                "--start-stage",
                "second",
                "--dry-run",
            ]
        )
        == 0
    )
    printed = capsys.readouterr().out.splitlines()
    assert printed[0].startswith("# seed 7: starting at stage 2_second")
    assert len(command_lines(printed)) == 1


@pytest.mark.parametrize(
    "extra",
    [
        ["--seeds", "7", "--start-stage", "second"],
        ["--seeds", "7", "--start-from", "{checkpoint}"],
        ["--seeds", "7", "8", "--start-from", "{checkpoint}", "--start-stage", "first"],
        ["--start-from", "{checkpoint}", "--start-stage", "first"],
    ],
    ids=["stage alone", "checkpoint alone", "two seeds", "the file's five seeds"],
)
def test_main_refuses_a_half_or_shared_start(tmp_path, extra):
    """
    --start-from and --start-stage come together, and for one seed only: a
    command line breaking that exits with code 2 before anything runs.
    """
    path = write_curriculum(tmp_path, changed(seeds=[1, 2, 3, 4, 5]))
    checkpoint = str(other_checkpoint(tmp_path))
    argv = ["--algorithm", ALGORITHM, "--config", str(path), "--dry-run"]
    argv += [arg.format(checkpoint=checkpoint) for arg in extra]
    with pytest.raises(SystemExit) as error:
        cur.main(argv)
    assert error.value.code == 2


# --- git -----------------------------------------------------------------------


@pytest.mark.real_git
def test_git_commit_reads_the_repo():
    """
    git_commit gives HEAD's 40-character hash and a dirty flag.
    """
    expected = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    info = cur.git_commit(REPO_ROOT)
    assert info["commit"] == expected
    assert len(info["commit"]) == 40
    assert isinstance(info["dirty"], bool)


# --- A real two-stage run ------------------------------------------------------


@pytest.mark.slow
@pytest.mark.real_git
def test_real_two_stage_run_chains_the_stages():
    """
    Done when: a real two-stage run chains them. Two tiny CPU runs of run.py:
    the first writes gate.json and its checkpoint, and the second starts from
    that checkpoint (its saved overrides carry the load_path).
    """
    name = f"pytest_two_stage_{uuid.uuid4().hex[:8]}"
    tiny = {
        "env.parallel_envs": 2,
        "algorithm.model.device": "cpu",
        # A results.csv row every update: run.py reads results.csv at the end
        # and fails without one, and the default 10,000-step interval is
        # longer than these runs.
        "algorithm.eval_interval": 0,
        "algorithm.save_interval": False,
        "algorithm.video_interval": False,
    }
    curriculum = Curriculum(
        name=name,
        total_steps=4000,
        seeds=[1],
        on_cap="continue",
        gate_window=1000,
        gate_min_steps=0,
        last_stage_gets_rest=True,
        last_stage_min_steps=1,
        common=tiny,
        stages=[
            Stage(
                "first",
                2000,
                {"env.map": "baseline"},
                [{"metric": "heist/win", "at_least": 0.95}],
            ),
            Stage("second", None, {"env.map": "baseline"}, None),
        ],
    )
    folder = REPO_ROOT / cur.OUTPUT_ROOT / name
    try:
        manifest = cur.run_seed(curriculum, "heist_ia2c", 1, out=lambda line: None)
        first, second = manifest["stages"]
        assert manifest["status"] == cur.STATUS_DONE
        assert first["steps_used"] >= 2000
        assert first["passed"] is False
        assert Path(first["checkpoint"]).is_file()
        assert Path(second["checkpoint"]).is_file()
        saved = yaml.safe_load(
            (REPO_ROOT / second["folder"] / ".hydra" / "overrides.yaml").read_text(
                encoding="utf-8"
            )
        )
        assert f"algorithm.load_path={first['checkpoint']}" in saved
    finally:
        shutil.rmtree(folder, ignore_errors=True)
