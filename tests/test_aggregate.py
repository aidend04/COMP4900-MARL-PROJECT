"""
Tests for combining seeds (heist_env/aggregate.py, roadmap step D.4).

Done when: five seeds' maps.csv files give, per map, the mean win rate over
the seeds with the spec's interval, mean +/- 2.776 * s / sqrt(5)
(CLAUDE.md, "Experiments and metrics"), worked out by hand here. The rest
cover the config file, reading the CSVs back, the checks on each group and
the command line.
"""

import csv
import math
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

pytest.importorskip("torch")
pytest.importorskip("marlbase.ac.train")

from heist_env import aggregate as ag  # noqa: E402
from heist_env import evaluate as ev  # noqa: E402
from heist_env.aggregate import AggregateConfig  # noqa: E402

FIVE = AggregateConfig(seeds=5, t_value=2.776)

# Win rates of five seeds on one map, and the interval worked out by hand:
# mean 0.6, s = sqrt(0.4 / 4) = 0.31623, half width 2.776 * s / sqrt(5).
WINS = [0.2, 0.4, 0.6, 0.8, 1.0]
WIN_SD = math.sqrt(0.1)
WIN_CI = 2.776 * WIN_SD / math.sqrt(5)


def summary_row(seed, map_name="eval_no_alarms", algorithm="heist_maa2c", **metrics):
    """
    One maps.csv row as summarize_rows gives it: every metric 0.0 unless
    given, 500 episodes.
    """
    row = {
        "run": f"outputs/curriculum/x/{algorithm}/seed{seed}/7_full",
        "algorithm": algorithm,
        "seed": seed,
        "checkpoint_step": 30_000_000 + seed,
        "map": map_name,
        "episodes": 500,
    }
    row.update(dict.fromkeys(ag.AGGREGATE_METRICS, 0.0))
    row.update(metrics)
    return row


def five_seeds(map_name="eval_no_alarms", **metrics):
    """
    Five seeds' rows on one map, mean_win from WINS.
    """
    return [
        summary_row(seed, map_name, mean_win=win, **metrics)
        for seed, win in zip(range(1, 6), WINS)
    ]


def write_summary(path, rows):
    """
    Write rows as evaluate.py writes maps.csv, and return path.
    """
    ev.write_rows(path, rows, append=False, columns=ev.SUMMARY_COLUMNS)
    return path


def write_config(path, **values):
    """
    Write configs/eval/aggregate.yaml with some keys changed (None removes a
    key), and return path.
    """
    data = yaml.safe_load(ag.DEFAULT_CONFIG.read_text(encoding="utf-8"))
    for key, value in values.items():
        if value is None:
            data.pop(key)
        else:
            data[key] = value
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


# --- The config file -------------------------------------------------------------


def test_config_file_holds_the_spec_values():
    """
    The file gives the spec's 5 seeds and t-value 2.776 (Configuration
    values).
    """
    assert ag.load_aggregate_config() == FIVE
    assert isinstance(ag.load_aggregate_config().t_value, float)


def test_config_accepts_a_whole_number_t_value(tmp_path):
    """
    A whole-number t-value loads as a float.
    """
    config = ag.load_aggregate_config(write_config(tmp_path / "a.yaml", t_value=3))
    assert config.t_value == 3.0 and isinstance(config.t_value, float)


@pytest.mark.parametrize(
    "values",
    [
        {"seeds": None},
        {"t_value": None},
        {"extra": 1},
        {"seeds": 1},
        {"seeds": 5.5},
        {"seeds": True},
        {"seeds": "5"},
        {"t_value": 0},
        {"t_value": -2.776},
        {"t_value": float("nan")},
        {"t_value": float("inf")},
        {"t_value": "2.776"},
    ],
    ids=str,
)
def test_config_refuses_a_bad_file(tmp_path, values):
    """
    A missing or unknown key, or a bad value, is refused.
    """
    with pytest.raises(ValueError):
        ag.load_aggregate_config(write_config(tmp_path / "a.yaml", **values))


def test_config_refuses_a_file_that_is_not_a_mapping(tmp_path):
    """
    An empty file or a list is refused with ValueError.
    """
    for text in ("", "- 5\n"):
        path = tmp_path / "a.yaml"
        path.write_text(text, encoding="utf-8")
        with pytest.raises(ValueError):
            ag.load_aggregate_config(path)


def test_aggregate_columns():
    """
    The output columns are the five key columns, then four per summary
    metric, and the metrics are every summary column after its key columns.
    """
    assert ag.AGGREGATE_METRICS[0] == "mean_return"
    assert "mean_win" in ag.AGGREGATE_METRICS
    assert ag.AGGREGATE_METRICS[-1] == "mean_hold_length"
    assert ag.AGGREGATE_COLUMNS[:7] == (
        "label",
        "map",
        "seeds",
        "seed_list",
        "episodes",
        "mean_return_mean",
        "mean_return_sd",
    )
    assert len(ag.AGGREGATE_COLUMNS) == 5 + 4 * len(ag.AGGREGATE_METRICS)


# --- Reading the CSVs ------------------------------------------------------------


def test_read_summaries_types_every_value(tmp_path):
    """
    A maps.csv read back gives ints, strings and floats, and None for an
    empty ratio.
    """
    rows = [summary_row(1, mean_win=0.25, steps_to_win=None)]
    (read,) = ag.read_summaries([write_summary(tmp_path / "maps.csv", rows)])
    assert list(read) == list(ev.SUMMARY_COLUMNS)
    assert read["seed"] == 1 and read["episodes"] == 500
    assert read["checkpoint_step"] == 30_000_001
    assert read["map"] == "eval_no_alarms"
    assert read["mean_win"] == 0.25 and isinstance(read["mean_win"], float)
    assert read["steps_to_win"] is None
    assert read == {**rows[0], "steps_to_win": None}


def test_read_summaries_keeps_the_files_order(tmp_path):
    """
    Several files' rows come back file by file, in order.
    """
    paths = [
        write_summary(tmp_path / f"{seed}.csv", [summary_row(seed, m) for m in "ab"])
        for seed in (3, 1)
    ]
    read = ag.read_summaries(paths)
    assert [(row["seed"], row["map"]) for row in read] == [
        (3, "a"),
        (3, "b"),
        (1, "a"),
        (1, "b"),
    ]


def test_read_summaries_refuses_an_episodes_csv(tmp_path):
    """
    An episodes.csv given by mistake is refused, naming the file.
    """
    path = tmp_path / "episodes.csv"
    ev.write_rows(path, [], append=False)
    with pytest.raises(ValueError, match="episodes.csv"):
        ag.read_summaries([path])


# --- The interval ----------------------------------------------------------------


def test_confidence_interval_by_hand():
    """
    Done when: the interval is the spec's, mean +/- 2.776 * s / sqrt(5), with
    s the standard deviation across seeds (ddof 1), as plain floats.
    """
    mean, sd, ci = ag.confidence_interval(WINS, 2.776)
    assert mean == pytest.approx(0.6)
    assert sd == pytest.approx(WIN_SD)
    assert ci == pytest.approx(WIN_CI)
    assert ci == pytest.approx(0.39259, abs=1e-5)
    assert all(type(value) is float for value in (mean, sd, ci))


def test_confidence_interval_of_equal_values_is_zero():
    """
    Five seeds with the same win rate have no spread.
    """
    assert ag.confidence_interval([0.5] * 5, 2.776) == (0.5, 0.0, 0.0)


def test_confidence_interval_of_one_value():
    """
    One value has a mean but no standard deviation or interval.
    """
    assert ag.confidence_interval([0.7], 2.776) == (0.7, None, None)


def test_confidence_interval_of_nothing_raises():
    """
    No values is an error, not a nan.
    """
    with pytest.raises(ValueError):
        ag.confidence_interval([], 2.776)


# --- Combining -------------------------------------------------------------------


def test_aggregate_five_seeds_on_one_map():
    """
    Five seeds on one map give one row: the label, the seeds, the episodes,
    and mean_win's mean, sd, interval and count.
    """
    (row,) = ag.aggregate(five_seeds(), FIVE, label="maa2c")
    assert list(row) == list(ag.AGGREGATE_COLUMNS)
    assert row["label"] == "maa2c"
    assert row["map"] == "eval_no_alarms"
    assert row["seeds"] == 5
    assert row["seed_list"] == "1 2 3 4 5"
    assert row["episodes"] == 500
    assert row["mean_win_mean"] == pytest.approx(0.6)
    assert row["mean_win_sd"] == pytest.approx(WIN_SD)
    assert row["mean_win_ci"] == pytest.approx(WIN_CI)
    assert row["mean_win_n"] == 5
    assert (row["mean_caught_mean"], row["mean_caught_ci"]) == (0.0, 0.0)


def test_aggregate_one_row_per_map_in_order():
    """
    Two maps, the seeds' rows interleaved as one maps.csv per seed gives
    them, make two rows in the order the maps first appear.
    """
    rows = []
    for seed, win in zip(range(1, 6), WINS):
        rows.append(summary_row(seed, "eval_two_alarms_avoidable", mean_win=win))
        rows.append(summary_row(seed, "baseline", mean_win=1 - win))
    result = ag.aggregate(rows, FIVE, label="maa2c")
    assert [row["map"] for row in result] == ["eval_two_alarms_avoidable", "baseline"]
    assert result[1]["mean_win_mean"] == pytest.approx(0.4)
    assert result[1]["mean_win_ci"] == pytest.approx(WIN_CI)


def test_aggregate_labels_by_algorithm_without_a_label():
    """
    Without a label each row's algorithm is its label, so IA2C and MAA2C rows
    read together make two groups.
    """
    rows = five_seeds() + [
        summary_row(seed, algorithm="heist_ia2c", mean_win=0.1) for seed in range(1, 6)
    ]
    result = ag.aggregate(rows, FIVE)
    assert [row["label"] for row in result] == ["heist_maa2c", "heist_ia2c"]
    assert result[1]["mean_win_mean"] == pytest.approx(0.1)


def test_aggregate_ratio_missing_for_some_seeds():
    """
    steps_to_win missing for two seeds (no win) gives the mean and sd of the
    three that have it, its count 3, and no interval.
    """
    rows = five_seeds()
    for row, steps in zip(rows, [None, None, 60.0, 70.0, 80.0]):
        row["steps_to_win"] = steps
    (row,) = ag.aggregate(rows, FIVE, label="x")
    assert row["steps_to_win_mean"] == pytest.approx(70.0)
    assert row["steps_to_win_sd"] == pytest.approx(10.0)
    assert row["steps_to_win_ci"] is None
    assert row["steps_to_win_n"] == 3


def test_aggregate_ratio_missing_for_every_seed():
    """
    A ratio no seed has is empty throughout, with count 0.
    """
    (row,) = ag.aggregate(five_seeds(steps_to_win=None), FIVE, label="x")
    assert (row["steps_to_win_mean"], row["steps_to_win_sd"]) == (None, None)
    assert (row["steps_to_win_ci"], row["steps_to_win_n"]) == (None, 0)


def test_aggregate_ratio_of_one_seed():
    """
    A ratio only one seed has gives its value, no sd and no interval.
    """
    rows = five_seeds(steps_to_win=None)
    rows[4]["steps_to_win"] = 55.0
    (row,) = ag.aggregate(rows, FIVE, label="x")
    assert row["steps_to_win_mean"] == 55.0
    assert (row["steps_to_win_sd"], row["steps_to_win_ci"]) == (None, None)
    assert row["steps_to_win_n"] == 1


@pytest.mark.parametrize(
    "change",
    ["four seeds", "six seeds", "seed twice", "episodes differ"],
)
def test_aggregate_refuses_a_bad_group(change):
    """
    A group without exactly the config's seeds, with a seed twice, or with
    seeds evaluated on different episode counts is refused, naming the label
    and the map.
    """
    rows = five_seeds("eval_no_alarms")
    if change == "four seeds":
        rows = rows[:4]
    elif change == "six seeds":
        rows.append(summary_row(6))
    elif change == "seed twice":
        rows[4] = summary_row(1)
    else:
        rows[4]["episodes"] = 20
    with pytest.raises(ValueError, match="eval_no_alarms") as error:
        ag.aggregate(rows, FIVE, label="maa2c")
    assert "maa2c" in str(error.value)


def test_aggregate_with_another_seed_count():
    """
    The seed count comes from the config, not a fixed 5.
    """
    (row,) = ag.aggregate(five_seeds()[:3], AggregateConfig(3, 4.303), label="x")
    assert row["seeds"] == 3
    assert row["mean_win_ci"] == pytest.approx(4.303 * 0.2 / math.sqrt(3))


# --- The command line ------------------------------------------------------------


def write_seed_files(folder, rows):
    """
    One maps.csv per seed, as evaluate.py writes them into each run's own
    folder. Returns the paths.
    """
    paths = []
    for seed in sorted({row["seed"] for row in rows}):
        seed_rows = [row for row in rows if row["seed"] == seed]
        path = folder / f"seed{seed}" / "7_full" / "eval" / "s30000000" / "maps.csv"
        paths.append(write_summary(path, seed_rows))
    return paths


def test_main_writes_the_combined_csv(tmp_path, capsys):
    """
    Done when, end to end: five seeds' maps.csv give a CSV with one row per
    map holding the hand-worked interval, and one printed line per map.
    """
    paths = write_seed_files(tmp_path, five_seeds())
    out = tmp_path / "maa2c.csv"
    assert ag.main([*map(str, paths), "--label", "maa2c", "--out", str(out)]) == 0
    (row,) = read_aggregate(out)
    assert row["label"] == "maa2c"
    assert float(row["mean_win_mean"]) == pytest.approx(0.6)
    assert float(row["mean_win_ci"]) == pytest.approx(WIN_CI)
    assert capsys.readouterr().out.splitlines() == [
        "maa2c eval_no_alarms: win rate 0.600 +/- 0.393 over 5 seeds"
    ]


def read_aggregate(path):
    """
    The rows of an aggregate CSV, as dicts of strings, after checking its
    header.
    """
    with open(path, newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        assert reader.fieldnames == list(ag.AGGREGATE_COLUMNS)
        return list(reader)


def test_main_bad_input_leaves_the_old_result(tmp_path):
    """
    Four seeds instead of five fail before --out is touched, so an old result
    stays.
    """
    paths = write_seed_files(tmp_path, five_seeds()[:4])
    out = tmp_path / "maa2c.csv"
    out.write_text("old", encoding="utf-8")
    with pytest.raises(ValueError):
        ag.main([*map(str, paths), "--out", str(out)])
    assert out.read_text(encoding="utf-8") == "old"


def test_main_needs_out(tmp_path):
    """
    --out is required (exit code 2).
    """
    paths = write_seed_files(tmp_path, five_seeds())
    with pytest.raises(SystemExit) as error:
        ag.main([str(path) for path in paths])
    assert error.value.code == 2


def test_module_help_runs():
    """
    python -m heist_env.aggregate --help works from the repo root.
    """
    result = subprocess.run(
        [sys.executable, "-m", "heist_env.aggregate", "--help"],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0
    assert "--label" in result.stdout
