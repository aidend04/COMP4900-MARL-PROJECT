"""Tests for heist_env.win_rate: the mean, the interval and the two readers."""

import math

import pytest

from heist_env.win_rate import (
    eval_win_rates,
    mean_and_interval,
    training_curve,
    training_table,
)


def write_csv(path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [",".join(header)] + [",".join(str(v) for v in row) for row in rows]
    path.write_text("\n".join(lines) + "\n")


def test_interval_uses_the_t_value_for_the_seed_count():
    # s = 0.2 across 3 seeds, t = 4.303 for 2 degrees of freedom (CLAUDE.md).
    mean, half = mean_and_interval([0.2, 0.4, 0.6], 0.95)
    assert mean == pytest.approx(0.4)
    assert half == pytest.approx(4.303 * 0.2 / math.sqrt(3))


def test_default_interval_is_90_percent():
    # t = 2.920 for 3 seeds at 90%.
    _, half = mean_and_interval([0.2, 0.4, 0.6])
    assert half == pytest.approx(2.920 * 0.2 / math.sqrt(3))


def test_interval_narrows_with_lower_confidence():
    values = [0.1, 0.3, 0.2, 0.5, 0.4]
    _, half_95 = mean_and_interval(values, 0.95)
    _, half_90 = mean_and_interval(values, 0.90)
    assert half_95 == pytest.approx(2.776 * 0.15811388 / math.sqrt(5))
    assert half_90 < half_95


def test_one_seed_has_no_interval():
    assert mean_and_interval([0.35]) == (0.35, None)


def test_eval_win_rate_leaves_out_baseline(tmp_path):
    header = ["map", "mean_win", "steps_to_win"]
    rows = [["baseline", 1.0, 30], ["eval_a", 0.2, 50], ["eval_b", 0.4, ""]]
    write_csv(tmp_path / "seed1" / "maps.csv", header, rows)
    write_csv(tmp_path / "seed2" / "maps.csv", header, rows)

    assert eval_win_rates(tmp_path) == pytest.approx({"seed1": 0.3, "seed2": 0.3})
    assert eval_win_rates(tmp_path, maps=["baseline"])["seed1"] == 1.0
    # A map with no value for the metric is left out of the mean.
    assert eval_win_rates(tmp_path, metric="steps_to_win")["seed1"] == 50


def test_keep_uses_only_the_named_seeds(tmp_path):
    header = ["map", "mean_win"]
    for seed, win in (("seed1", 0.4), ("seed2", 0.0), ("seed3", 0.6)):
        write_csv(tmp_path / seed / "maps.csv", header, [["eval_a", win]])
        log = tmp_path / seed / "1_only" / "results.csv"
        write_csv(log, ["environment_steps", "heist/mean_win"], [[500, win]])

    kept = {"seed1", "seed3"}

    assert eval_win_rates(tmp_path, keep=kept) == {"seed1": 0.4, "seed3": 0.6}
    steps, seeds, mean, _ = training_table(tmp_path, 1000, 0.90, keep=kept)[0]
    assert (seeds, mean) == (2, pytest.approx(0.5))
    # No seed kept: no rows, not an error.
    assert training_table(tmp_path, 1000, 0.90, keep=set()) == []


def test_training_curve_joins_the_stages_end_to_end(tmp_path):
    header = ["environment_steps", "heist/mean_win"]
    seed = tmp_path / "seed1"
    write_csv(seed / "1_first" / "results.csv", header, [[500, 0.0], [1000, 0.2]])
    write_csv(seed / "2_second" / "results.csv", header, [[500, 0.6], [1000, 1.0]])
    # A stage folder name sorts by its number, so 10_... comes after 2_...
    write_csv(seed / "10_last" / "results.csv", header, [[500, 0.5]])

    curve = training_curve(seed, bin_steps=1000)

    # Bins of 1,000 steps: stage 1 fills bins 0 and 1, stage 2 bins 1 and 2.
    assert curve == pytest.approx({0: 0.0, 1: 0.4, 2: 0.75})


def test_training_table_gives_mean_and_interval_per_bin(tmp_path):
    header = ["environment_steps", "heist/mean_win"]
    for seed, win in (("seed1", 0.2), ("seed2", 0.4), ("seed3", 0.6)):
        write_csv(tmp_path / seed / "1_only" / "results.csv", header, [[500, win]])

    rows = training_table(tmp_path, bin_steps=1000, confidence=0.95)

    steps, seeds, mean, half = rows[0]
    assert (steps, seeds) == (1000, 3)
    assert mean == pytest.approx(0.4)
    assert half == pytest.approx(4.303 * 0.2 / math.sqrt(3))
