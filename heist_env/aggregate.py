"""
Combine the seeds of one configuration (roadmap step D.4): read the per-map
summary CSVs heist_env/evaluate.py wrote for each seed (maps.csv) and give,
for each map, the mean of every metric over the seeds with its 95%
confidence interval, mean +/- t * s / sqrt(n) (CLAUDE.md, "Experiments and
metrics"). The primary result is mean_win's row per evaluation map.

Run it from the repo root, with one maps.csv per seed:

    python -m heist_env.aggregate \
        outputs/curriculum/<name>/heist_maa2c/seed*/7_full/eval/s*/maps.csv \
        --label maa2c --out outputs/eval/maa2c.csv

A group is one label and one map. The label is --label, or each row's
algorithm without it. An ablation of MAA2C has MAA2C's algorithm name, so
give it a label of its own (--label maa2c_no_comm). Each group must hold
exactly the config's seeds (5), each seed once, all with the same number of
episodes per map.

Each output row (AGGREGATE_COLUMNS) is one group: the label, the map, the
seeds and the episodes per seed, then for every summary metric
(AGGREGATE_METRICS) its mean over the seeds, the standard deviation across
seeds, the interval's half width and the number of seeds the metric had a
value for. A ratio such as steps_to_win is empty for a seed with no win, so
its mean is over the seeds that have one, and its interval is empty unless
every seed has one (the t-value belongs to the full count).
"""

import argparse
import csv
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Optional

import numpy as np
import yaml

from heist_env.evaluate import SUMMARY_COLUMNS, write_rows

REPO_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_CONFIG = REPO_ROOT / "configs" / "eval" / "aggregate.yaml"

# The keys configs/eval/aggregate.yaml must hold, and nothing else.
CONFIG_KEYS = {"seeds", "t_value"}

# A summary row's columns that say which run and map it is, before the
# metrics (heist_env/evaluate.py, SUMMARY_COLUMNS).
SUMMARY_KEY_COLUMNS = ("run", "algorithm", "seed", "checkpoint_step", "map", "episodes")

# Of those, the ones read as whole numbers. The rest are strings.
SUMMARY_INT_COLUMNS = ("seed", "checkpoint_step", "episodes")

# Every summary column after the key columns: the means and the ratios. Each
# is a float, or None where the CSV cell is empty (a ratio with nothing to
# divide by).
AGGREGATE_METRICS = SUMMARY_COLUMNS[len(SUMMARY_KEY_COLUMNS) :]

# One output row's columns, in order. seed_list is the group's seeds, sorted
# and joined by spaces ("1 2 3 4 5"). Per metric: <metric>_mean,
# <metric>_sd (ddof 1), <metric>_ci (the interval's half width: the interval
# is mean +/- ci) and <metric>_n (seeds with a value).
AGGREGATE_COLUMNS = ("label", "map", "seeds", "seed_list", "episodes") + tuple(
    f"{metric}_{part}"
    for metric in AGGREGATE_METRICS
    for part in ("mean", "sd", "ci", "n")
)


@dataclass(frozen=True)
class AggregateConfig:
    """
    configs/eval/aggregate.yaml.

    Attributes:
        seeds: Seeds per configuration, 2 or more (a standard deviation needs
            two).
        t_value: The t-value for a 95% interval with seeds - 1 degrees of
            freedom, above 0.
    """

    seeds: int
    t_value: float


def load_aggregate_config(path: Path = DEFAULT_CONFIG) -> AggregateConfig:
    """
    Read and check configs/eval/aggregate.yaml.

    Parameters:
        path: The YAML file.

    Returns:
        AggregateConfig: The file's settings, t_value as a float.

    Raises:
        ValueError: If the file is not a mapping, a key is missing or unknown
            (CONFIG_KEYS), seeds is not a whole number of 2 or more (a bool
            is not one), or t_value is not a finite number above 0.
    """
    yaml_dict = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(yaml_dict, dict):
        raise ValueError(f"{path} is not a mapping")

    if "seeds" not in yaml_dict:
        raise ValueError(f"{path} is missing the 'seeds' key")

    if "t_value" not in yaml_dict:
        raise ValueError(f"{path} is missing the 't_value' key")

    unknown = set(yaml_dict) - CONFIG_KEYS
    if unknown:
        raise ValueError(f"{path} has unknown keys: {sorted(unknown)}")

    seeds = yaml_dict["seeds"]
    if isinstance(seeds, bool) or not isinstance(seeds, int) or seeds < 2:
        raise ValueError(f"{path} has an invalid 'seeds' value: {seeds}")

    t_value = yaml_dict["t_value"]
    if (
        isinstance(t_value, bool)
        or not isinstance(t_value, (int, float))
        or not math.isfinite(t_value)
        or t_value <= 0
    ):
        raise ValueError(f"{path} has an invalid 't_value' value: {t_value}")

    return AggregateConfig(seeds=seeds, t_value=float(t_value))


def read_summaries(paths: Sequence[Path]) -> list[dict[str, Any]]:
    """
    Read summary CSVs (evaluate.py's maps.csv) into rows of typed values.

    Parameters:
        paths: The CSV files, read in order.

    Returns:
        list[dict]: Every file's rows in order, each with exactly the
        SUMMARY_COLUMNS keys: SUMMARY_INT_COLUMNS as int, the other key
        columns as str, and each AGGREGATE_METRICS column as float, or None
        for an empty cell.

    Raises:
        ValueError: If a file's header is not SUMMARY_COLUMNS (an episodes.csv
            given by mistake, or a file from an older evaluate.py), naming
            the file.
    """
    rows = []
    for path in paths:
        with path.open(newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames != list(SUMMARY_COLUMNS):
                raise ValueError(
                    f"{path} has the wrong header: {reader.fieldnames}, "
                    f"expected {list(SUMMARY_COLUMNS)}"
                )
            for row in reader:
                for col in SUMMARY_INT_COLUMNS:
                    row[col] = int(row[col])
                for col in AGGREGATE_METRICS:
                    row[col] = float(row[col]) if row[col] != "" else None
                rows.append(row)
    return rows


def confidence_interval(
    values: Sequence[float], t_value: float
) -> tuple[float, Optional[float], Optional[float]]:
    """
    The mean of some values and the half width of its interval,
    t * s / sqrt(n), s being their standard deviation with ddof 1.

    Parameters:
        values: One value per seed, at least one.
        t_value: The t-value (AggregateConfig.t_value).

    Returns:
        (mean, sd, half_width): sd and half_width are None for a single
        value. [0.2, 0.4, 0.6, 0.8, 1.0] with 2.776 gives (0.6, 0.3162...,
        0.3926...).

    Raises:
        ValueError: If values is empty.
    """
    if len(values) == 0:
        raise ValueError("confidence_interval needs at least one value")

    mean = np.mean(values)
    if len(values) == 1:
        return float(mean), None, None

    sd = np.std(values, ddof=1)
    half_width = t_value * sd / math.sqrt(len(values))

    return float(mean), float(sd), float(half_width)


def aggregate(
    rows: Sequence[Mapping[str, Any]],
    config: AggregateConfig,
    label: Optional[str] = None,
) -> list[dict[str, Any]]:
    """
    One row per label and map: every metric's mean over the seeds, with its
    interval.

    Parameters:
        rows: From read_summaries.
        config: The seed count and t-value.
        label: Every row's label, or None for each row's algorithm.

    Returns:
        list[dict]: Exactly the AGGREGATE_COLUMNS keys, one per (label, map)
        in the order each first appears in rows. For each metric, over the
        group's seeds that have a value (n of them): with n == config.seeds,
        its mean, sd and ci from confidence_interval; with 0 < n < seeds,
        its mean and sd (None for n = 1) and ci None; with n = 0, mean, sd
        and ci None. <metric>_n is n.

    Raises:
        ValueError: If a group's seed count is not config.seeds, a seed
            appears twice in a group, or the group's rows differ in episodes
            per map. Each message names the label and the map.
    """
    # Group the rows by (label, map)
    grouped_rows = {}
    for row in rows:
        group_key = (label or row["algorithm"], row["map"])
        grouped_rows.setdefault(group_key, []).append(row)

    if len(grouped_rows) == 0:
        raise ValueError("No rows to aggregate")

    # check each group that len == config.seeds, no seed twice, one episodes value
    output = []
    for (group_label, group_map), group_rows in grouped_rows.items():
        if len(group_rows) != config.seeds:
            raise ValueError(
                f"Group ({group_label}, {group_map}) has {len(group_rows)} "
                f"rows, expected {config.seeds}"
            )

        seeds = [row["seed"] for row in group_rows]
        if len(seeds) != len(set(seeds)):
            raise ValueError(
                f"Group ({group_label}, {group_map}) has duplicate seeds: {seeds}"
            )

        episodes_set = {row["episodes"] for row in group_rows}
        if len(episodes_set) != 1:
            raise ValueError(
                f"Group ({group_label}, {group_map}) has differing episodes: "
                f"{episodes_set}"
            )

        output_row = {
            "label": group_label,
            "map": group_map,
            "seeds": len(group_rows),
            "seed_list": " ".join(str(s) for s in sorted(seeds)),
            "episodes": group_rows[0]["episodes"],
        }

        # Per metric: the mean and sd over the seeds that have a value. The
        # interval only with every seed, since t_value is for config.seeds.
        for metric in AGGREGATE_METRICS:
            values = [row[metric] for row in group_rows if row[metric] is not None]
            if values:
                mean, sd, ci = confidence_interval(values, config.t_value)
            else:
                mean, sd, ci = None, None, None
            if len(values) < config.seeds:
                ci = None
            output_row[f"{metric}_mean"] = mean
            output_row[f"{metric}_sd"] = sd
            output_row[f"{metric}_ci"] = ci
            output_row[f"{metric}_n"] = len(values)

        output.append(output_row)

    return output


def build_parser() -> argparse.ArgumentParser:
    """
    The command line: python -m heist_env.aggregate --help.

    Returns:
        argparse.ArgumentParser: summaries (one or more maps.csv files),
        --label (default: each row's algorithm), --config (default
        DEFAULT_CONFIG), --out (required).
    """
    parser = argparse.ArgumentParser(
        prog="python -m heist_env.aggregate",
        description="Combine each seed's per-map summary into a mean and a 95% "
        "confidence interval per map.",
    )
    parser.add_argument(
        "summaries",
        type=Path,
        nargs="+",
        help="per-map summary CSVs (maps.csv from heist_env.evaluate), one per seed",
    )
    parser.add_argument(
        "--label",
        help="the configuration's name, e.g. maa2c_no_comm "
        "(default: each row's algorithm)",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help="seed count and t-value (default: configs/eval/aggregate.yaml)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="CSV to write, one row per label and map; replaced",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """
    Combine seeds from the command line into one CSV (--out).

    Each map's line goes to stdout too: "<label> <map>: win rate <mean:.3f>
    +/- <ci:.3f> over <seeds> seeds".

    Parameters:
        argv: The arguments, without the program name. None reads sys.argv.

    Returns:
        int: 0, the exit code.

    Raises:
        ValueError: From load_aggregate_config, read_summaries or aggregate,
            before --out is written.
    """
    args = build_parser().parse_args(argv)

    config = load_aggregate_config(args.config)

    summaries = read_summaries(args.summaries)

    aggregated_rows = aggregate(summaries, config, args.label)

    write_rows(args.out, aggregated_rows, append=False, columns=AGGREGATE_COLUMNS)

    for row in aggregated_rows:
        print(
            f"{row['label']} {row['map']}: win rate {row['mean_win_mean']:.3f} "
            f"+/- {row['mean_win_ci']:.3f} over {row['seeds']} seeds"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
