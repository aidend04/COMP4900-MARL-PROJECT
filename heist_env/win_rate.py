"""Mean win rate across seeds, with a confidence interval.

Two uses, both on folders that hold one ``seed<k>`` folder per seed:

Evaluation (the main result): each seed's ``maps.csv`` from
``heist_env.evaluate``. A seed's win rate is the mean of ``mean_win`` over the
maps, without ``baseline``.

    python -m heist_env.win_rate outputs/eval/final/heist_mappo

Training (win rate against environment steps): each seed's ``results.csv``
files, one per curriculum stage, joined end to end. Steps are cut into bins and
each bin gets a mean and an interval across the seeds.

    python -m heist_env.win_rate --training outputs/curriculum/final/heist_mappo

Give several folders to compare runs, ``--confidence 0.95`` for a 95% interval
(the default is 90%), ``--seeds 1 3 4`` to use only some seeds and
``--out file.csv`` to save the table. The interval is
``mean +/- t * s / sqrt(n)``: s is the standard deviation across the n seeds
and t is Student's t for n - 1 degrees of freedom. One seed has no interval.
"""

import argparse
import csv
import math
import statistics
from pathlib import Path

# Two-sided Student's t values for 1 to 9 degrees of freedom (2 to 10 seeds).
T_VALUES = {
    0.80: [3.078, 1.886, 1.638, 1.533, 1.476, 1.440, 1.415, 1.397, 1.383],
    0.90: [6.314, 2.920, 2.353, 2.132, 2.015, 1.943, 1.895, 1.860, 1.833],
    0.95: [12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262],
    0.99: [63.657, 9.925, 5.841, 4.604, 4.032, 3.707, 3.499, 3.355, 3.250],
}


def mean_and_interval(values, confidence=0.90):
    """Return (mean, half-width). The half-width is None for one value."""
    mean = statistics.mean(values)
    n = len(values)
    if n < 2:
        return mean, None
    t = T_VALUES[confidence][n - 2]
    return mean, t * statistics.stdev(values) / math.sqrt(n)


def seed_folders(folder, keep=None):
    """The seed<k> folders inside a run folder, in seed order.

    keep: the seed folder names to use ("seed1", ...). None means all of them.
    """
    seeds = [p for p in Path(folder).glob("seed*") if p.is_dir()]
    if keep is not None:
        seeds = [p for p in seeds if p.name in keep]
    return sorted(seeds, key=lambda p: int(p.name[len("seed") :]))


def eval_win_rates(folder, maps=None, metric="mean_win", keep=None):
    """One number per seed: the metric's mean over the maps in maps.csv.

    maps: the map names to use. None means every map except ``baseline``.
    A map with no value for the metric (steps to win with no wins) is left
    out, and so is a seed with no value on any map.
    """
    rates = {}
    for seed in seed_folders(folder, keep):
        with open(seed / "maps.csv", newline="") as file:
            rows = list(csv.DictReader(file))
        if maps is None:
            rows = [row for row in rows if row["map"] != "baseline"]
        else:
            rows = [row for row in rows if row["map"] in maps]
        values = [float(row[metric]) for row in rows if row[metric] != ""]
        if values:
            rates[seed.name] = statistics.mean(values)
    return rates


def training_curve(seed_folder, bin_steps, metric="heist/mean_win"):
    """One seed's training curve: {bin index: mean of the metric in that bin}.

    The stage folders (1_..., 2_..., ...) are read in order. Each stage's log
    starts again at step 0, so the steps of the stages before it are added.
    """
    stages = [p for p in Path(seed_folder).iterdir() if (p / "results.csv").exists()]
    stages.sort(key=lambda p: int(p.name.split("_")[0]))
    bins = {}
    steps_before = 0
    for stage in stages:
        last_step = 0
        with open(stage / "results.csv", newline="") as file:
            for row in csv.DictReader(file):
                if not row.get("environment_steps") or not row.get(metric):
                    continue  # a row logged before any episode ended
                last_step = float(row["environment_steps"])
                index = int((steps_before + last_step) // bin_steps)
                bins.setdefault(index, []).append(float(row[metric]))
        steps_before += last_step
    return {index: statistics.mean(values) for index, values in bins.items()}


def training_table(folder, bin_steps, confidence, metric="heist/mean_win", keep=None):
    """Rows of (steps, seeds, mean, half-width) across a run folder's seeds."""
    seeds = seed_folders(folder, keep)
    curves = [training_curve(seed, bin_steps, metric) for seed in seeds]
    rows = []
    for index in sorted(set().union(*curves)):
        values = [curve[index] for curve in curves if index in curve]
        mean, half = mean_and_interval(values, confidence)
        rows.append(((index + 1) * bin_steps, len(values), mean, half))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("folders", nargs="+", help="run folders holding seed<k>/")
    parser.add_argument("--confidence", type=float, default=0.90, choices=T_VALUES)
    parser.add_argument("--training", action="store_true", help="use results.csv")
    parser.add_argument("--bin", type=float, default=1e6, help="training bin, steps")
    parser.add_argument("--out", help="also write the table to this CSV file")
    parser.add_argument("--seeds", type=int, nargs="+", help="use only these seeds")
    args = parser.parse_args()
    keep = {f"seed{k}" for k in args.seeds} if args.seeds else None

    percent = round(args.confidence * 100)
    table = []
    for folder in args.folders:
        if args.training:
            rows = training_table(folder, args.bin, args.confidence, keep=keep)
            for steps, n, mean, half in rows:
                table.append([folder, int(steps), n, mean, half])
            steps, n, mean, half = rows[-1]
            note = f"last bin, ending at {steps / 1e6:.0f}M steps"
        else:
            rates = eval_win_rates(folder, keep=keep)
            mean, half = mean_and_interval(list(rates.values()), args.confidence)
            n = len(rates)
            note = "seeds: " + ", ".join(f"{rate:.3f}" for rate in rates.values())
            table.append([folder, n, mean, half, note])
        interval = "no interval (1 seed)" if half is None else f"+/- {half:.3f}"
        print(f"{folder}: win {mean:.3f} {interval} ({percent}% CI, n={n}; {note})")

    if args.out:
        header = ["folder", "seeds", "mean_win", f"ci{percent}_half_width", "per_seed"]
        if args.training:
            header = ["folder", "steps", "seeds", "mean_win", f"ci{percent}_half_width"]
        with open(args.out, "w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(header)
            writer.writerows(table)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
