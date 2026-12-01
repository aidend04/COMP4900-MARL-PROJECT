"""Draw the result charts and write the summary table for the final runs.

    python -m heist_env.plot_results --confidence 0.90 --out docs/figures

It reads the evaluation files (outputs/eval/...) and the training logs
(outputs/curriculum/...) of the runs listed in RUNS, and writes one PNG per
chart plus summary.csv (every metric's mean and interval across seeds) into
the --out folder. heist_env.win_rate does the mean and the interval.

A second set without the seeds that ended with no working policy:

    python -m heist_env.plot_results --min-win 0.05 --out docs/figures/working_seeds

--min-win drops every seed whose evaluation win rate (7 maps) is below it,
from the evaluation charts and the training charts alike, and prints which
seeds it dropped. Each chart then says so along its bottom edge.
matplotlib comes with the codebase's requirements (see the README's Set up).
"""

import argparse
import csv
import json
import statistics
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files; no window needed
import matplotlib.pyplot as plt  # noqa: E402

from heist_env.win_rate import (  # noqa: E402
    eval_win_rates,
    mean_and_interval,
    seed_folders,
    training_table,
)

# Chart name: the run's folder under outputs/eval and outputs/curriculum.
RUNS = {
    "MAPPO": "final/heist_mappo",
    "IPPO": "final/heist_ippo",
    "MAA2C": "final/heist_maa2c",
    "IA2C": "final/heist_ia2c",
    "No communication": "final_no_communication/heist_mappo",
    "Full-duplex": "final_full_duplex/heist_mappo",
    "Memoryless": "final/heist_mappo_memoryless",
    "No alarm penalty": "final_no_alarm_penalty/heist_mappo",
    "Single exit reward": "final_single_exit_reward/heist_mappo",
}
ALGORITHMS = ["MAPPO", "IPPO", "MAA2C", "IA2C"]
ABLATIONS = ["MAPPO", "IPPO"] + list(RUNS)[4:]

# The early MAPPO runs from scratch on random maps, with no curriculum: chart
# name and the run's folder under outputs/_archive/random-maps/heist_mappo.
NO_CURRICULUM = {
    "Guard off, no hall alarms, no alarm penalty": "2026-11-18_20-25-09_random_"
    "nohall_noguard_noalarm_lr1e-4_gc0-5_ckpt1m_seed2_log_every_update",
    "Guard off, up to 1 hall alarm": "2026-11-18_22-11-00_random_1hall_noguard_"
    "lr1e-4_gc0-5_ckpt1m_seed1_log_every_update",
    "Guard on, no hall alarms": "2026-11-18_22-16-14_random_nohall_guard_"
    "alarm0-125_lr1e-4_gc0-5_ckpt1m_seed2_log_every_update",
    "Guard on, up to 2 hall alarms (full config)": "2026-11-20_15-10-31_"
    "alarm0-125_lr1e-4_gc0-5_ckpt1m_seed1_log_every_update",
}

COLOURS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]  # one per line or group
GREY = "#898781"
INK = "#0b0b0b"

# Set by --min-win: the seeds each run keeps (a run not in here keeps all of
# its seeds), and the line each chart carries to say so.
KEEP = {}
NOTE = ""

# The summary table: label, column of maps.csv.
METRICS = [
    ("win rate", "mean_win"),
    ("catch rate", "mean_caught"),
    ("timeout rate", "mean_timeout"),
    ("steal rate", "mean_steal"),
    ("steps to win", "steps_to_win"),
    ("alarm trips per episode", "mean_alarm_trips"),
    ("TRIP count per episode", "mean_trip_count"),
    ("thief messages per episode", "mean_thief_sent"),
    ("hacker messages per episode", "mean_hacker_sent"),
    ("communicator messages per episode", "mean_communicator_sent"),
    ("thief drop rate", "thief_drop_rate"),
    ("hacker drop rate", "hacker_drop_rate"),
    ("communicator drop rate", "communicator_drop_rate"),
    ("holds per episode", "mean_holds"),
    ("hold length (steps)", "mean_hold_length"),
    ("episode length (steps)", "mean_steps"),
    ("unshaped return", "unshaped_return"),
]


def new_chart(title, ylabel, width=8.0, height=4.5):
    figure, axes = plt.subplots(figsize=(width, height))
    axes.set_title(title, loc="left", fontsize=12, fontweight="bold", pad=24)
    axes.set_ylabel(ylabel)
    axes.grid(axis="y", color="#e1e0d9", linewidth=0.8)
    axes.set_axisbelow(True)
    for side in ("top", "right"):
        axes.spines[side].set_visible(False)
    return figure, axes


def rates(evals, run, **options):
    """A run's evaluation value for each seed that is kept (see KEEP)."""
    return eval_win_rates(evals / RUNS[run], keep=KEEP.get(run), **options)


def add_legend(axes):
    """The legend, in one row above the plot and under the title."""
    axes.legend(
        frameon=False, ncol=4, loc="lower left", bbox_to_anchor=(0, 1), fontsize=9
    )


def save(figure, out, name):
    if NOTE:  # the --min-win line, wrapped to the chart's width
        lines = textwrap.wrap(NOTE, int(figure.get_figwidth() * 17))
        figure.text(0.01, 0.012, "\n".join(lines), fontsize=7.5, color=GREY)
        figure.tight_layout(rect=(0, 0.015 + 0.03 * len(lines), 1, 1))
    else:
        figure.tight_layout()
    figure.savefig(out / name, dpi=200)
    plt.close(figure)
    print(f"wrote {out / name}")


def error_bar(axes, x, mean, half, cap=4):
    """Draw the interval, cut off at 0 and 1 (a win rate cannot leave them)."""
    if half is not None:
        below, above = min(half, mean), min(half, 1 - mean)
        axes.errorbar(
            x, mean, yerr=[[below], [above]], color=INK, capsize=cap, linewidth=1
        )


def wrap(name):
    return name.replace(" ", "\n")


def win_bars(names, evals, confidence, out, name, title):
    """One bar per run: mean win rate, the interval, and a dot per seed."""
    percent = round(confidence * 100)
    figure, axes = new_chart(
        title, f"Win rate (mean, {percent}% CI across seeds)", width=9
    )
    labels = []
    for x, run in enumerate(names):
        wins = list(rates(evals, run).values())
        labels.append(f"{wrap(run)}\n(n={len(wins)})")
        if not wins:  # every seed of this run was dropped
            axes.text(x, 0.03, "no seed\nkept", ha="center", fontsize=9, color=GREY)
            continue
        mean, half = mean_and_interval(wins, confidence)
        axes.bar(x, mean, width=0.6, color=COLOURS[0])
        error_bar(axes, x, mean, half)
        axes.scatter([x] * len(wins), wins, color=INK, s=14, zorder=3)
        text = f"{mean:.2f}" if half is None else f"{mean:.2f} ± {half:.2f}"
        top = max(wins + [min(1, mean + (half or 0))])
        axes.text(x, top + 0.03, text, ha="center", fontsize=9)
    axes.set_xticks(range(len(names)), labels, fontsize=9)
    axes.set_ylim(0, 1)
    save(figure, out, name)


def stage_ends(seed_folder):
    """The total steps at the end of each of a seed's stages, in millions."""
    stages = [p for p in seed_folder.iterdir() if (p / "gate.json").exists()]
    stages.sort(key=lambda p: int(p.name.split("_")[0]))
    ends, total = [], 0
    for stage in stages:
        total += json.loads((stage / "gate.json").read_text())["steps"]
        ends.append(total / 1e6)
    return ends


def draw_stage_lines(axes, names, curricula):
    """A dotted line where each stage ends and the stage's number above the plot.

    A stage ends at its gate or its step cap, so its end differs a little from
    seed to seed: the line is drawn at the mean over the seeds on the chart.
    """
    ends = []
    for run in names:
        for seed in seed_folders(curricula / RUNS[run], KEEP.get(run)):
            ends.append(stage_ends(seed))
    if not ends:
        return
    means = [statistics.mean(seed[i] for seed in ends) for i in range(len(ends[0]))]
    start = 0
    for number, end in enumerate(means, 1):
        if number < len(means):
            axes.axvline(end, color=GREY, linestyle=":", linewidth=1)
        axes.text(
            (start + end) / 2, 1.01, str(number), ha="center", fontsize=8, color=GREY
        )
        start = end


def learning_curves(names, curricula, confidence, out):
    """Training win rate against environment steps, one line per algorithm."""
    percent = round(confidence * 100)
    figure, axes = new_chart(
        "Training win rate over the 8-stage curriculum",
        f"Win rate (mean, {percent}% CI band across seeds)",
    )
    axes.set_title(
        axes.get_title(loc="left"), loc="left", fontsize=12, fontweight="bold", pad=34
    )
    for run, colour in zip(names, COLOURS):
        rows = training_table(
            curricula / RUNS[run], 2e6, confidence, keep=KEEP.get(run)
        )
        if not rows:  # every seed of this run was dropped
            continue
        steps = [row[0] / 1e6 for row in rows]
        means = [row[2] for row in rows]
        low = [max(0, row[2] - (row[3] or 0)) for row in rows]
        high = [min(1, row[2] + (row[3] or 0)) for row in rows]
        axes.plot(steps, means, color=colour, linewidth=2, label=run)
        axes.fill_between(steps, low, high, color=colour, alpha=0.15, linewidth=0)
    draw_stage_lines(axes, names, curricula)
    axes.set_xlabel(
        "Environment steps (millions). Dotted lines: where stages 1 to 8 end "
        "(mean over seeds)"
    )
    axes.set_ylim(0, 1)
    axes.legend(
        frameon=False, ncol=4, loc="lower left", bbox_to_anchor=(0, 1.04), fontsize=9
    )
    save(figure, out, "learning_curves.png")


def win_by_map(names, evals, confidence, out):
    """Grouped bars: each run's win rate on each evaluation map."""
    with open(seed_folders(evals / RUNS[names[0]])[0] / "maps.csv", newline="") as f:
        maps = [row["map"] for row in csv.DictReader(f)]
    percent = round(confidence * 100)
    figure, axes = new_chart(
        "Win rate on each evaluation map (baseline is not in the main result)",
        f"Win rate (mean, {percent}% CI across seeds)",
        width=10,
    )
    width = 0.8 / len(names)
    for i, (run, colour) in enumerate(zip(names, COLOURS)):
        for x, map_name in enumerate(maps):
            wins = list(rates(evals, run, maps=[map_name]).values())
            if not wins:
                continue
            mean, half = mean_and_interval(wins, confidence)
            position = x - 0.4 + width * (i + 0.5)
            label = run if x == 0 else None
            axes.bar(position, mean, width * 0.9, color=colour, label=label)
            error_bar(axes, position, mean, half, cap=2)
    short = [m.replace("eval_", "").replace("_", "\n") for m in maps]
    axes.set_xticks(range(len(maps)), short, fontsize=8)
    axes.set_ylim(0, 1)
    add_legend(axes)
    save(figure, out, "win_rate_by_map.png")


def outcomes(names, evals, out):
    """Stacked bars: how episodes end (win, caught, timeout), mean across seeds."""
    figure, axes = new_chart(
        "How evaluation episodes end (7 maps)", "Share of episodes", width=10
    )
    parts = [("Win", "mean_win", COLOURS[0]), ("Caught", "mean_caught", COLOURS[1])]
    parts.append(("Timeout", "mean_timeout", GREY))
    bottoms = [0.0] * len(names)
    for label, column, colour in parts:
        shares = []
        for run in names:
            values = rates(evals, run, metric=column).values()
            shares.append(statistics.mean(values) if values else 0)
        axes.bar(
            range(len(names)), shares, 0.6, bottom=bottoms, color=colour, label=label
        )
        bottoms = [b + s for b, s in zip(bottoms, shares)]
    axes.set_xticks(range(len(names)), [wrap(n) for n in names], fontsize=9)
    axes.set_ylim(0, 1)
    add_legend(axes)
    save(figure, out, "episode_outcomes.png")


def stage_end_win(stage_folder, window=1e6):
    """Mean training win rate over the last `window` steps of one stage."""
    with open(stage_folder / "results.csv", newline="") as file:
        rows = [r for r in csv.DictReader(file) if r.get("heist/mean_win")]
    last = float(rows[-1]["environment_steps"])
    recent = [r for r in rows if float(r["environment_steps"]) > last - window]
    return statistics.mean(float(r["heist/mean_win"]) for r in recent)


def win_by_stage(names, curricula, out):
    """Win rate at the end of each curriculum stage, one line per algorithm."""
    figure, axes = new_chart(
        "Training win rate at the end of each curriculum stage",
        "Win rate, last 1M steps of the stage",
        width=10,
    )
    for run, colour in zip(names, COLOURS):
        per_stage = {}
        for seed in seed_folders(curricula / RUNS[run], KEEP.get(run)):
            for stage in seed.iterdir():
                if (stage / "results.csv").exists():
                    per_stage.setdefault(stage.name, []).append(stage_end_win(stage))
        if not per_stage:  # every seed of this run was dropped
            continue
        stages = sorted(per_stage, key=lambda s: int(s.split("_")[0]))
        means = [statistics.mean(per_stage[s]) for s in stages]
        xs = range(len(stages))
        axes.plot(xs, means, color=colour, linewidth=2, marker="o", label=run)
        for x, stage in enumerate(stages):  # one small dot per seed
            dots = per_stage[stage]
            axes.scatter([x] * len(dots), dots, color=colour, s=10, alpha=0.5)
    labels = [s.replace("_", "\n", 1).replace("_", " ") for s in stages]
    axes.set_xticks(range(len(stages)), labels, fontsize=8)
    axes.set_xlabel("Line: mean across seeds. Small dots: one per seed")
    axes.set_ylim(0, 1)
    add_legend(axes)
    save(figure, out, "win_rate_by_stage.png")


def hold_lengths(names, evals, out):
    """Box plot of the hacker's hold lengths in winning evaluation episodes."""
    figure, axes = new_chart(
        "How long the hacker holds an alarm, in winning episodes (7 maps)",
        "Hold length (steps)",
    )
    data, labels = [], []
    for run in names:
        lengths = []
        for seed in seed_folders(evals / RUNS[run], KEEP.get(run)):
            with open(seed / "episodes.csv", newline="") as file:
                for row in csv.DictReader(file):
                    if row["map"] != "baseline" and float(row["win"]) > 0:
                        lengths += json.loads(row["hold_lengths"])
        if lengths:
            data.append(lengths)
            labels.append(f"{wrap(run)}\nmedian {statistics.median(lengths):.0f}")
    axes.boxplot(data, showfliers=False, medianprops={"color": COLOURS[1]})
    axes.set_xticks(range(1, len(labels) + 1), labels, fontsize=9)
    axes.set_xlabel("Box: middle half of the holds. Whiskers leave out outliers")
    axes.set_ylim(bottom=0)
    save(figure, out, "hold_lengths.png")


def messages(names, evals, out):
    """Grouped bars: the share of steps on which each agent transmits."""
    figure, axes = new_chart(
        "How often each agent transmits (evaluation, 7 maps)",
        "Messages sent per step (mean across seeds)",
        width=10,
    )
    agents = ["thief", "hacker", "communicator"]
    for i, (agent, colour) in enumerate(zip(agents, COLOURS)):
        shares = []
        for run in names:
            sent = rates(evals, run, metric=f"mean_{agent}_sent")
            steps = rates(evals, run, metric="mean_steps")
            per_seed = [sent[s] / steps[s] for s in sent]
            shares.append(statistics.mean(per_seed) if per_seed else 0)
        positions = [x - 0.4 + 0.8 / 3 * (i + 0.5) for x in range(len(names))]
        axes.bar(positions, shares, 0.24, color=colour, label=agent.capitalize())
    axes.set_xticks(range(len(names)), [wrap(n) for n in names], fontsize=9)
    axes.set_ylim(0, 1)
    add_legend(axes)
    save(figure, out, "messages_per_step.png")


def no_curriculum(archive, out, bin_steps=5e5):
    """Win rate against steps for the early runs trained without a curriculum."""
    figure, axes = new_chart(
        "MAPPO from scratch on random maps, no curriculum (one seed each)",
        "Training win rate",
    )
    for (label, folder), colour in zip(NO_CURRICULUM.items(), COLOURS):
        bins = {}
        with open(archive / folder / "results.csv", newline="") as file:
            for row in csv.DictReader(file):
                if row.get("heist/mean_win"):
                    index = int(float(row["environment_steps"]) // bin_steps)
                    bins.setdefault(index, []).append(float(row["heist/mean_win"]))
        steps = [(index + 1) * bin_steps / 1e6 for index in sorted(bins)]
        wins = [statistics.mean(bins[index]) for index in sorted(bins)]
        axes.plot(steps, wins, color=colour, linewidth=2, label=label)
    axes.set_xlabel("Environment steps (millions)")
    axes.set_ylim(0, 1.02)
    axes.legend(frameon=False, loc="lower right", bbox_to_anchor=(1, 0.04), fontsize=9)
    save(figure, out, "no_curriculum_runs.png")


def decoys(names, evals, curricula, out):
    """RQ3: TRIP (a false alarm that calls the guard) per curriculum stage, and
    the share of evaluation episodes (7 maps) that used one, with their win rate."""
    figure, (left, right) = plt.subplots(
        1, 2, figsize=(14, 4.8), gridspec_kw={"width_ratios": [1.35, 1]}
    )
    for axes in (left, right):
        axes.grid(axis="y", color="#e1e0d9", linewidth=0.8)
        axes.set_axisbelow(True)
        for side in ("top", "right"):
            axes.spines[side].set_visible(False)

    stages = []
    for run, colour in zip(names, COLOURS):
        per_stage = {}
        for seed in seed_folders(curricula / RUNS[run], KEEP.get(run)):
            for stage in seed.iterdir():
                if not (stage / "results.csv").exists():
                    continue
                with open(stage / "results.csv", newline="") as file:
                    trips = [
                        float(r["heist/mean_trip_count"])
                        for r in csv.DictReader(file)
                        if r.get("heist/mean_trip_count")
                    ]
                if trips:
                    trip_mean = statistics.mean(trips)
                    per_stage.setdefault(stage.name, []).append(trip_mean)
        if not per_stage:  # every seed of this run was dropped
            continue
        stages = sorted(per_stage, key=lambda s: int(s.split("_")[0]))
        means = [statistics.mean(per_stage[s]) for s in stages]
        left.plot(
            range(len(stages)), means, color=colour, linewidth=2, marker="o", label=run
        )
    guard = next((i for i, s in enumerate(stages) if "guard" in s), None)
    if guard is not None:
        left.axvline(guard - 0.5, color=INK, linestyle="--", linewidth=1)
        left.text(guard - 0.4, 4.5, "guard\nadded", fontsize=9, color=INK)
    left.set_yscale("symlog", linthresh=0.01)
    left.set_ylim(0, 10)
    labels = [s.replace("_", "\n", 1).replace("_", " ") for s in stages]
    left.set_xticks(range(len(stages)), labels, fontsize=8)
    left.set_ylabel("TRIP actions per episode (log scale)")
    left.set_title(
        "Training: TRIP per episode by curriculum stage",
        loc="left", fontsize=12, fontweight="bold", pad=24,
    )
    add_legend(left)

    for x, (run, colour) in enumerate(zip(names, COLOURS)):
        tripped = won = total = 0
        for seed in seed_folders(evals / RUNS[run], KEEP.get(run)):
            with open(seed / "episodes.csv", newline="") as file:
                for row in csv.DictReader(file):
                    if row["map"] == "baseline":
                        continue
                    total += 1
                    if float(row["trip_count"]) > 0:
                        tripped += 1
                        won += float(row["win"]) > 0
        if not total:
            continue
        share = tripped / total
        right.bar(x, share, width=0.6, color=colour)
        rate = f"{won / tripped * 100:.0f}% won" if tripped else "none"
        right.text(
            x, share + 0.012, f"{share * 100:.2f}% of eps\n{tripped} eps, {rate}",
            ha="center", fontsize=8.5,
        )
    right.set_xticks(range(len(names)), names, fontsize=9)
    right.set_ylim(0, 0.45)
    right.set_ylabel("Share of episodes with a TRIP")
    right.set_title(
        "Evaluation (7 maps): episodes with a TRIP",
        loc="left", fontsize=12, fontweight="bold", pad=24,
    )
    save(figure, out, "rq3_trips.png")


def write_summary(evals, confidence, out):
    """summary.csv: every metric's mean and interval across seeds, per run."""
    percent = round(confidence * 100)
    with open(out / "summary.csv", "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["run", "metric", "seeds", "mean", f"ci{percent}_half_width"])
        for run in RUNS:
            for label, column in METRICS:
                values = list(rates(evals, run, metric=column).values())
                if not values:
                    writer.writerow([run, label, 0, "", ""])
                    continue
                mean, half = mean_and_interval(values, confidence)
                half = "" if half is None else round(half, 4)
                writer.writerow([run, label, len(values), round(mean, 4), half])
    print(f"wrote {out / 'summary.csv'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--outputs", default="outputs", help="the outputs folder")
    parser.add_argument("--out", default="docs/figures", help="where the charts go")
    parser.add_argument("--confidence", type=float, default=0.90)
    parser.add_argument("--min-win", type=float, help="drop seeds that win less")
    args = parser.parse_args()
    evals = Path(args.outputs) / "eval"
    curricula = Path(args.outputs) / "curriculum"
    archive = Path(args.outputs) / "_archive" / "random-maps" / "heist_mappo"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    if args.min_win is not None:
        global NOTE
        dropped = []
        for run, folder in RUNS.items():
            wins = eval_win_rates(evals / folder)
            KEEP[run] = {seed for seed, win in wins.items() if win >= args.min_win}
            gone = [seed[len("seed") :] for seed in wins if seed not in KEEP[run]]
            if gone:
                dropped.append(f"{run} {', '.join(gone)}")
        NOTE = (
            f"Only seeds with an evaluation win rate of at least {args.min_win:.2f}. "
            f"Dropped seeds: {'; '.join(dropped) or 'none'}."
        )
        print(NOTE)

    write_summary(evals, args.confidence, out)
    title = "Evaluation win rate by algorithm (7 maps, 500 episodes each)"
    win_bars(
        ALGORITHMS, evals, args.confidence, out, "win_rate_by_algorithm.png", title
    )
    title = "Evaluation win rate: full MAPPO against each ablation"
    win_bars(ABLATIONS, evals, args.confidence, out, "win_rate_ablations.png", title)
    win_by_map(["MAPPO", "IPPO", "No communication"], evals, args.confidence, out)
    outcomes(list(RUNS), evals, out)
    hold_lengths(["MAPPO", "IPPO", "No communication", "No alarm penalty"], evals, out)
    messages(["MAPPO", "IPPO", "MAA2C", "IA2C", "Full-duplex"], evals, out)
    win_by_stage(ALGORITHMS, curricula, out)
    decoys(ALGORITHMS, evals, curricula, out)
    learning_curves(ALGORITHMS, curricula, args.confidence, out)
    if archive.exists() and args.min_win is None:  # one seed each: nothing to drop
        no_curriculum(archive, out)


if __name__ == "__main__":
    main()
