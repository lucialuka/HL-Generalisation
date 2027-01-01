"""Plot paired ADROIT spin outcomes and the saved held-out recovery."""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
from matplotlib import pyplot as plt

INK = "#182c40"
GRAY = "#718391"
BLUE = "#2a5985"
TEAL = "#0a8076"


def read(path):
    return json.loads(path.read_bytes())


def paired(rows):
    seeds = [row["seed"] for row in rows[0]]
    turns, caught = [], []
    for case in rows:
        if [row["seed"] for row in case] != seeds or any(
            a["shift"] != b["shift"] for a, b in zip(case, rows[0], strict=True)
        ):
            raise ValueError(
                "The controllers must share the exact ordered reset states"
            )
        turns.append([abs(row["spin"]["signed_turns"]) for row in case])
        caught.append(
            [row["spin"]["sustained"] and row["hold"]["held"] for row in case]
        )
    return turns, caught


def plot(args):
    trajectories = [
        [r for r in read(p)["results"] if np.any(r["shift"])] for p in args.reports
    ]
    turns, caught = paired(trajectories)
    source = read(args.trace)
    trial, samples = source["trial"], source["samples"]
    begin, end = trial["spin"]["interval_samples"]
    shaft = np.asarray([sample["pen_axis_in_palm"] for sample in samples])
    time = np.asarray([sample["time_s"] for sample in samples])
    phase = np.unwrap(np.arctan2(shaft[:, 0], shaft[:, 2]))
    turns_in_trace = (phase[begin] - phase) / (2 * np.pi)
    if not np.isclose(turns_in_trace[end], -trial["spin"]["signed_turns"], atol=1e-12):
        raise ValueError("The plotted turns differ from the saved native score")

    with plt.rc_context(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#c1ccd4",
            "axes.labelcolor": INK,
            "text.color": INK,
            "pdf.fonttype": 42,
        }
    ):
        fig, (left, right) = plt.subplots(
            1, 2, figsize=(10.25, 4.25), width_ratios=(1.0, 1.32), layout="constrained"
        )
        for axes in (left, right):
            axes.set_axisbelow(True)
            axes.grid(axis="y", color="#e0e8ee", linewidth=0.65)
            axes.axhline(2, color=GRAY, linestyle=(0, (4, 4)), linewidth=0.9, zorder=1)

        left.plot(np.arange(3), turns, color="#b2bec7", alpha=0.68, linewidth=0.8)
        for index, color in enumerate((GRAY, BLUE, TEAL)):
            passed = np.asarray(caught[index])
            values = np.asarray(turns[index])
            left.scatter(
                np.full((~passed).sum(), index),
                values[~passed],
                s=23,
                edgecolor=color,
                facecolor="white",
                linewidth=0.95,
                zorder=3,
            )
            left.scatter(
                np.full(passed.sum(), index),
                values[passed],
                s=30,
                color=color,
                zorder=4,
            )
        left.set(
            title=f"{len(turns[0])} matched reset perturbations",
            ylabel="Largest retained excursion (turns)",
            xticks=[0, 1, 2],
            xticklabels=[
                "Fixed\nreplay",
                "Trajectory\ntracking",
                "Contact-triggered\nrecovery",
            ],
            ylim=(min(0.30, np.min(turns) - 0.06), max(2.44, np.max(turns) + 0.10)),
            xlim=(-0.22, 2.22),
        )
        left.text(1.99, 2.35, f"{sum(caught[-1])} catches", ha="right", color=TEAL)

        duration = round(time[-1], 8)
        switch, catch = [event["tick"] / 100 for event in trial["switches"]]
        right.axvspan(switch, catch, color="#e4eff7", zorder=0)
        right.axvspan(catch, duration, color="#e0f0e9", zorder=0)
        right.plot(time, turns_in_trace, color=GRAY, linewidth=1.2)
        right.plot(
            time[begin : end + 1],
            turns_in_trace[begin : end + 1],
            color=TEAL,
            linewidth=2.55,
        )
        right.scatter(time[end], turns_in_trace[end], color=TEAL, s=28, zorder=4)
        for x, label in (
            (switch / 2, "Track"),
            ((switch + catch) / 2, "Replan rotation"),
            ((catch + duration) / 2, "Catch"),
        ):
            right.text(x, 0.12, label, ha="center", color=INK, fontsize=9)
        right.set(
            title=f"Held-out reset {trial['seed']}",
            ylabel="Clockwise turns from first retained contact",
            xlabel="Simulation time (s)",
            xlim=(0, duration),
            ylim=(-0.06, 2.44),
        )
        fig.savefig(args.output)
        if args.svg:
            fig.savefig(args.svg)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, nargs=3, metavar="REPORT")
    parser.add_argument("trace", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--svg", type=Path)
    args = parser.parse_args()
    matplotlib.use("Agg")
    plot(args)


if __name__ == "__main__":
    main()
