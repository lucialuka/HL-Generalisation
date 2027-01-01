"""Draw the measured angle, contacts, and final ADROIT grasp."""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
from matplotlib import pyplot as plt
from PIL import Image

INK = "#182c40"
TEAL = "#087e74"
BLUE = "#275a8a"


def plot(trace, image, output, svg):
    report = json.loads(trace.read_bytes())
    samples = report["samples"]
    start, end = report["result"]["interval_samples"]
    time = np.array([row["time_s"] for row in samples])
    shaft = np.array([row["pen_axis_in_palm"] for row in samples])
    phase = np.unwrap(np.arctan2(shaft[:, 0], shaft[:, 2]))
    turns = (phase - phase[start]) / (2 * np.pi)
    contacts = np.array(
        [len(set(row["hand_contact_digits"]) - {"palm"}) for row in samples]
    )
    hold_start = time[-1] - 0.5
    if not np.isclose(turns[end], report["result"]["signed_turns"], atol=1e-12):
        raise ValueError("Plot phase differs from the verified interval")

    with plt.rc_context(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#bac8d2",
            "text.color": INK,
            "pdf.fonttype": 42,
            "svg.fonttype": "path",
        }
    ):
        figure = plt.figure(figsize=(10.4, 4.15), facecolor="white")
        grid = figure.add_gridspec(
            2,
            2,
            width_ratios=(1.9, 1.0),
            height_ratios=(3, 1.05),
            left=0.081,
            right=0.987,
            bottom=0.16,
            top=0.89,
            wspace=0.31,
            hspace=0.13,
        )
        phase_axis = figure.add_subplot(grid[0, 0])
        contact_axis = figure.add_subplot(grid[1, 0], sharex=phase_axis)
        final_axis = figure.add_subplot(grid[:, 1])
        for axes in (phase_axis, contact_axis):
            axes.axvspan(hold_start, time[-1], color="#dcefe9", zorder=0)
            axes.spines["left"].set_color("#bac8d2")
            axes.set_xlim(0, time[-1] + 0.04)
            axes.grid(axis="y", color="#e0e8ef", linewidth=0.65)
            axes.set_axisbelow(True)
        phase_axis.plot(time, turns, color="#8294a8", linewidth=1.65)
        phase_axis.plot(
            time[start : end + 1], turns[start : end + 1], color=TEAL, linewidth=2.45
        )
        phase_axis.axhline(-2, color=BLUE, linewidth=0.9, linestyle=(0, (4, 4)))
        phase_axis.scatter(time[end], turns[end], color=TEAL, s=27, zorder=4)
        phase_axis.annotate(
            "2.04-turn peak",
            xy=(time[end], turns[end]),
            xytext=(2.58, -1.86),
            arrowprops={"arrowstyle": "-", "color": TEAL},
            color=TEAL,
            va="center",
        )
        phase_axis.text(
            hold_start + 0.24, -0.30, "Final hold", color=TEAL, ha="center", fontsize=9
        )
        phase_axis.set(ylim=(-2.23, 0.15), yticks=[0, -1, -2], ylabel="Signed turns")
        phase_axis.tick_params(axis="x", labelbottom=False, length=0)
        contact_axis.fill_between(time, contacts, step="post", color="#b8d5ee")
        contact_axis.plot(
            time, contacts, drawstyle="steps-post", color=BLUE, linewidth=0.52
        )
        contact_axis.set(
            ylim=(0, max(4, int(contacts.max())) + 0.3),
            yticks=[0, 2, 4],
            ylabel="Digits",
            xlabel="Simulation time (s)",
        )

        shot = Image.open(image)
        final_axis.imshow(shot.crop((308, 124, 640, 522)))
        final_axis.set_title(
            "Final grasp in the native hand", fontsize=11, color=INK, pad=10
        )
        final_axis.axis("off")
        figure.savefig(output)
        if svg:
            figure.savefig(svg)
        plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("image", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--svg", type=Path)
    args = parser.parse_args()
    matplotlib.use("Agg")
    plot(args.trace, args.image, args.output, args.svg)


if __name__ == "__main__":
    main()
