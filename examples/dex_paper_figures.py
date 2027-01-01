"""Paper figures for the ADROIT shaft-roll study."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "paper" / "figures"
DOC = ROOT / "docs" / "figures"


def _box(ax, x, y, w, h, title, detail, face):
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.012,rounding_size=0.02",
            facecolor=face,
            edgecolor="#1d3348",
            linewidth=1.0,
        )
    )
    ax.text(x + 0.02, y + h - 0.045, title, fontsize=9, color="#16324a", fontweight="bold", va="top")
    ax.text(x + 0.02, y + 0.028, detail, fontsize=7.4, color="#3d5368", va="bottom")


def _arrow(ax, start, end):
    ax.add_patch(
        FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=10, color="#275a8a", linewidth=1.1)
    )


def architecture() -> None:
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    _box(ax, 0.03, 0.62, 0.28, 0.28, "Heuristic layer", "stall window, unload, finish", "#fff4e8")
    _box(ax, 0.36, 0.62, 0.28, 0.28, "Gait and impedance", "pad target, J transpose F", "#e7f3ef")
    _box(ax, 0.69, 0.62, 0.28, 0.28, "Position servo", "u = q + tau / k", "#e8f0f8")
    _box(ax, 0.69, 0.12, 0.28, 0.28, "ADROIT plant", "MuJoCo, contacts, clip", "#f4f6f8")
    _box(ax, 0.36, 0.12, 0.28, 0.28, "Shaft-roll audit", "clip angle, retention", "#e8f0f8")
    _box(ax, 0.03, 0.12, 0.28, 0.28, "Evidence window", "20 cycles of roll", "#fff4e8")
    _arrow(ax, (0.31, 0.76), (0.36, 0.76))
    _arrow(ax, (0.64, 0.76), (0.69, 0.76))
    _arrow(ax, (0.83, 0.62), (0.83, 0.40))
    _arrow(ax, (0.69, 0.26), (0.64, 0.26))
    _arrow(ax, (0.36, 0.26), (0.31, 0.26))
    _arrow(ax, (0.17, 0.40), (0.17, 0.62))
    fig.tight_layout()
    for folder in (FIG, DOC):
        folder.mkdir(parents=True, exist_ok=True)
        fig.savefig(folder / "dex-architecture.pdf")
        fig.savefig(folder / "dex-architecture.svg")
    plt.close(fig)


def roll_trace() -> None:
    payload = json.loads((ROOT / "runs" / "dex" / "roll" / "control-check.json").read_text())
    trace = payload["trace"]
    time = [row["t"] for row in trace]
    turns = [row["turns"] for row in trace]
    tilt = [row["tilt_deg"] for row in trace]
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 4.4), sharex=True)
    axes[0].plot(time, turns, color="#1d4e79", linewidth=1.4)
    axes[0].axhline(-2.0, color="#9b4d25", linewidth=0.8, linestyle="--")
    axes[0].set_ylabel("Shaft turns")
    axes[0].set_ylim(-2.3, 0.15)
    axes[1].plot(time, tilt, color="#087e74", linewidth=1.2)
    axes[1].set_ylabel("Tilt (deg)")
    axes[1].set_xlabel("Time (s)")
    for axis in axes:
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        axis.grid(True, color="#e2e8ee", linewidth=0.6)
    fig.tight_layout()
    for folder in (FIG, DOC):
        folder.mkdir(parents=True, exist_ok=True)
        fig.savefig(folder / "shaft-roll-trace.pdf")
        fig.savefig(folder / "shaft-roll-trace.svg")
    plt.close(fig)


def main() -> None:
    architecture()
    roll_trace()
    print(f"wrote figures in {FIG}")


if __name__ == "__main__":
    main()
