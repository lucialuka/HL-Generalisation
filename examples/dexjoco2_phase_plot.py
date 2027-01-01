"""Plot two contrasting decisions using recorded DexJoCo2 data and the fault harness."""

import argparse
from pathlib import Path

import numpy as np
from dexjoco2_tactile import (
    COLUMNS,
    DWELL,
    FORCE_THRESHOLD_N,
    MATCH_TICKS,
    MIN_ACTIVE_PADS,
    TASKS,
    evidence,
    faults,
    packed_arrays,
    transitions,
)
from matplotlib import rc_context
from matplotlib.figure import Figure
from pyarrow import parquet


def nearby(events, tick, state):
    return np.any((events[:, 1] == state) & (abs(events[:, 0] - tick) <= MATCH_TICKS))


def examples(dataset: Path, task: str):
    table = parquet.read_table(
        sorted((dataset / task / "data").rglob("*.parquet")), columns=list(COLUMNS)
    )
    loads, fresh, _ = packed_arrays(table)
    ids = table["episode_index"].to_numpy()
    false_switch, missed_switch = None, None
    for episode in np.unique(ids):
        mask = ids == episode
        force, available = loads[mask, 0], fresh[mask, 0]
        settings = np.random.SeedSequence(
            [20261231, TASKS.index(task), int(episode), 0]
        )
        measured, mask = tuple(faults(force, available, settings))[-1]
        apparent = (
            np.count_nonzero(measured >= FORCE_THRESHOLD_N, axis=1) >= MIN_ACTIVE_PADS
        )
        guarded = evidence(measured, mask)
        reference = transitions(evidence(force, available), DWELL, label_onset=True)
        persistence, verified = (
            transitions(apparent, DWELL),
            transitions(guarded, DWELL),
        )
        data = (episode, measured, mask, guarded, (reference, persistence, verified))
        if false_switch is None:
            for tick, mode in persistence:
                if (
                    14 < tick < len(force) - 22
                    and guarded[tick] < 0
                    and not nearby(reference, tick, mode)
                    and not nearby(verified, tick, mode)
                ):
                    false_switch = (tick, data)
                    break
        if missed_switch is None:
            for tick, mode in reference:
                if (
                    14 < tick < len(force) - 22
                    and nearby(persistence, tick, mode)
                    and not nearby(verified, tick, mode)
                ):
                    missed_switch = (tick, data)
                    break
        if false_switch is not None and missed_switch is not None:
            return false_switch, missed_switch
    raise ValueError("The selected task did not exhibit both illustrated outcomes")


def plot(dataset: Path, task: str, output: Path) -> None:
    figure = Figure(figsize=(8.4, 3.9), layout="constrained")
    axes = figure.subplots(2, 2, sharex="col")
    colors = ("#20629a", "#457e26", "#a15319", "#8a4a97", "#59626b")
    indicators = ("Reference", "Persistence", "Freshness aware")
    names = ("Thumb", "Index", "Middle", "Ring", "Pinky")
    for column, ((tick, case), title) in enumerate(
        zip(
            examples(dataset, task),
            ("Avoided a false switch", "Delayed beyond 200 ms"),
            strict=True,
        )
    ):
        episode, forces, mask, guarded, events = case
        first, last = tick - 14, tick + 22
        indices = np.arange(first, last)
        seconds = indices / 30
        top, bottom = axes[:, column]
        top.set_title(f"{title} · episode {episode}")
        for digit, (name, color) in enumerate(zip(names, colors, strict=True)):
            reading = np.where(mask[indices, digit], forces[indices, digit], np.nan)
            top.plot(seconds, reading, label=name, lw=1.1, color=color)
        top.axhline(FORCE_THRESHOLD_N, color="#4b4f53", lw=0.65, linestyle="--")
        top.set_yscale("symlog", linthresh=0.5)
        top.set_ylim(bottom=0)
        for offset, switch in enumerate(events):
            lookup = np.searchsorted(switch[:, 0], indices, side="right")
            values = np.r_[0, switch[:, 1]][lookup]
            bottom.step(
                seconds,
                offset + 0.55 * values,
                where="post",
                lw=1.35,
                color=("#172536", "#a15319", "#20629a")[offset],
            )
        bottom.set_yticks(np.arange(3) + 0.25, indicators)
        bottom.set_ylim(-0.12, 2.7)
        for axis in (top, bottom):
            axis.fill_between(
                seconds,
                0,
                1,
                where=guarded[indices] < 0,
                step="post",
                transform=axis.get_xaxis_transform(),
                color="#f8ca69",
                alpha=0.27,
                zorder=0,
            )
            axis.spines[["top", "right"]].set_visible(False)
            axis.tick_params(labelsize=8)
        bottom.set_xlabel("Recording time (s)", fontsize=8)
    axes[0, 0].set_ylabel("Force magnitude (N)", fontsize=9)
    axes[0, 0].legend(fontsize=6.5, ncols=3, loc="best", frameon=False)
    axes[1, 1].tick_params(labelleft=False)
    output.parent.mkdir(parents=True, exist_ok=True)
    with rc_context({"pdf.fonttype": 42}):
        figure.savefig(output, dpi=180)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--task", choices=TASKS, default="pipette_transfer")
    args = parser.parse_args()
    plot(args.dataset, args.task, args.output)
