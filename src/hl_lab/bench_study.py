"""Fit physical calibration archives and score recorded bench interventions."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .control import SOFT_LIMIT
from .experiment import DEADLINE_US, SELECTION_HORIZON, _recovery
from .identifier import MIN_STEPS, Identification, Snapshot
from .memory import Archive, Experience
from .model import DT, Structure
from .study import interval

PHYSICAL_PHASES = {"link", "delay", "compound", "return"}


@dataclass(frozen=True)
class BenchTrial:
    metadata: dict
    frames: list[dict]
    summary: dict

    @classmethod
    def read(cls, path: Path) -> "BenchTrial":
        metadata, frames, summary = None, [], {"status": "unfinished"}
        with path.open() as handle:
            for line in handle:
                if not line.endswith("\n"):
                    break
                entry = json.loads(line)
                match entry["type"]:
                    case "run":
                        if metadata is not None or frames:
                            raise ValueError(f"multiple trials in {path}")
                        metadata = entry
                    case "sample":
                        if entry["step"] != len(frames):
                            raise ValueError(f"noncontiguous samples in {path}")
                        frames.append(entry)
                    case "summary":
                        summary = entry
        if metadata is None or metadata["source"] != "hardware":
            raise ValueError(f"expected a physical bench trace in {path}")
        return cls(metadata, frames, summary)

    @property
    def provenance(self) -> str:
        return f"{self.metadata['rig_id']}/{self.metadata['scenario']}/{self.metadata['seed']}"

    def calibration(self) -> Experience:
        if self.summary["status"] != "finished" or len(self.frames) < MIN_STEPS + 1:
            raise ValueError(f"calibration needs a completed, sufficiently long trial: {self.provenance}")
        tail = self.frames[-(MIN_STEPS + 1) :]
        flags = tail[-1]["switches"]
        if any(row["switches"] != flags for row in tail):
            raise ValueError(f"calibration needs a stable final interval: {self.provenance}")
        y = np.asarray([row["observed"] for row in tail])
        u = np.asarray([row["command"] for row in tail[:-1]])
        structure = Structure("linear", 10 if flags & 2 else 0, 1 if flags & 1 else 0)
        fit = Identification(Snapshot(y, u), "linear").fit(structure)
        if fit.residual > 0.006 or not fit.gain_ok or fit.excitation < 0.00012:
            raise ValueError(f"calibration residual or excitation failed: {self.provenance}")
        return Experience.from_fit(fit, self.provenance)

    def score(self) -> dict:
        metadata, frames = self.metadata, self.frames
        scenario = metadata["scenario"]
        transitions = [i for i in range(1, len(frames)) if frames[i]["switches"] != frames[i - 1]["switches"]]
        needed = {"nominal": 0, "load": 4, "link": 1, "delay": 2, "compound": 3, "return": 0}[scenario]
        arrival = [i for i in transitions if frames[i]["switches"] == needed]
        conditions_ok = bool(frames and frames[0]["switches"] == 0 and frames[-1]["switches"] == needed)
        conditions_ok &= (scenario == "nominal" and not transitions) or bool(arrival)
        if scenario == "return":
            conditions_ok &= any(frames[i]["switches"] == 2 for i in transitions)
        first = transitions[0] if transitions else min(220, len(frames))
        onset = arrival[0] if arrival else first
        if scenario == "return":
            onset = next((i for i in transitions if frames[i]["switches"] == 2), onset)
        events = [entry for entry in frames if entry["event"] == "phase-switch"]
        false_switches = sum(entry["controller"] != entry["truth"] for entry in events)
        after = [entry for entry in events if entry["step"] >= onset]
        first_match = bool(
            onset < len(frames)
            and after
            and after[0]["controller"] == frames[onset]["truth"]
            and after[0]["controller"] == after[0]["truth"]
        )
        detection = (after[0]["step"] - onset) * DT if first_match else None
        errors = [float(np.mean(np.abs(np.asarray(entry["observed"]) - entry["target"]))) for entry in frames]
        recovery = _recovery(errors[onset:])
        duration = errors[first:]
        soft_ticks = sum(max(entry["observed"]) > SOFT_LIMIT for entry in frames)
        complete = self.summary["status"] == "finished" and conditions_ok
        onset_labeled = scenario in PHYSICAL_PHASES and bool(arrival)
        return {
            "scenario": scenario,
            "mode": metadata["mode"],
            "seed": metadata["seed"],
            "rig_id": metadata["rig_id"],
            "complete": complete,
            "status": self.summary["status"],
            "error": self.summary.get("error"),
            "conditions_ok": conditions_ok,
            "interventions": transitions,
            "post_mae": float(np.mean(duration)) if duration else None,
            "guarded_ticks": sum(entry["guarded"] for entry in frames),
            "false_switches": false_switches,
            "soft_limit_ticks": soft_ticks,
            "detection_s": detection if onset_labeled else None,
            "return_s": _return_latency(events, arrival) if scenario == "return" else None,
            "recovery_s": recovery,
            "one_shot": bool(
                complete
                and onset_labeled
                and detection is not None
                and detection <= SELECTION_HORIZON
                and recovery is not None
                and recovery <= SELECTION_HORIZON
                and not (false_switches or soft_ticks)
            ),
            "command_deadline_us": DEADLINE_US,
            "board_command_p99_us": self.summary.get("board_command_p99_us"),
            "board_interval_p99_us": self.summary.get("board_interval_p99_us"),
        }


def _return_latency(events: list[dict], arrivals: list[int]) -> float | None:
    if not arrivals:
        return None
    first = next((event for event in events if event["step"] >= arrivals[0]), None)
    if first and first["truth"] == first["controller"]:
        return (first["step"] - arrivals[0]) * DT
    return None


def calibrate(paths: list[Path]) -> Archive:
    records = [BenchTrial.read(path).calibration() for path in paths]
    if len({item.trial for item in records}) != len(records):
        raise ValueError("physical calibration trials need distinct rig, scenario and seed combinations")
    return Archive.compact(records)


def report(paths: list[Path], output: Path) -> dict:
    rows = [BenchTrial.read(path).score() for path in paths]
    keys = {(row["rig_id"], row["scenario"], row["seed"], row["mode"]) for row in rows}
    if len(keys) != len(rows):
        raise ValueError("bench report trials need distinct rig, scenario, seed and controller combinations")
    fixed = {(row["rig_id"], row["scenario"], row["seed"]): row for row in rows if row["mode"] == "fixed"}
    groups: dict[tuple[str, str], list[dict]] = {}
    for row in rows:
        groups.setdefault((row["scenario"], row["mode"]), []).append(row)
    summary = []
    for (scenario, mode), trials in groups.items():
        changes = []
        for trial in trials:
            paired = fixed.get((trial["rig_id"], scenario, trial["seed"]))
            if (
                trial["complete"]
                and trial["post_mae"] is not None
                and paired
                and paired["complete"]
                and paired["post_mae"] is not None
            ):
                changes.append(trial["post_mae"] - paired["post_mae"])
        summary.append(
            {
                "scenario": scenario,
                "mode": mode,
                "attempted": len(trials),
                "completed": sum(trial["complete"] for trial in trials),
                "one_shot": sum(trial["one_shot"] for trial in trials),
                "paired_trials": len(changes),
                "paired_delta": float(np.mean(changes)) if changes else None,
                "paired_ci95": interval(np.asarray(changes)),
            }
        )
    data = {"version": 1, "summary": summary, "trials": rows}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    return data
