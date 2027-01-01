"""Reproduce the retained shaft-roll audits, including the 1 mm pen shifts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from hl_lab.dex.impedance import impedance_targets
from hl_lab.dex.measure import SpinProtocol, SpinRecorder, audit
from hl_lab.dex.plant import HandPlant
from hl_lab.dex.roll import RollRecorder
from hl_lab.dex.roll_gait import RollGait, RollGaitConfig

SHIFTS_MM = ((0.0, 0.0), (1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0), (1.5, -1.0))


def _shift_pen(plant: HandPlant, dx_mm: float, dy_mm: float) -> None:
    plant.data.qpos[plant.model.joint("OBJTx").qposadr[0]] += dx_mm / 1000.0
    plant.data.qpos[plant.model.joint("OBJTy").qposadr[0]] += dy_mm / 1000.0
    mujoco.mj_forward(plant.model, plant.data)


def _impedance_step() -> dict:
    plant = HandPlant(seed=0)
    plant.reset(0)
    start = plant.tip_position("ff")
    goal = start + np.array([0.0, 0.0, 0.008])
    errors = []
    try:
        for _ in range(int(0.8 / plant.timestep)):
            command = impedance_targets(plant, "ff", goal)
            target = plant.data.ctrl.copy()
            target[plant.digit_actuators["ff"]] = command.targets
            plant.apply(target)
            plant.step()
            errors.append(float(np.linalg.norm(goal - plant.tip_position("ff"))))
        return {
            "digit": "ff",
            "goal_offset_m": [0.0, 0.0, 0.008],
            "duration_s": 0.8,
            "initial_error_mm": 8.0,
            "final_error_mm": 1000.0 * errors[-1],
            "rms_error_mm": 1000.0 * float(np.sqrt(np.mean(np.square(errors)))),
        }
    finally:
        plant.close()


def _trial(shift: tuple[float, float], *, heading: bool, trace: bool) -> dict:
    plant = HandPlant(seed=0)
    plant.reset(0)
    _shift_pen(plant, *shift)
    heading_recorder = SpinRecorder(plant) if heading else None
    roll_recorder = {"value": None}
    samples = []

    def observe(current: HandPlant) -> None:
        if heading_recorder is not None:
            heading_recorder(current)
        if roll_recorder["value"] is None:
            roll_recorder["value"] = RollRecorder(current)
        roll_recorder["value"](current)
        if trace and len(roll_recorder["value"].samples) % 50 == 0:
            sample = roll_recorder["value"].samples[-1]
            samples.append(
                {
                    "t": sample.time_s,
                    "turns": sample.roll_rad / (2 * np.pi),
                    "dist_mm": 1000.0 * sample.palm_distance_m,
                    "tilt_deg": sample.tilt_deg,
                }
            )

    result = RollGait(plant, RollGaitConfig(seed=0)).run(observer=observe)
    payload = {
        "shift_mm": [shift[0], shift[1]],
        "lost": result.lost,
        "cycles": result.cycles,
        "adaptations": result.adaptations,
        "hold_drift_deg": result.hold_drift_deg,
        "audit": result.audit,
    }
    if heading_recorder is not None:
        heading_audit = audit(heading_recorder.samples, plant.timestep, SpinProtocol())
        payload["heading"] = {
            "verdict": heading_audit.verdict,
            "sustained": heading_audit.sustained,
            "net_turns": heading_audit.net_turns,
            "directedness": heading_audit.directedness,
        }
    if trace:
        payload["trace"] = samples
    plant.close()
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("runs/dex/roll"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    perturbations = [_trial(shift, heading=shift == (0.0, 0.0), trace=shift == (0.0, 0.0)) for shift in SHIFTS_MM]
    nominal = perturbations[0]
    heading = {
        "scope": "Strict heading audit of the current shaft-roll gait on the nominal ADROIT reset",
        "shaft_turns": nominal["audit"]["net_turns"],
        "heading_verdict": nominal["heading"]["verdict"],
        "heading_net_turns": nominal["heading"]["net_turns"],
        "heading_directedness": nominal["heading"]["directedness"],
        "heading_sustained": nominal["heading"]["sustained"],
    }
    control = {
        "impedance": _impedance_step(),
        "roll": {key: nominal[key] for key in ("audit", "cycles", "lost", "adaptations", "hold_drift_deg")},
        "trace": nominal["trace"],
    }
    (args.output / "shaft-roll-nominal.json").write_text(json.dumps({k: nominal[k] for k in nominal if k not in {"heading", "trace"}}, indent=2))
    (args.output / "shaft-roll-perturbations.json").write_text(
        json.dumps([{k: row[k] for k in row if k not in {"heading", "trace"}} for row in perturbations], indent=2)
    )
    (args.output / "heading-during-roll.json").write_text(json.dumps(heading, indent=2))
    (args.output / "control-check.json").write_text(json.dumps(control))
    print(json.dumps({"nominal": nominal["audit"], "cycles": nominal["cycles"], "heading": heading, "shifts": [
        {"shift_mm": row["shift_mm"], "sustained": row["audit"]["sustained"], "turns": row["audit"]["net_turns"], "directedness": row["audit"]["directedness"], "lost": row["lost"]}
        for row in perturbations
    ]}, indent=2))


if __name__ == "__main__":
    main()
