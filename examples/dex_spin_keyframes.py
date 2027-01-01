"""Keyframe search for a retained in-hand pen rotation on the ADROIT hand.

Each candidate is a short cycle of joint targets, repeated for the length of
the trial. The score is the strict spin audit, so a throw or a rock cannot win.
The plant is the unmodified AdroitHandPen-v2 scene.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from hl_lab.dex.gait import SIDE_GRASP
from hl_lab.dex.measure import SpinProtocol, SpinRecorder, audit
from hl_lab.dex.plant import HandPlant

JOINTS = (
    "FFJ3",
    "FFJ2",
    "MFJ3",
    "MFJ2",
    "RFJ3",
    "RFJ2",
    "LFJ3",
    "LFJ2",
    "THJ4",
    "THJ3",
)
KEYFRAMES = 6


def grasp_vector(plant: HandPlant) -> np.ndarray:
    target = plant.rest_control.copy()
    for name, value in SIDE_GRASP.items():
        target[plant.actuator_of_joint[name]] = value
    return target


def settle(plant: HandPlant, target: np.ndarray) -> None:
    start = plant.rest_control.copy()
    steps = int(1.8 / plant.timestep)
    ramp = max(1, int(0.5 / plant.timestep))
    for index in range(steps):
        blend = min(1.0, index / ramp)
        plant.apply(start + blend * (target - start))
        plant.step()


def command_at(plant: HandPlant, base: np.ndarray, keyframes: np.ndarray, phase: float) -> np.ndarray:
    """Interpolate the cyclic keyframes. ``phase`` is in cycles."""
    scaled = (phase % 1.0) * KEYFRAMES
    index = int(scaled) % KEYFRAMES
    blend = scaled - int(scaled)
    offsets = (1.0 - blend) * keyframes[index] + blend * keyframes[(index + 1) % KEYFRAMES]
    command = base.copy()
    limits = plant.control_range
    for joint, offset in zip(JOINTS, offsets):
        actuator = plant.actuator_of_joint[joint]
        command[actuator] = np.clip(base[actuator] + offset, limits[actuator, 0], limits[actuator, 1])
    return command


def rollout(parameters: np.ndarray, *, seed: int, duration: float, period: float):
    plant = HandPlant(seed=seed)
    plant.reset(seed)
    base = grasp_vector(plant)
    settle(plant, base)
    keyframes = parameters.reshape(KEYFRAMES, len(JOINTS))
    recorder = SpinRecorder(plant)
    steps = int(duration / plant.timestep)
    lost = False
    for _ in range(steps):
        phase = (plant.time % period) / period
        plant.apply(command_at(plant, base, keyframes, phase))
        plant.step(observer=recorder)
        pen = plant.pen_state()
        if np.linalg.norm(pen.centre) > 0.10 or pen.planarity < 0.55:
            lost = True
            break
    result = audit(recorder.samples, plant.timestep, SpinProtocol())
    plant.close()
    turns = abs(result.net_turns)
    score = turns * (0.25 + 0.75 * result.directedness) - 2.0 * result.airborne_fraction
    if lost:
        score -= 2.0
    if result.sustained:
        score += 5.0
    return float(score), result, lost


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--iterations", type=int, default=8)
    parser.add_argument("--population", type=int, default=20)
    parser.add_argument("--elite", type=int, default=5)
    parser.add_argument("--duration", type=float, default=6.0)
    parser.add_argument("--period", type=float, default=0.8)
    parser.add_argument("--output", type=Path, default=Path("runs/dex/keyframe-search"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(args.seed)
    dimension = KEYFRAMES * len(JOINTS)
    mean = np.zeros(dimension)
    std = np.full(dimension, 0.18)
    best = (-1e9, mean.copy(), None, True)
    history = []
    for iteration in range(args.iterations):
        samples = np.clip(rng.normal(mean, std, size=(args.population, dimension)), -0.45, 0.45)
        scores = []
        for sample in samples:
            score, _, _ = rollout(sample, seed=0, duration=args.duration, period=args.period)
            scores.append(score)
        scores = np.asarray(scores)
        order = np.argsort(scores)[::-1]
        elite = samples[order[: args.elite]]
        mean = elite.mean(axis=0)
        std = elite.std(axis=0) + 0.03
        score, result, lost = rollout(samples[order[0]], seed=0, duration=args.duration, period=args.period)
        history.append(
            {
                "iteration": iteration,
                "best_score": float(scores[order[0]]),
                "turns": result.net_turns,
                "verdict": result.verdict,
                "sustained": result.sustained,
                "lost": lost,
            }
        )
        print(
            f"iter {iteration}: score {scores[order[0]]:+.3f} turns {result.net_turns:+.3f} "
            f"{result.verdict} sustained {result.sustained} lost {lost}",
            flush=True,
        )
        if score > best[0]:
            best = (score, samples[order[0]].copy(), result, lost)

    score, parameters, result, lost = best
    payload = {
        "score": score,
        "lost": lost,
        "period_s": args.period,
        "joints": list(JOINTS),
        "keyframes": parameters.reshape(KEYFRAMES, len(JOINTS)).tolist(),
        "audit": None if result is None else result.to_dict(),
        "history": history,
    }
    (args.output / "search.json").write_text(json.dumps(payload, indent=2))
    np.save(args.output / "parameters.npy", parameters)
    print(f"wrote {args.output / 'search.json'}")


if __name__ == "__main__":
    main()
