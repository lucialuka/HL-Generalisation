"""Cross-entropy search for a continuous in-hand pen spin on the ADROIT hand.

The search scores every candidate with the strict spin audit, so a motion that
throws, tumbles, or merely rocks the pen cannot win. The plant is the
unmodified AdroitHandPen-v2 scene.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from hl_lab.dex.measure import SpinProtocol, SpinRecorder, audit
from hl_lab.dex.plant import HandPlant

# Grasp that supports the pen on side contacts rather than pressing it into the palm.
GRASP = {
    "WRJ0": -0.79,
    "WRJ1": -0.40,
    "THJ4": 0.0,
    "THJ3": 1.0,
    "THJ0": -1.3,
    "THJ1": 0.0,
    **{f"{digit}{joint}": value for digit in ("FF", "MF", "RF", "LF") for joint, value in (("J2", 0.6), ("J1", 1.0), ("J0", 1.0))},
}

# Joints the gait is allowed to modulate, and the amplitude scale of each.
MODULATED = (
    ("FFJ3", 0.35),
    ("FFJ2", 0.30),
    ("FFJ1", 0.30),
    ("MFJ3", 0.35),
    ("MFJ2", 0.30),
    ("MFJ1", 0.30),
    ("RFJ3", 0.35),
    ("RFJ2", 0.30),
    ("RFJ1", 0.30),
    ("LFJ3", 0.35),
    ("LFJ2", 0.30),
    ("LFJ1", 0.30),
    ("THJ4", 0.35),
    ("THJ3", 0.25),
    ("THJ1", 0.25),
)


def settle(plant: HandPlant, grasp: dict, seconds: float = 1.6) -> np.ndarray:
    target = plant.rest_control.copy()
    for name, value in grasp.items():
        target[plant.actuator_of_joint[name]] = value
    start = plant.rest_control.copy()
    steps = int(seconds / plant.timestep)
    ramp = max(1, int(0.4 / plant.timestep))
    for index in range(steps):
        blend = min(1.0, index / ramp)
        plant.apply(start + blend * (target - start))
        plant.step()
    return target


def rollout(parameters: np.ndarray, *, seed: int, duration: float, record: bool = False):
    """Play one gait. ``parameters`` holds frequency, then amplitude and phase per joint."""
    plant = HandPlant(seed=seed)
    plant.reset(seed)
    base = settle(plant, GRASP)
    frequency = float(parameters[0])
    amplitudes = parameters[1 : 1 + len(MODULATED)]
    phases = parameters[1 + len(MODULATED) :]
    recorder = SpinRecorder(plant) if record else None
    steps = int(duration / plant.timestep)
    lost = False
    for _ in range(steps):
        command = base.copy()
        for index, ((joint, scale), amplitude, phase) in enumerate(zip(MODULATED, amplitudes, phases)):
            actuator = plant.actuator_of_joint[joint]
            command[actuator] = base[actuator] + scale * amplitude * np.sin(
                2 * np.pi * frequency * plant.time + phase
            )
        plant.apply(command)
        plant.step(observer=recorder)
        pen = plant.pen_state()
        if np.linalg.norm(pen.centre) > 0.10 or pen.planarity < 0.55:
            lost = True
            break
    result = None
    if record and recorder is not None and recorder.samples:
        result = audit(recorder.samples, plant.timestep, SpinProtocol())
    score = score_trial(plant, lost, recorder)
    plant.close()
    return score, result, lost


def score_trial(plant: HandPlant, lost: bool, recorder: SpinRecorder | None) -> float:
    if recorder is None or not recorder.samples:
        return -10.0
    result = audit(recorder.samples, plant.timestep)
    window = result.best_window or {}
    turns = abs(float(result.net_turns))
    directed = float(result.directedness)
    airborne = float(result.airborne_fraction)
    # Reward retained, directed rotation. A drop or a tumble is worth less than standing still.
    score = turns * (0.35 + 0.65 * directed) - 1.5 * airborne
    if lost:
        score -= 2.0
    if result.sustained:
        score += 5.0
    if window:
        score -= 0.01 * float(window.get("centre_drift_mm", 0.0))
    return float(score)


def cem(seed: int, iterations: int, population: int, elite: int, duration: float, rng: np.random.Generator):
    dimension = 1 + 2 * len(MODULATED)
    mean = np.zeros(dimension)
    mean[0] = 1.2
    std = np.ones(dimension)
    std[0] = 0.4
    std[1 : 1 + len(MODULATED)] = 0.45
    std[1 + len(MODULATED) :] = 1.2
    best = (-1e9, mean.copy(), None)
    history = []
    for iteration in range(iterations):
        samples = rng.normal(mean, std, size=(population, dimension))
        samples[:, 0] = np.clip(samples[:, 0], 0.3, 3.0)
        samples[:, 1 : 1 + len(MODULATED)] = np.clip(samples[:, 1 : 1 + len(MODULATED)], -1.0, 1.0)
        scored = []
        for sample in samples:
            score, _, _ = rollout(sample, seed=seed, duration=duration, record=True)
            scored.append(score)
        scored = np.asarray(scored)
        order = np.argsort(scored)[::-1]
        elite_samples = samples[order[:elite]]
        mean = elite_samples.mean(axis=0)
        std = elite_samples.std(axis=0) + 0.05
        champion = samples[order[0]]
        score, result, lost = rollout(champion, seed=seed, duration=duration, record=True)
        history.append(
            {
                "iteration": iteration,
                "best_score": float(scored[order[0]]),
                "mean_score": float(scored.mean()),
                "champion_turns": None if result is None else result.net_turns,
                "champion_verdict": None if result is None else result.verdict,
                "lost": lost,
            }
        )
        print(
            f"iter {iteration}: best {scored[order[0]]:+.3f}  "
            f"turns {0.0 if result is None else result.net_turns:+.3f}  "
            f"verdict {None if result is None else result.verdict}  lost {lost}",
            flush=True,
        )
        if score > best[0]:
            best = (score, champion.copy(), result)
    return best, history


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--iterations", type=int, default=8)
    parser.add_argument("--population", type=int, default=24)
    parser.add_argument("--elite", type=int, default=6)
    parser.add_argument("--duration", type=float, default=6.0)
    parser.add_argument("--output", type=Path, default=Path("runs/dex/gait-search"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    best, history = cem(args.seed, args.iterations, args.population, args.elite, args.duration, rng)
    score, parameters, result = best
    payload = {
        "score": score,
        "parameters": parameters.tolist(),
        "frequency_hz": float(parameters[0]),
        "modulated": [name for name, _ in MODULATED],
        "audit": None if result is None else result.to_dict(),
        "history": history,
        "grasp": GRASP,
    }
    (args.output / "cem.json").write_text(json.dumps(payload, indent=2))
    np.save(args.output / "cem_parameters.npy", parameters)
    print(f"wrote {args.output / 'cem.json'}")


if __name__ == "__main__":
    main()
