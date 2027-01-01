"""Reproducible plant perturbations, timing boundaries, and trace capture."""

import json
import platform
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter_ns, sleep

import mujoco
import numpy as np

from .acrobat import Acrobat, Release
from .cloth import Cloth, Material
from .pen import Pen, PenSpec
from .scenes import Task

TASKS = {"cloth": Cloth, "acrobat": Acrobat, "pen": Pen}
MODES = ("fixed", "gain", "hybrid")
PROFILES = {
    "cloth": ("nominal", "material", "geometry", "compound"),
    "acrobat": ("nominal", "flight", "contact", "compound"),
    "pen": ("nominal", "inertia", "surface", "pose", "compound"),
}
DEVELOPMENT_SEEDS = (311, 313, 317)
TEST_SEEDS = tuple(range(8101, 8121))
OBSERVATION_RATE = 30


def disturbance(task: str, profile: str, seed: int) -> Material | Release | PenSpec:
    if task not in PROFILES or profile not in PROFILES[task]:
        raise ValueError(f"Unknown perturbation {task}/{profile}")
    random = np.random.default_rng(seed).uniform
    if task == "cloth":
        material = profile in ("material", "compound")
        geometry = profile in ("geometry", "compound")
        return Material(
            friction=float(random(0.67, 0.97) if material else random(0.30, 0.52)),
            young=float(random(100_000, 280_000) if material else random(165_000, 195_000)),
            step_height=float(random(0.127, 0.155) if geometry else random(0.077, 0.095)),
            offset=float(random(-0.041, 0.041) if geometry else random(-0.012, 0.012)),
            clearance=float(random(0.151, 0.164) if geometry else random(0.170, 0.191)),
        )
    if task == "acrobat":
        flight = profile in ("flight", "compound")
        contact = profile in ("contact", "compound")
        return Release(
            angular_speed=float(random(7.92, 9.65) if flight else random(8.46, 8.88)),
            vertical_speed=float(random(2.81, 3.15) if flight else random(2.89, 3.02)),
            horizontal_speed=float(random(-0.57, 0.57) if contact else random(-0.10, 0.10)),
            lateral_speed=float(random(-0.28, 0.28) if contact else random(-0.04, 0.04)),
            friction=float(random(0.33, 0.72) if contact else random(0.71, 0.89)),
            roll=float(random(-0.14, 0.14) if contact else random(-0.035, 0.035)),
            yaw_rate=float(random(-0.47, 0.47) if contact else random(-0.07, 0.07)),
            rise=float(random(0.45, 0.51) if flight else random(0.47, 0.49)),
        )
    inertia = profile in ("inertia", "compound")
    surface = profile in ("surface", "compound")
    pose = profile in ("pose", "compound")
    return PenSpec(
        mass=float(random(0.011, 0.021) if inertia else random(0.0135, 0.0145)),
        length=float(random(0.131, 0.162) if inertia else random(0.144, 0.148)),
        pad_friction=float(random(0.33, 0.85) if surface else random(0.49, 0.61)),
        yaw=float(random(-0.25, 0.25) if pose else random(-0.04, 0.04)),
        shift=float(random(-0.004, 0.004) if pose else random(-0.0005, 0.0005)),
    )


def build(
    task: str, profile: str, seed: int, mode: str, params: dict | None = None, *, fine: bool = False
) -> Task:
    settings = dict(params or {})
    if fine:
        settings["dt"] = 0.0005
    if task == "cloth" and fine:
        settings["resolution"] = (15, 7)
    return TASKS[task](disturbance(task, profile, seed), mode=mode, **settings)


@dataclass
class Trial:
    outcome: dict
    transitions: list[dict]
    time: list[float]
    qpos: list[np.ndarray]
    qvel: list[np.ndarray]
    control: list[np.ndarray]


def _timings(latencies_ns: np.ndarray, budget: float) -> dict:
    phases = ("controller", "physics", "measurement", "tick")
    statistics = np.percentile(latencies_ns, [50, 95, 99, 100], axis=0) / 1000
    timing = {
        f"{phase}_{key}_us": float(statistics[i, j])
        for i, key in enumerate(("p50", "p95", "p99", "max"))
        for j, phase in enumerate(phases)
    }
    timing["deadline_misses"] = int((latencies_ns[:, -1] > budget * 1e9).sum())
    return timing


def integrate(
    task: Task,
    *,
    batch: bool = True,
    capture: bool = False,
    pace: bool = False,
    audit: bool = False,
    publish: Callable[[Task], None] | None = None,
) -> Trial:
    model, data = task.model, task.data
    steps = round(task.duration / task.period)
    substeps = round(task.period / model.opt.timestep)
    if abs(substeps * model.opt.timestep - task.period) > 1e-10:
        raise ValueError("Control period must contain an integer number of physics steps")
    latencies = np.empty((steps, 4), dtype=np.int64)
    result = Trial({}, [], [], [], [], [])
    audit_substep = getattr(task, "audit_substep", None) if audit else None
    previous_phase = None
    next_capture = 0.0
    started = perf_counter_ns()
    for k in range(steps):
        begin = perf_counter_ns()
        task.command()
        commanded = perf_counter_ns()
        if batch and audit_substep is None:
            mujoco.mj_step(model, data, nstep=substeps)
        else:
            for _ in range(substeps):
                mujoco.mj_step(model, data)
                if audit_substep:
                    audit_substep()
        integrated = perf_counter_ns()
        task.observe()
        observed = perf_counter_ns()
        latencies[k] = commanded - begin, integrated - commanded, observed - integrated, observed - begin
        if task.phase != previous_phase:
            result.transitions.append({"time_s": float(data.time), "phase": task.phase})
            previous_phase = task.phase
        if data.time + 1e-9 >= next_capture:
            if capture:
                result.time.append(float(data.time))
                result.qpos.append(data.qpos.copy())
                result.qvel.append(data.qvel.copy())
                result.control.append(data.ctrl.copy())
            if publish:
                publish(task)
            next_capture += 1.0 / OBSERVATION_RATE
        if pace:
            sleep(max(0.0, ((k + 1) * task.period * 1e9 + started - perf_counter_ns()) / 1e9))
    result.outcome = task.metrics()
    result.outcome.update(_timings(latencies, task.period))
    result.outcome.update(
        finite=bool(np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all()),
        warnings=int(data.warning.number.sum()),
        contacts_at_end=int(data.ncon),
        nv=model.nv,
        actuators=model.nu,
        ticks=steps,
        substeps=substeps,
        dt_s=model.opt.timestep,
        control_period_s=task.period,
        wall_s=(perf_counter_ns() - started) / 1e9,
        contact_audited=audit_substep is not None,
    )
    result.outcome["success"] = bool(
        result.outcome["success"] and result.outcome["finite"] and not result.outcome["warnings"]
    )
    return result


def run_case(
    task: str,
    profile: str,
    seed: int,
    mode: str,
    params: dict | None = None,
    *,
    fine: bool = False,
    batch: bool = True,
    capture: bool = False,
    pace: bool = False,
    audit: bool = False,
    publish: Callable[[Task], None] | None = None,
) -> tuple[Task, Trial]:
    plant = build(task, profile, seed, mode, params, fine=fine)
    trial = integrate(plant, batch=batch, capture=capture, pace=pace, audit=audit, publish=publish)
    trial.outcome.update(
        task=task,
        profile=profile,
        seed=seed,
        mode=mode,
        fine=fine,
        native_substeps=batch and not trial.outcome["contact_audited"],
        plant=asdict(disturbance(task, profile, seed)),
        parameters=params or {},
    )
    return plant, trial


def environment() -> dict:
    return {
        "mujoco": mujoco.__version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
    }


def record(directory: Path, plant: Task, trial: Trial) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "scene.xml").write_text(plant.xml + "\n")
    report = {"environment": environment(), "outcome": trial.outcome, "transitions": trial.transitions}
    (directory / "trial.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if trial.time:
        np.savez_compressed(
            directory / "trajectory.npz",
            time=trial.time,
            qpos=trial.qpos,
            qvel=trial.qvel,
            control=trial.control,
        )
