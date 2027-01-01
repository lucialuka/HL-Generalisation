"""Measure contact-retained, directed pen revolutions in the native ADROIT hand."""

from pathlib import Path

import mujoco
import numpy as np

from .demos import load
from .model import FINGERS, make
from .validate import require_commissioning, write_report

SPIN_PROTOCOL = {
    "axis": "local S_grasp y-axis, approximately vertical in the reset pose",
    "minimum_plane_projection": 0.55,
    "retention_radius_m": 0.16,
    "minimum_normal_force_n": 0.005,
    "maximum_no_hand_contact_s": 0.08,
    "sustained_turns": 2,
}


class SpinTrace:
    """Sample the solved native contacts and ordered tip landmarks every physics step."""

    def __init__(self, task):
        self.model = model = task.model
        self.data = task.data
        self.pen = model.geom("pen").id
        self.top = model.site("object_top").id
        self.bottom = model.site("object_bottom").id
        self.palm = model.site("S_grasp").id
        palm_body = model.site_bodyid[self.palm]
        self.body_digits = {}
        for index in range(1, model.nbody):
            current = index
            while current not in (0, palm_body):
                current = model.body_parentid[current]
            if current == palm_body:
                name = model.body(index).name
                digit = next(
                    (label for code, label in FINGERS.items() if name.startswith(code)),
                    "palm",
                )
                self.body_digits[index] = digit
        self.samples = []
        self.wrench = np.zeros(6)

    def contact(self):
        m, d = self.model, self.data
        digits = set()
        other_contact = False
        normal_force = 0.0
        for index, contact in enumerate(d.contact):
            first, second = contact.geom
            if self.pen not in (first, second):
                continue
            mujoco.mj_contactForce(m, d, index, self.wrench)
            force = self.wrench[0]
            if force < SPIN_PROTOCOL["minimum_normal_force_n"]:
                continue
            other = int(m.geom_bodyid[second if first == self.pen else first])
            if other in self.body_digits:
                digits.add(self.body_digits[other])
                normal_force += force
            else:
                other_contact = True
        return digits, normal_force, other_contact

    def observe(self):
        m, d = self.model, self.data
        top = d.site_xpos[self.top]
        bottom = d.site_xpos[self.bottom]
        direction = top - bottom
        local = d.site_xmat[self.palm].reshape(3, 3).T @ (
            direction / np.linalg.norm(direction)
        )
        digits, normal_force, other_contact = self.contact()
        self.samples.append(
            {
                "time_s": float(d.time - m.opt.timestep),
                "pen_axis_in_palm": local.tolist(),
                "pen_center_m": ((top + bottom) * 0.5).tolist(),
                "palm_distance_m": float(
                    np.linalg.norm((top + bottom) * 0.5 - d.site_xpos[self.palm])
                ),
                "hand_contact_digits": sorted(digits),
                "hand_normal_force_n": float(normal_force),
                "other_contact": other_contact,
            }
        )


def rotations(samples, dt):
    """Find the largest signed phase excursion within a retained interval."""
    settings = SPIN_PROTOCOL
    max_gap = round(settings["maximum_no_hand_contact_s"] / dt)
    angles = np.array([sample["pen_axis_in_palm"] for sample in samples])[:, [2, 0]]
    # With x'=+z and y'=+x, a right-hand rotation about +y advances counterclockwise.
    phase = np.arctan2(angles[:, 1], angles[:, 0])
    has_contact = np.array([bool(sample["hand_contact_digits"]) for sample in samples])
    within = np.array(
        [
            not sample["other_contact"]
            and sample["palm_distance_m"] <= settings["retention_radius_m"]
            for sample in samples
        ]
    ) & (np.linalg.norm(angles, axis=1) >= settings["minimum_plane_projection"])
    delta = np.diff(phase, prepend=phase[0])
    delta = np.arctan2(np.sin(delta), np.cos(delta))
    best = (0.0, 0, 0)
    signed_phase = 0.0
    low = high = (0.0, 0)
    last_contact = -max_gap - 1
    tracking = False
    for index, admissible in enumerate(within):
        if has_contact[index]:
            last_contact = index
        if (
            not admissible
            or index - last_contact > max_gap
            or abs(delta[index]) > np.pi / 2
        ):
            tracking = False
            continue
        if not tracking:
            if not has_contact[index]:
                continue
            low = high = (0.0, index)
            signed_phase = 0.0
            tracking = True
            continue
        signed_phase += delta[index]
        for extreme, start in (low, high):
            excursion = signed_phase - extreme
            if abs(excursion) > abs(best[0]):
                best = (excursion, start, index)
        low = min(low, (signed_phase, index))
        high = max(high, (signed_phase, index))
    excursion, start, end = best
    turns = excursion / (2 * np.pi)
    segment = samples[start : end + 1]
    contacts = sorted(
        {digit for sample in segment for digit in sample["hand_contact_digits"]}
    )
    return {
        "signed_turns": float(turns),
        "sustained": bool(abs(turns) >= settings["sustained_turns"]),
        "interval_samples": [start, end],
        "interval_s": [samples[start]["time_s"], samples[end]["time_s"]],
        "hand_contact_fraction": float(np.mean(has_contact[start : end + 1])),
        "contact_digits": contacts,
        "physics_steps": len(samples),
    }


def replay_actions(env, actions, after_step=None):
    task = env.unwrapped
    model, data = task.model, task.data
    tracker = SpinTrace(task)
    for action in actions:
        data.ctrl[:] = task.act_mean + np.clip(action, -1, 1) * task.act_rng
        for _ in range(task.frame_skip):
            mujoco.mj_step(model, data)
            tracker.observe()
            if after_step is not None:
                after_step(data)
    result = rotations(tracker.samples, model.opt.timestep)
    result["numerical_warnings"] = int(data.warning.number.sum())
    return result, tracker.samples


def held_at_end(samples, dt):
    length = round(0.5 / dt)
    tail = samples[-length:]
    centers = np.asarray([sample["pen_center_m"] for sample in tail])
    axes = np.asarray([sample["pen_axis_in_palm"] for sample in tail])
    displacement = np.linalg.norm(centers - centers[-1], axis=1).max()
    angle = np.rad2deg(np.arccos(np.clip(axes @ axes[-1], -1, 1))).max()
    held = (
        len(tail) == length
        and all(row["hand_contact_digits"] and not row["other_contact"] for row in tail)
        and displacement <= 0.002
        and angle <= 5
    )
    return {
        "held": bool(held),
        "window_s": len(tail) * dt,
        "maximum_center_movement_mm": float(displacement * 1000),
        "maximum_axis_change_deg": float(angle),
    }


def pen_reset_cases(count):
    random = np.random.default_rng(90031)
    shifts = random.uniform(
        [-0.001, -0.001, -np.deg2rad(1)], [0.001, 0.001, np.deg2rad(1)], (count, 3)
    )
    return [
        (8921, np.zeros(3)),
        *[(9201 + index, row) for index, row in enumerate(shifts)],
    ]


def reset_pen(env, seed, shift):
    """Apply the declared reset perturbation in native position coordinates."""
    env.reset(seed=seed)
    if not np.any(shift):
        return
    task = env.unwrapped
    model, data = task.model, task.data
    slides = [model.joint(f"OBJT{axis}").id for axis in "xyz"]
    position = data.qpos.copy()
    position[model.jnt_qposadr[slides]] += data.xaxis[slides] @ np.r_[shift[:2], 0.0]
    position[model.joint("OBJRx").qposadr[0]] += shift[2]
    task.set_state(position, data.qvel.copy())


def test_plan(actions_path: Path, commissioning: Path, output: Path, count: int):
    require_commissioning(commissioning)
    from .demos import file_sha256

    actions = np.load(actions_path, allow_pickle=False)
    if (
        actions.ndim != 2
        or actions.shape[1] != 24
        or len(actions) == 0
        or not np.isfinite(actions).all()
        or np.max(np.abs(actions)) > 1
    ):
        raise ValueError("Expected a nonempty array of bounded native Pen actions")
    results = []
    with make("pen") as env:
        for seed, perturb in pen_reset_cases(count):
            reset_pen(env, seed, perturb)
            spin, trace = replay_actions(env, actions)
            results.append(
                {
                    "seed": seed,
                    "initial_shift_xy_mm": (1000 * perturb[:2]).tolist(),
                    "initial_objrx_deg": float(np.rad2deg(perturb[2])),
                    "spin": spin,
                    "hold": held_at_end(trace, env.unwrapped.model.opt.timestep),
                }
            )
    summary = {
        "motion_sha256": file_sha256(actions_path),
        "protocol": SPIN_PROTOCOL,
        "cohort": "Fixed action replay on untouched nominal and independent reset-time pen perturbations",
        "nominal": results[0],
        "perturbed_trials": count,
        "perturbed_full_spin": sum(row["spin"]["sustained"] for row in results[1:]),
        "perturbed_spin_and_hold": sum(
            row["spin"]["sustained"] and row["hold"]["held"] for row in results[1:]
        ),
        "results": results[1:],
    }
    write_report(output, summary)
    return summary


def audit_demonstrations(data: Path, commissioning: Path, output: Path):
    require_commissioning(commissioning)
    metadata, episodes = load("pen", data)
    results = []
    largest_samples = []
    with make("pen") as env:
        for episode in episodes:
            env.reset(
                seed=episode.seed, options={"initial_state_dict": episode.initial}
            )
            result, samples = replay_actions(env, episode.actions)
            if not results or abs(result["signed_turns"]) > max(
                abs(row["signed_turns"]) for row in results
            ):
                largest_samples = samples
            results.append({"episode": episode.episode, "seed": episode.seed, **result})
    strongest = max(results, key=lambda row: abs(row["signed_turns"]))
    report = {
        "scope": "Pinned D4RL Human Pen action replay on the unmodified ADROIT v2 plant",
        "protocol": SPIN_PROTOCOL,
        "dataset_sha256": metadata["sha256"],
        "episodes": len(results),
        "at_least_one_turn": sum(abs(row["signed_turns"]) >= 1 for row in results),
        "sustained": sum(row["sustained"] for row in results),
        "strongest": strongest,
        "results": results,
    }
    write_report(output, report)
    write_report(
        output.with_suffix(".trace.json"),
        {"episode": strongest["episode"], "samples": largest_samples},
    )
    return report
