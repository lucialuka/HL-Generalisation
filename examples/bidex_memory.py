"""Execute a pose-and-memory diagnostic in BiDex-100's native Memory task."""

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

TASK = "uncover_red_cube"
MODES = ("middle-slot", "remembered")
GRIP = np.array(
    [
        0.567293,
        0.241138,
        0.581477,
        0.008147,
        0.176465,
        0.97,
        0.0,
        1.58,
        0.88,
        0.203847,
        -0.180122,
        0.275221,
        0.307451,
        0.97,
        0.0,
        1.58,
        0.88,
        0.0,
        0.97,
        0.0,
        1.58,
        0.88,
    ]
)


@dataclass(frozen=True)
class Grasp:
    side: int
    open_position: np.ndarray
    closed_position: np.ndarray
    orientation: Rotation
    opened: np.ndarray
    closed: np.ndarray


class Trial:
    def __init__(self, env, seed: int, observer=None):
        self.env = env
        self.model, self.data = env.model, env.data
        self.observer = observer
        observation = env.reset(seed=seed)
        self.poses = observation["abs_end_effector"].copy()
        self.fingers = observation["dex_joint_position"].copy()
        self.wrists = (env.right_eef_body_id, env.left_eef_body_id)
        self.actuators = (env.right_sharpa_act_ids, env.left_sharpa_act_ids)
        self.joints = (env.right_franka_jnt_ids, env.left_franka_jnt_ids)
        self.button = env.task.find_object("dexjoco_button_yellow")
        prefix = f"obj{self.button.instance_id}"
        self.button_cap = self.model.geom(f"{prefix}_cap_collision").id
        self.slider = int(self.model.joint(f"{prefix}_cap_slide").qposadr[0])
        self.press_trace = []
        self.cubes = [
            self.object_id(name) for name in ("cube_a", "cube_grn_a", "cube_blu_a")
        ]
        self.covers = [self.object_id(name) for name in ("cap_a", "cap_b", "cap_c")]
        self.target = None
        self.start_height = None
        self.peak_height = 0.0
        self.peak_held_height = 0.0
        self.grip_bodies = set()
        self.step_us = []
        self.success = False
        self.timed_out = False
        if observer is not None:
            observer(self.model, self.data)

    def object_id(self, name: str) -> int:
        item = self.env.task.find_object(name)
        return self.model.body(f"obj{item.instance_id}_object").id

    def move(
        self,
        side: int,
        position,
        orientation: Rotation,
        count: int,
        fingers=None,
        *,
        until=None,
    ) -> None:
        wrist = self.wrists[side]
        pose = self.poses[7 * side : 7 * (side + 1)]
        hand = self.fingers[22 * side : 22 * (side + 1)]
        start = self.data.xpos[wrist].copy()
        initial = Rotation.from_quat(self.data.xquat[wrist], scalar_first=True)
        turn = (orientation * initial.inv()).as_rotvec()
        initial_hand = hand.copy()
        for fraction in np.r_[np.linspace(0, 1, count), np.ones(8)]:
            if self.success or self.timed_out:
                break
            started = perf_counter_ns()
            blend = fraction**2 * (3.0 - 2.0 * fraction)
            pose[:3] = start + blend * (position - start)
            pose[3:] = (Rotation.from_rotvec(blend * turn) * initial).as_quat(
                scalar_first=True
            )
            if fingers is not None:
                hand[:] = initial_hand + blend * (fingers - initial_hand)
            _, self.success, info = self.env.step_physics_only(
                {"abs_end_effector": self.poses, "dex_joint_position": self.fingers}
            )
            self.timed_out = info["timed_out"]
            if self.target is not None:
                self.observe_grasp()
            self.step_us.append((perf_counter_ns() - started) / 1000)
            if self.observer is not None:
                self.observer(self.model, self.data)
            if until is not None and until():
                break

    def click(self) -> None:
        """Put the index fingertip above the slide and command three press-release cycles."""
        placement = self.data.geom_xpos[self.button_cap] + [
            0,
            0,
            self.model.geom_size[self.button_cap, 1],
        ]
        wrist = self.wrists[0]
        distal = self.data.xpos[self.model.body("right_index_DP").id]
        middle = self.data.xpos[self.model.body("right_index_MP").id]
        home = Rotation.from_quat(self.data.xquat[wrist], scalar_first=True)
        tip = home.inv().apply(
            distal + 0.70 * (distal - middle) - self.data.xpos[wrist]
        )
        aimed = Rotation.from_euler("y", -65, degrees=True) * home
        contact_position = placement - aimed.apply(tip)
        fist = self.fingers[:22].copy()
        fist[[9, 13, 18]] = 1.10
        fist[[11, 15, 20]] = 1.45
        fist[[12, 16, 21]] = 0.80
        fist[:5] = [0.8, 0.1, 0.35, 0, 0.7]
        clearance = contact_position + [0, 0, 0.068]
        self.move(0, clearance, aimed, 50, fist)
        for expected in range(1, 4):
            for depth in (0.013, 0.024):
                self.move(
                    0,
                    contact_position - [0, 0, depth],
                    aimed,
                    30,
                    until=lambda count=expected: self.button.press_count >= count,
                )
                if self.button.press_count >= expected:
                    break
            pressed = float(self.data.qpos[self.slider])
            self.move(0, clearance, aimed, 33)
            self.press_trace.append(
                [pressed, float(self.data.qpos[self.slider]), self.button.press_count]
            )
            if self.button.press_count != expected:
                break
        self.move(0, self.poses[:3] + [0, 0.10, 0.14], aimed, 30)

    def fit_grasp(self, position: np.ndarray, side: int) -> Grasp | None:
        """Place the thumb-middle pinch on opposite cover walls using the native kinematics."""
        model, data, wrist = self.model, self.data, self.wrists[side]
        side_name = ("right", "left")[side]
        pads = [
            model.geom(f"{side_name}_{digit}_elastomer").id
            for digit in ("thumb", "middle")
        ]
        sample = mujoco.MjData(model)
        mujoco.mj_copyData(sample, model, data)
        actuators = self.actuators[side]
        qpos = model.jnt_qposadr[model.actuator_trnid[actuators, 0]]
        low, high = model.actuator_ctrlrange[actuators].T
        wrist_rotation = Rotation.from_quat(data.xquat[wrist], scalar_first=True)

        def pad_positions(pose: np.ndarray) -> np.ndarray:
            sample.qpos[qpos] = pose
            mujoco.mj_kinematics(model, sample)
            return wrist_rotation.inv().apply(
                sample.geom_xpos[pads] - sample.xpos[wrist]
            )

        closed = np.clip(GRIP, low, high)
        opened = closed.copy()
        opened[:5] -= [0.23, 0.04, 0.28, 0.0, 0.28]
        opened[9:13] -= [0.12, 0.0, 0.28, 0.12]
        opened = np.clip(opened, low, high)
        tips = pad_positions(closed)
        center = tips.mean(axis=0)
        axis = tips[1] - tips[0]
        axis /= np.linalg.norm(axis)
        forward = center - (axis @ center) * axis
        forward /= np.linalg.norm(forward)
        local = np.stack([axis, forward, np.cross(axis, forward)])
        pregrasp = pad_positions(opened).mean(axis=0)
        candidates = []
        for yaw in np.arange(4) * np.pi / 2:
            horizontal = np.array([np.cos(yaw), np.sin(yaw), 0.0])
            down = np.array([0.0, 0.0, -1.0])
            world = np.stack([horizontal, down, np.cross(horizontal, down)], axis=1)
            rotation = Rotation.from_matrix(world @ local)
            wrist_open = position - rotation.apply(pregrasp)
            wrist_closed = position - rotation.apply(center)
            score = np.linalg.norm(wrist_closed - self.data.xpos[wrist])
            candidates.append(
                (score, Grasp(side, wrist_open, wrist_closed, rotation, opened, closed))
            )
        joints = self.joints[side]
        for _, candidate in sorted(candidates, key=lambda item: item[0]):
            quat = candidate.orientation.as_quat(scalar_first=True)
            hover = candidate.open_position + [0, 0, 0.106]
            if all(
                self.reachable(sample, wrist, joints, waypoint, quat)
                for waypoint in (
                    hover,
                    candidate.open_position,
                    candidate.closed_position,
                )
            ):
                return candidate
        return None

    def reachable(self, sample, wrist: int, joints, position, quat) -> bool:
        solution = self.env._solve_eef_ik(position, quat, joints, wrist)
        sample.qpos[self.model.jnt_qposadr[joints]] = solution
        mujoco.mj_kinematics(self.model, sample)
        actual = Rotation.from_quat(sample.xquat[wrist], scalar_first=True)
        target = Rotation.from_quat(quat, scalar_first=True)
        return bool(
            np.linalg.norm(sample.xpos[wrist] - position) <= 0.013
            and (target * actual.inv()).magnitude() <= 0.16
        )

    def observe_grasp(self) -> None:
        lift = self.data.xpos[self.target, 2] - self.start_height
        self.peak_height = max(self.peak_height, float(lift))
        geom_bodies = self.model.geom_bodyid
        for contact in self.data.contact:
            if contact.efc_address < 0:
                continue
            first, second = (int(geom_bodies[index]) for index in contact.geom)
            if (first == self.target and second in self.grip_bodies) or (
                second == self.target and first in self.grip_bodies
            ):
                self.peak_held_height = max(self.peak_held_height, float(lift))
                return

    def run(self, mode: str) -> dict:
        from bidex.eval.scoring import episode_score, subtask_weights_from_task

        start = self.data.xpos[self.cubes].copy()
        start_button = self.data.geom_xpos[self.button_cap].copy()
        middle = int(np.argsort(start[:, 1])[1])
        stored = start[0 if mode == "remembered" else middle]
        self.click()
        grasp = None
        prepare_ms = None
        if self.button.press_count == 3:
            self.target = min(
                self.covers,
                key=lambda body: np.linalg.norm(self.data.xpos[body, :2] - stored[:2]),
            )
            position = self.data.xpos[self.target].copy()
            self.start_height = position[2]
            started = perf_counter_ns()
            preferred = int(position[1] < 0)
            for side in (preferred, 1 - preferred):
                grasp = self.fit_grasp(position + [0, 0, 0.048], side)
                if grasp is not None:
                    break
            prepare_ms = (perf_counter_ns() - started) / 1e6

        if grasp is not None:
            side, rotation = grasp.side, grasp.orientation
            self.grip_bodies.add(self.wrists[side])
            for body, parent in enumerate(self.model.body_parentid):
                if parent in self.grip_bodies:
                    self.grip_bodies.add(body)
            self.move(
                side, grasp.open_position + [0, 0, 0.106], rotation, 50, grasp.opened
            )
            self.move(side, grasp.open_position, rotation, 32)
            self.move(side, grasp.closed_position, rotation, 17, grasp.closed)
            self.move(side, grasp.closed_position + [0, 0, 0.13], rotation, 34)
            self.move(side, grasp.closed_position + [0.20, 0, 0.13], rotation, 40)

        status = self.env._subtask_tracker.status()
        score = episode_score(
            status["subtasks"], subtask_weights_from_task(self.env.task)
        )
        warnings = int(self.data.warning.number.sum())
        finite = bool(np.isfinite(self.data.qpos).all())
        lifted = self.peak_held_height >= 0.05
        return {
            "native": score,
            "contact_verified_success": bool(
                score["success"]
                and self.success
                and lifted
                and finite
                and warnings == 0
            ),
            "presses": self.button.press_count,
            "press_trace": self.press_trace,
            "reset_cube_centers_m": start.tolist(),
            "reset_button_center_m": start_button.tolist(),
            "middle_was_red": middle == 0,
            "grip_arm": None if grasp is None else ("right", "left")[grasp.side],
            "cover_lift_m": self.peak_height,
            "contact_supported_lift_m": self.peak_held_height,
            "phase_preparation_ms": prepare_ms,
            "step_p99_us": float(np.percentile(self.step_us, 99)),
            "elapsed_simulation_s": self.data.time,
            "warnings": warnings,
            "finite": finite,
        }


def evaluate(root: Path, output: Path, domain: str, seeds: list[int]) -> None:
    sys.path.insert(0, str(root))
    from bidex import BiDexEnv, load_task

    variant = TASK if domain == "base" else f"{TASK}__ood"
    revision = root.parent / "revision.json"
    runs = []
    for seed in seeds:
        modes = MODES if seed % 2 == 0 else MODES[::-1]
        for mode in modes:
            env = BiDexEnv(
                load_task("Memory", variant), control_mode="ee", cameras=[], seed=seed
            )
            try:
                row = Trial(env, seed).run(mode)
            finally:
                env.close()
            runs.append({"seed": seed, "mode": mode, **row})
            print(
                f"{domain} {seed} {mode}: {row['native']['score']}/100, held lift {row['contact_supported_lift_m']:.3f} m",
                flush=True,
            )
        for field in ("reset_cube_centers_m", "reset_button_center_m", "press_trace"):
            if not np.array_equal(runs[-2][field], runs[-1][field]):
                raise RuntimeError(
                    f"The two policies diverged before cap selection on seed {seed}: {field}"
                )
    groups = {}
    for mode in MODES:
        rows = [row for row in runs if row["mode"] == mode]
        prep = [
            row["phase_preparation_ms"]
            for row in rows
            if row["phase_preparation_ms"] is not None
        ]
        groups[mode] = {
            "episodes": len(rows),
            "native_successes": sum(row["native"]["success"] for row in rows),
            "verified_successes": sum(row["contact_verified_success"] for row in rows),
            "exact_button_presses": sum(row["presses"] == 3 for row in rows),
            "contact_supported_lifts": sum(
                row["contact_supported_lift_m"] >= 0.05 for row in rows
            ),
            "median_phase_prep_ms": median(prep) if prep else None,
            "median_step_p99_us": median(row["step_p99_us"] for row in rows),
        }
    report = {
        "scope": "camera-free BiDex-100 native Memory task with privileged geometry and custom held-out seeds",
        "variant": variant,
        "upstream_revision": json.loads(revision.read_text())
        if revision.is_file()
        else None,
        "mujoco": mujoco.__version__,
        "groups": groups,
        "trials": runs,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temporary.replace(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--domain", choices=("base", "baked-shift"), default="base")
    parser.add_argument("--seeds", type=int, nargs="+")
    args = parser.parse_args()
    default = 8201 if args.domain == "base" else 8301
    seeds = args.seeds or list(range(default, default + 20))
    if len(set(seeds)) != len(seeds) or min(seeds) < 0:
        parser.error("Select unique nonnegative seed values")
    evaluate(args.root.resolve(), args.output, args.domain, seeds)
