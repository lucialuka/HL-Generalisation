"""Calibrate and score grasping on the published PoMDAR ORCA fixtures."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import mujoco
import numpy as np
from mujoco.rollout import Rollout

from .pomdar import compile_scene, fixture_actuation, hand_bodies, scene_template
from .validate import write_report

GRASP_SEEDS = tuple(range(7401, 7421))
ROBUST_OFFSETS = (
    (0.0, 0.0, 0.0),
    (-0.029, -0.029, 0.0),
    (-0.029, 0.029, 0.0),
    (0.029, -0.029, 0.0),
    (0.029, 0.029, 0.0),
)
TIMES = np.array([0.0, 0.65, 1.10, 1.52, 1.94, 2.40, 2.65])
TRANSPORT = np.array([0.21, 0.0, 0.13])
ROTATION_RAD = 0.65
CONTROL = (
    mujoco.mjtState.mjSTATE_CTRL | mujoco.mjtState.mjSTATE_MOCAP_POS | mujoco.mjtState.mjSTATE_MOCAP_QUAT
)


@dataclass(frozen=True)
class Grasp:
    yaw: float
    pitch: float
    offset: tuple[float, float, float]
    flexion: float
    thumb: float


def _axis_quat(angle: float, axis: int) -> np.ndarray:
    quat = np.zeros(4)
    quat[0] = np.cos(angle / 2)
    quat[axis + 1] = np.sin(angle / 2)
    return quat


def _mul(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    result = np.empty(4)
    mujoco.mju_mulQuat(result, left, right)
    return result


def rotate(quats: np.ndarray, vector: np.ndarray) -> np.ndarray:
    imag = quats[..., 1:]
    cross = 2 * np.cross(imag, vector)
    return vector + quats[..., :1] * cross + np.cross(imag, cross)


class Fixture:
    def __init__(self, model: mujoco.MjModel):
        self.model = model
        self.data = mujoco.MjData(model)
        hand = hand_bodies(model)
        self.drives, _ = fixture_actuation(model, hand)
        self.hand = set(hand.tolist())
        joint = next(
            index
            for index in range(model.njnt)
            if model.jnt_type[index] == mujoco.mjtJoint.mjJNT_FREE
            and model.jnt_bodyid[index] not in self.hand
        )
        self.object = int(model.jnt_bodyid[joint])
        self.object_address = int(model.jnt_qposadr[joint])
        self.object_dof = int(model.jnt_dofadr[joint])
        self.hand_address = int(model.joint("hand_root").qposadr[0])
        self.base = model.body("base_plate").id
        self.base_position = model.body_pos[self.base].copy()
        self.table = model.geom("table_top").id
        mocap = model.body("hand_mocap").id
        weld = next(
            index
            for index in range(model.neq)
            if model.eq_obj1id[index] == mocap and model.eq_obj2id[index] == model.body("root").id
        )
        self.weld_position = model.eq_data[weld, 3:6].copy()
        self.weld_inverse = model.eq_data[weld, 6:10] * np.array([1.0, -1.0, -1.0, -1.0])
        self.dt = model.opt.timestep
        self.open = np.clip(
            [-0.15, 0.2, -0.15, -0.15] + [0.0, -0.08, -0.10] * 4,
            *model.actuator_ctrlrange[self.drives].T,
        )

    def reset(self, translation: np.ndarray) -> np.ndarray:
        mujoco.mj_resetData(self.model, self.data)
        self.model.body_pos[self.base] = self.base_position + translation
        self.data.qpos[self.object_address : self.object_address + 3] += translation
        mujoco.mj_step(self.model, self.data, nstep=round(0.2 / self.dt))
        mujoco.mj_forward(self.model, self.data)
        return self.data.xipos[self.object].copy()

    def trajectory(self, grasp: Grasp, origin: np.ndarray) -> np.ndarray:
        model, data = self.model, self.data
        offset = np.asarray(grasp.offset)
        pregrasp = _mul(_axis_quat(grasp.yaw, 2), _axis_quat(-np.pi / 2 + grasp.pitch, 0))
        carry = _mul(_axis_quat(ROTATION_RAD, 2), pregrasp)
        closed = np.clip(
            [grasp.thumb, 0.16, 0.95, 0.78] + [0.0, grasp.flexion, 1.05 * grasp.flexion] * 4,
            *model.actuator_ctrlrange[self.drives].T,
        )
        approach = origin - rotate(pregrasp, offset)
        hover = approach + [0.0, 0.0, TRANSPORT[2]]
        destination = origin + TRANSPORT - rotate(carry, offset)
        home = data.qpos[self.hand_address : self.hand_address + 7]
        positions = np.array([home[:3], hover, approach, approach, hover, destination, destination])
        quats = np.array([home[3:], pregrasp, pregrasp, pregrasp, pregrasp, carry, carry])
        closures = np.array([self.open, self.open, self.open, closed, closed, closed, closed])
        time = self.dt * np.arange(round(TIMES[-1] / self.dt))
        phase = np.searchsorted(TIMES, time, side="right") - 1
        f = ((time - TIMES[phase]) / (TIMES[phase + 1] - TIMES[phase]))[:, None]
        f = f * f * (3.0 - 2.0 * f)
        target = positions[phase] * (1.0 - f) + positions[phase + 1] * f
        left, right = quats[phase], quats[phase + 1]
        right = right * np.where(np.sum(left * right, axis=1, keepdims=True) < 0, -1.0, 1.0)
        orientation = left * (1.0 - f) + right * f
        orientation /= np.linalg.norm(orientation, axis=1, keepdims=True)
        mocap_quat = np.array([_mul(q, self.weld_inverse) for q in orientation])
        controls = np.zeros((len(time), model.nu + 7))
        controls[:, self.drives] = closures[phase] * (1.0 - f) + closures[phase + 1] * f
        controls[:, model.nu : model.nu + 3] = target - rotate(mocap_quat, self.weld_position)
        controls[:, model.nu + 3 :] = mocap_quat
        return controls

    def _step(self, control: np.ndarray) -> None:
        nu = self.model.nu
        self.data.ctrl[:] = control[:nu]
        self.data.mocap_pos[0] = control[nu : nu + 3]
        self.data.mocap_quat[0] = control[nu + 3 :]
        mujoco.mj_step(self.model, self.data)

    def _contacts(self) -> tuple[bool, bool]:
        support = grasp = False
        for item in self.data.contact:
            a, b = item.geom
            if self.model.geom_bodyid[b] == self.object:
                a, b = b, a
            if self.model.geom_bodyid[a] == self.object and item.efc_address >= 0:
                support |= b == self.table
                grasp |= int(self.model.geom_bodyid[b]) in self.hand
        return bool(support), bool(grasp)

    def execute(self, controls: np.ndarray, start: np.ndarray, observer=None) -> dict:
        """Carry, lower until table contact, and release through position drives."""
        start_quat = self.data.xquat[self.object].copy()
        started = self.data.time
        lift_height = 0.0
        carry_height = np.inf
        grip_ticks = 0
        first_lift = None
        for tick, control in enumerate(controls):
            self._step(control)
            if observer is not None:
                observer(self.model, self.data)
            z = float(self.data.xipos[self.object, 2] - start[2])
            lift_height = max(lift_height, z)
            if first_lift is None and z >= 0.05 and self._contacts()[1]:
                first_lift = self.data.time - started
            if tick * self.dt >= TIMES[4]:
                carry_height = min(carry_height, z)
                grip_ticks += int(self._contacts()[1])
        displacement = self.data.xipos[self.object] - start
        distance = float(np.linalg.norm(displacement[:2]))
        turn = float(2.0 * np.arccos(np.clip(abs(start_quat @ self.data.xquat[self.object]), 0.0, 1.0)))
        placed = False
        release_time = None
        if carry_height >= 0.05 and distance >= 0.15 and grip_ticks * self.dt >= 0.18:
            final = controls[-1].copy()
            nu = self.model.nu
            stable = 0
            for _ in range(round(2.8 / self.dt)):
                final[nu + 2] -= 0.10 * self.dt
                self._step(final)
                if observer is not None:
                    observer(self.model, self.data)
                support, grasp = self._contacts()
                stable = stable + 1 if support and grasp else 0
                if stable >= 5:
                    break
            if stable >= 5:
                closed = final[self.drives].copy()
                for amount in np.linspace(0.0, 1.0, round(0.35 / self.dt)):
                    final[self.drives] = (1.0 - amount) * closed + amount * self.open
                    self._step(final)
                    if observer is not None:
                        observer(self.model, self.data)
                for _ in range(round(0.6 / self.dt)):
                    final[nu + 2] += 0.20 * self.dt
                    self._step(final)
                    if observer is not None:
                        observer(self.model, self.data)
                terminal = self.data.xipos[self.object] - start
                support, grasp = self._contacts()
                speed = np.linalg.norm(self.data.qvel[self.object_dof : self.object_dof + 3])
                placed = bool(
                    support
                    and not grasp
                    and terminal[0] >= 0.15
                    and abs(terminal[1]) <= 0.055
                    and speed < 0.10
                )
                if placed:
                    release_time = self.data.time - started
        warnings = int(self.data.warning.number.sum())
        valid = bool(np.isfinite(self.data.qpos).all() and warnings == 0)
        return {
            "correctness": 1.0 if placed else (0.5 if first_lift is not None else 0.0),
            "placed": placed,
            "first_lift_s": first_lift,
            "completion_s": release_time,
            "peak_lift_m": lift_height,
            "minimum_carry_height_m": float(carry_height),
            "horizontal_carry_m": distance,
            "object_rotation_rad": turn,
            "gripped_during_carry_s": grip_ticks * self.dt,
            "simulated_s": float(self.data.time - started),
            "warnings": warnings,
            "valid": valid,
        }


def _fixtures(root: Path):
    sim = root / "sim"
    template = scene_template(sim / "launch_mujoco_orca.py")
    paths = sorted(sim.glob("tasks/G[1-6]_*.xml"))
    if len(paths) != 6:
        raise ValueError("The PoMDAR release must contain all six published pure grasping scenes")
    for path in paths:
        yield path.stem, Fixture(compile_scene(sim, template, path))


def _recipes(count: int) -> list[Grasp]:
    rng = np.random.default_rng(2027)
    return [
        Grasp(
            (index % 4) * np.pi / 2 + rng.uniform(-0.26, 0.26),
            rng.uniform(-0.55, 0.65),
            (rng.uniform(0.008, 0.084), rng.uniform(0.03, 0.095), rng.uniform(0.163, 0.244)),
            rng.uniform(0.65, 1.72),
            rng.uniform(-0.45, 0.76),
        )
        for index in range(count)
    ]


def _forecast(fixture: Fixture, candidates: list[Grasp], origin: np.ndarray, threads: int) -> np.ndarray:
    model, data = fixture.model, fixture.data
    workers = [mujoco.MjData(model) for _ in range(threads)]
    state_spec = mujoco.mjtState.mjSTATE_FULLPHYSICS
    state = np.empty(mujoco.mj_stateSize(model, state_spec))
    mujoco.mj_getState(model, data, state, state_spec)
    start = int(TIMES[4] / fixture.dt / 10)
    offset = 1 + fixture.object_address
    scores = []
    with Rollout(nthread=threads) as search:
        for i in range(0, len(candidates), 32):
            controls = np.array([fixture.trajectory(recipe, origin) for recipe in candidates[i : i + 32]])
            states, _ = search.rollout(
                model, workers, state, controls, control_spec=CONTROL, initial_warmstart=data.qacc_warmstart
            )
            pose = states[:, ::10, offset : offset + 7]
            com = pose[..., :3] + rotate(pose[..., 3:], model.body_ipos[fixture.object]) - origin
            travel = com[:, -1, 0]
            altitude = com[:, start:, 2].min(axis=1)
            peak = com[:, :, 2].max(axis=1)
            side = abs(com[:, -1, 1])
            score = np.clip(altitude, 0.0, 0.15) + np.clip(travel, 0.0, 0.22) + 0.15 * peak - 0.4 * side
            valid = np.isfinite(states).all(axis=(1, 2)) & np.isclose(
                states[:, -1, 0] - state[0], controls.shape[1] * fixture.dt
            )
            covers = (altitude >= 0.05) & (travel >= 0.15) & valid
            scores.extend(np.column_stack((covers, np.where(valid, score, -1.0), valid)))
    return np.asarray(scores)


def fit(root: Path, output: Path, count: int, threads: int, *, robust=False) -> dict:
    recipes = _recipes(count)
    offsets = ROBUST_OFFSETS if robust else ROBUST_OFFSETS[:1]
    revision = root.parent / "revision.json"
    release = {
        "schema": 2,
        "calibration_candidates_per_fixture": count,
        "calibration_offsets_m": offsets,
        "upstream_revision": json.loads(revision.read_text()) if revision.is_file() else None,
        "fixtures": {},
    }
    for name, fixture in _fixtures(root):
        origin = fixture.reset(np.zeros(3))
        forecasts = np.stack(
            [_forecast(fixture, recipes, fixture.reset(np.asarray(shift)), threads) for shift in offsets],
            axis=1,
        )
        some_valid = forecasts[:, :, 2].all(axis=1)
        cover = forecasts[:, :, 0].sum(axis=1)
        quality = forecasts[:, :, 1].sum(axis=1)
        order = np.lexsort((quality, cover, some_valid))[::-1]
        results = []
        for index in order[: min(16, len(order))]:
            if not some_valid[index]:
                continue
            measurements = []
            for shift in offsets:
                center = fixture.reset(np.asarray(shift))
                measurements.append(fixture.execute(fixture.trajectory(recipes[index], center), center))
            if all(item["valid"] for item in measurements):
                results.append((int(index), measurements))
        if not results:
            raise RuntimeError(f"No stable candidate survived PoMDAR calibration on {name}")
        winner, measured = max(
            results,
            key=lambda row: (
                sum(item["placed"] for item in row[1]),
                sum(item["correctness"] for item in row[1]),
                sum(item["minimum_carry_height_m"] for item in row[1]),
            ),
        )
        release["fixtures"][name] = {
            "nominal_object_center": origin.tolist(),
            "recipe": asdict(recipes[winner]),
            "calibration": measured,
            "unstable_candidate_rollouts": int(np.count_nonzero(forecasts[:, :, 2] == 0.0)),
        }
        print(
            f"PoMDAR {name} calibration: {sum(item['placed'] for item in measured)}/{len(offsets)} placements",
            flush=True,
        )
        write_report(output, release)
    return release


def experiment(root: Path, release: Path, output: Path, seeds: tuple[int, ...]) -> dict:
    archive = json.loads(release.read_text())
    revision = root.parent / "revision.json"
    report = {
        "scope": "PoMDAR G1–G6 in their released scenes with a prescribed mocap wrist and native finger drives",
        "rubric": {"no_lift": 0, "lift_without_relocation": 0.5, "placed_after_relocation": 1},
        "minimum_lift_m": 0.05,
        "minimum_horizontal_relocation_m": 0.15,
        "rotation_command_rad": ROTATION_RAD,
        "test_offset_xy_m": [-0.04, 0.04],
        "upstream_revision": json.loads(revision.read_text()) if revision.is_file() else None,
        "release": str(release),
        "test_seeds": seeds,
        "fixtures": {},
    }
    for name, fixture in _fixtures(root):
        item = archive["fixtures"][name]
        recipe = Grasp(**item["recipe"])
        nominal = np.asarray(item["nominal_object_center"])
        runs = []
        for seed in seeds:
            rng = np.random.default_rng(seed)
            displacement = np.r_[rng.uniform(-0.04, 0.04, 2), 0.0]
            for mode in ("fixed", "aligned") if seed % 2 else ("aligned", "fixed"):
                center = fixture.reset(displacement)
                before = perf_counter_ns()
                controls = fixture.trajectory(recipe, center if mode == "aligned" else nominal)
                prepare_ms = (perf_counter_ns() - before) / 1e6
                runs.append(
                    {
                        "seed": seed,
                        "mode": mode,
                        "reset_offset_m": displacement.tolist(),
                        "prepare_ms": prepare_ms,
                        **fixture.execute(controls, center),
                    }
                )
        groups = {}
        for mode in ("fixed", "aligned"):
            rows = [row for row in runs if row["mode"] == mode]
            groups[mode] = {
                "n": len(rows),
                "placed": sum(row["placed"] and row["valid"] for row in rows),
                "lifted": sum(row["correctness"] > 0.0 and row["valid"] for row in rows),
                "mean_correctness": sum(row["correctness"] for row in rows if row["valid"]) / len(rows),
                "median_prepare_ms": median(row["prepare_ms"] for row in rows),
                "warnings": sum(row["warnings"] for row in rows),
            }
        report["fixtures"][name] = {"groups": groups, "trials": runs}
        print(
            f"PoMDAR {name}: placements {groups['fixed']['placed']}/{groups['aligned']['placed']}", flush=True
        )
        write_report(output, report)
    return report
