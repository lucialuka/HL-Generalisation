"""Search for native Pen trajectories, then verify them at the physics step."""

import argparse
import time
from pathlib import Path

import mujoco
import numpy as np
from mujoco.rollout import Rollout

from hl_lab.adroit.demos import load
from hl_lab.adroit.model import make
from hl_lab.adroit.spin import SPIN_PROTOCOL, SpinTrace, replay_actions
from hl_lab.adroit.validate import require_commissioning, write_report


def rotate(vectors, axis, angles):
    sine = np.sin(angles)[..., None]
    cosine = np.cos(angles)[..., None]
    parallel = np.sum(vectors * axis, axis=-1, keepdims=True) * axis
    return vectors * cosine + np.cross(axis, vectors) * sine + parallel * (1 - cosine)


class PenKinematics:
    """Reconstruct the two rigid frames used in the search objective from qpos."""

    def __init__(self, model):
        scratch = mujoco.MjData(model)
        mujoco.mj_forward(model, scratch)
        self.pen_rot = scratch.xmat[model.body("Object").id].reshape(3, 3).copy()
        self.pen_center = scratch.xpos[model.body("Object").id].copy()
        self.sites = [
            model.site(name).id for name in ("S_grasp", "object_top", "object_bottom")
        ]
        palm, _, _ = self.sites
        self.palm_rot = scratch.site_xmat[palm].reshape(3, 3).copy()
        self.palm_center = scratch.site_xpos[palm].copy()
        ids = [
            model.joint(key).id
            for key in ("WRJ1", "WRJ0", "OBJTx", "OBJTy", "OBJTz", "OBJRx", "OBJRy")
        ]
        self.wrist = model.jnt_qposadr[ids[:2]]
        self.position = model.jnt_qposadr[ids[2:5]]
        self.orientation = model.jnt_qposadr[ids[5:]]
        self.wrist_axes = scratch.xaxis[ids[:2]].copy()
        self.wrist_anchors = scratch.xanchor[ids[:2]].copy()
        self.pen_axes = scratch.xaxis[ids[2:5]].copy()
        self.verify(model, scratch)

    def evaluate(self, q):
        shape = q.shape[:-1] + (3,)
        direction = np.broadcast_to([0.0, 0.0, 1.0], shape)
        direction = rotate(direction, [0.0, 1.0, 0.0], q[..., self.orientation[1]])
        direction = (
            rotate(direction, [1.0, 0.0, 0.0], q[..., self.orientation[0]])
            @ self.pen_rot.T
        )
        position = q[..., self.position] @ self.pen_axes + self.pen_center
        palm = np.broadcast_to(self.palm_center, shape)
        for index in (1, 0):
            anchor = self.wrist_anchors[index]
            palm = (
                rotate(palm - anchor, self.wrist_axes[index], q[..., self.wrist[index]])
                + anchor
            )
        for index in (0, 1):
            direction = rotate(
                direction, self.wrist_axes[index], -q[..., self.wrist[index]]
            )
        return direction @ self.palm_rot, position, palm

    def verify(self, model, scratch):
        samples = np.random.default_rng(434).uniform(-0.4, 0.4, (24, model.nq))
        directions, centers, palms = self.evaluate(samples)
        palm, top, bottom = self.sites
        for q, direction, center, grasp in zip(
            samples, directions, centers, palms, strict=True
        ):
            scratch.qpos[:] = q
            mujoco.mj_kinematics(model, scratch)
            pen = scratch.site_xpos[top] - scratch.site_xpos[bottom]
            local = scratch.site_xmat[palm].reshape(3, 3).T @ (
                pen / np.linalg.norm(pen)
            )
            if not (
                np.allclose(direction, local, atol=1e-8)
                and np.allclose(grasp, scratch.site_xpos[palm], atol=1e-8)
                and np.allclose(
                    center,
                    (scratch.site_xpos[top] + scratch.site_xpos[bottom]) / 2,
                    atol=1e-8,
                )
            ):
                raise ValueError(
                    "Pen search geometry does not match native MuJoCo kinematics"
                )


class Planner:
    def __init__(self, task, threads, prediction, population, seed):
        self.task = task
        self.model = task.model
        self.geometry = PenKinematics(self.model)
        self.pool = Rollout(nthread=threads)
        self.workers = [mujoco.MjData(self.model) for _ in range(threads)]
        self.prediction = prediction
        self.population = population
        self.rng = np.random.default_rng(seed)
        grid = np.linspace(0, 1, prediction)
        knots = np.linspace(0, 1, 4)
        self.blend = np.array([np.interp(grid, knots, basis) for basis in np.eye(4)]).T
        self.spec = mujoco.mjtState.mjSTATE_FULLPHYSICS
        self.live_contact = SpinTrace(task)
        self.scratch_contact = SpinTrace(task)
        self.scratch_contact.data = mujoco.MjData(self.model)
        self.gap = 0

    def close(self):
        self.pool.close()

    def score(self, actions, direction, objective):
        data, model = self.task.data, self.model
        repeat = self.task.frame_skip
        commands = np.repeat(
            self.task.act_mean + actions * self.task.act_rng, repeat, axis=1
        )
        initial = np.empty(mujoco.mj_stateSize(model, self.spec))
        mujoco.mj_getState(model, data, initial, self.spec)
        states, _ = self.pool.rollout(
            model,
            self.workers,
            initial,
            commands,
            initial_warmstart=data.qacc_warmstart,
        )
        before = np.broadcast_to(data.qpos, (len(actions), 1, model.nq))
        q = np.concatenate(
            (before, states[:, repeat - 1 :: repeat, 1 : 1 + model.nq]), axis=1
        )
        axis, center, palm = self.geometry.evaluate(q)
        phase = np.unwrap(np.arctan2(axis[..., 0], axis[..., 2]), axis=1)
        radius = np.linalg.norm(center - palm, axis=-1)
        low_plane = np.maximum(0.0, 0.62 - np.linalg.norm(axis[..., [2, 0]], axis=-1))
        outside = np.maximum(0.0, radius - 0.08)
        below = np.maximum(0.0, 0.215 - center[..., 2])
        excursion = direction * (phase[:, -1] - phase[:, 0])
        if objective == "hold":
            velocity = np.linalg.norm(np.diff(center, axis=1), axis=-1) / self.task.dt
            spin_rate = np.abs(np.diff(phase, axis=1)) / self.task.dt
            motion = (
                -2.5 * np.mean(velocity[:, -8:], axis=1)
                - 0.09 * np.mean(spin_rate[:, -8:], axis=1)
                - 0.25 * np.abs(excursion)
            )
        else:
            motion = excursion
        score = (
            motion
            - 12 * radius[:, -1]
            - 65 * outside.max(axis=1)
            - 80 * below.max(axis=1)
            - 7 * low_plane.max(axis=1)
        )
        invalid = (
            ~np.isfinite(score)
            | ~np.isclose(states[:, -1, 0] - initial[0], self.prediction * self.task.dt)
            | (radius.max(axis=1) >= SPIN_PROTOCOL["retention_radius_m"])
        )
        score[invalid] = -1e6
        return score, excursion

    def execute(self, actions):
        task = self.task
        for action in actions:
            task.data.ctrl[:] = task.act_mean + action * task.act_rng
            for _ in range(task.frame_skip):
                mujoco.mj_step(self.model, task.data)
                digits, _, _ = self.live_contact.contact()
                self.gap = 0 if digits else self.gap + 1

    def contact_cost(self, actions):
        tracker = self.scratch_contact
        model, data = self.model, tracker.data
        mujoco.mj_copyData(data, model, self.task.data)
        gap = longest = self.gap
        nonhand = unsupported = 0
        for action in actions:
            data.ctrl[:] = self.task.act_mean + action * self.task.act_rng
            for _ in range(self.task.frame_skip):
                mujoco.mj_step(model, data)
                digits, _, other = tracker.contact()
                gap = 0 if digits else gap + 1
                unsupported += not digits
                nonhand += other
                longest = max(longest, gap)
        dt = model.opt.timestep
        limit = SPIN_PROTOCOL["maximum_no_hand_contact_s"]
        duration = (len(actions) * self.task.frame_skip) * dt
        return (
            70 * max(0, longest * dt - 0.75 * limit)
            + 0.5 * unsupported * dt / duration
            + 25 * nonhand * dt
        )

    def plan(self, direction, reference, previous, contact_shortlist, objective):
        count, width = self.population, self.model.nu
        current = np.clip(
            (self.task.data.ctrl - self.task.act_mean) / self.task.act_rng, -1, 1
        )
        knots = np.repeat(current[None, :], 4, axis=0)
        sigma = np.full_like(knots, 0.6)
        best = (-np.inf, None, 0.0)
        for iteration in range(3):
            samples = np.clip(
                knots + self.rng.normal(size=(count, 4, width)) * sigma, -1, 1
            )
            profiles = self.blend @ samples
            candidates = [profiles, previous[None, ...]]
            if iteration == 0:
                candidates.append(reference)
            actions = np.concatenate(candidates)
            scores, progress = self.score(actions, direction, objective)
            if contact_shortlist:
                shortlist = np.argsort(scores)[-contact_shortlist:]
                actions, scores, progress = (
                    actions[shortlist],
                    scores[shortlist],
                    progress[shortlist],
                )
                scores -= np.array([self.contact_cost(action) for action in actions])
            index = int(np.argmax(scores))
            if scores[index] > best[0]:
                best = (float(scores[index]), actions[index], float(progress[index]))
            elite = actions[np.argsort(scores)[-max(12, count // 12) :]]
            indices = np.round(np.linspace(0, self.prediction - 1, 4)).astype(int)
            knots = elite[:, indices, :].mean(axis=0)
            sigma = np.maximum(0.09, 0.73 * elite[:, indices, :].std(axis=0))
        return best


def search(args):
    require_commissioning(args.audit)
    _, demos = load("pen", args.data)
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / "report.json").exists():
        raise FileExistsError(args.output / "report.json")
    start_time = time.perf_counter()
    with make("pen") as env:
        env.reset(seed=args.seed)
        task = env.unwrapped
        pool = Planner(task, args.threads, args.prediction, args.population, args.seed)
        prediction = args.prediction
        replay = []
        if args.prefix is not None:
            prefix = np.load(args.prefix, allow_pickle=False)[: args.prefix_ticks]
            if (
                prefix.ndim != 2
                or prefix.shape[1] != task.model.nu
                or not len(prefix)
                or not np.isfinite(prefix).all()
                or abs(prefix).max() > 1
            ):
                raise ValueError(
                    "Expected bounded, nonempty native actions in the prefix"
                )
            pool.execute(prefix)
            replay.extend(prefix)
        prelude = len(replay)
        previous = np.tile(
            np.clip((task.data.ctrl - task.act_mean) / task.act_rng, -1, 1),
            (prediction, 1),
        )
        library = [
            episode.actions[offset : offset + prediction]
            for episode in demos
            for offset in range(0, min(151, len(episode.actions) - prediction + 1), 10)
        ]
        try:
            for index in range(args.blocks):
                if index == 0 and not replay:
                    reference = np.stack(
                        [
                            episode.actions[:prediction]
                            for episode in demos
                            if len(episode.actions) >= prediction
                        ]
                    )
                else:
                    selected = pool.rng.choice(
                        len(library), size=min(90, len(library)), replace=False
                    )
                    reference = np.stack([library[i] for i in selected])
                value, plan, progress = pool.plan(
                    args.direction,
                    reference,
                    previous,
                    args.contact_shortlist,
                    args.objective,
                )
                if plan is None or value <= -1e6:
                    break
                executed = plan[: args.advance]
                if args.contact_shortlist:
                    pool.execute(executed)
                else:
                    for action in executed:
                        task.step(action)
                replay.extend(executed)
                previous = np.concatenate(
                    (plan[args.advance :], np.repeat(plan[-1:], args.advance, axis=0))
                )
                print(
                    f"Block {index + 1}/{args.blocks}, objective {value:.3f}, predicted travel {progress:.3f} rad",
                    flush=True,
                )
                np.save(args.output / "actions.npy", replay)
        finally:
            pool.close()
        if not replay:
            raise RuntimeError("No admissible actions found on the native reset")
        env.reset(seed=args.seed)
        result, samples = replay_actions(env, replay)
    report = {
        "settings": SPIN_PROTOCOL,
        "seed": args.seed,
        "direction": args.direction,
        "objective": args.objective,
        "seconds": time.perf_counter() - start_time,
        "blocks": (len(replay) - prelude) // args.advance,
        "prediction_ticks": args.prediction,
        "advance_ticks": args.advance,
        "population": args.population,
        "contact_shortlist": args.contact_shortlist,
        "prefix": str(args.prefix) if args.prefix else None,
        "prefix_ticks": prelude,
        "result": result,
        "samples": samples,
    }
    write_report(args.output / "report.json", report)
    print(
        f"Native replay measured {result['signed_turns']:.3f} signed turns", flush=True
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--data", type=Path, default=Path("runs/adroit/data"))
    parser.add_argument(
        "--audit", type=Path, default=Path("runs/adroit/commissioning/report.json")
    )
    parser.add_argument("--seed", type=int, default=8921)
    parser.add_argument("--direction", type=int, choices=(-1, 1), required=True)
    parser.add_argument("--objective", choices=("spin", "hold"), default="spin")
    parser.add_argument("--blocks", type=int, default=20)
    parser.add_argument("--prediction", type=int, default=30)
    parser.add_argument("--advance", type=int, default=15)
    parser.add_argument("--population", type=int, default=224)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--contact-shortlist", type=int, default=0)
    parser.add_argument("--prefix", type=Path)
    parser.add_argument("--prefix-ticks", type=int)
    args = parser.parse_args()
    if (
        args.blocks < 1
        or args.threads < 1
        or args.population < 24
        or not 1 <= args.advance <= args.prediction <= 100
    ):
        parser.error(
            "Use a bounded prediction and advance, at least 24 samples, and positive block and thread counts"
        )
    if not 0 <= args.contact_shortlist <= args.population or (
        args.prefix_ticks is not None and (args.prefix is None or args.prefix_ticks < 1)
    ):
        parser.error(
            "Use a valid contact shortlist and a positive length for a supplied prefix"
        )
    search(args)


if __name__ == "__main__":
    main()
