"""Render scored dexterity trials using their native simulators."""

import argparse
import json
import shutil
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

WIDTH, HEIGHT, FPS = 960, 540, 25


@contextmanager
def recording(
    model, directory, camera, options, *, fps=FPS, scene_edit=None, image_edit=None
):
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise ValueError("FFmpeg is needed to encode the native replay")
    directory.mkdir(parents=True, exist_ok=True)
    model.vis.global_.offwidth = max(model.vis.global_.offwidth, WIDTH)
    model.vis.global_.offheight = max(model.vis.global_.offheight, HEIGHT)
    args = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-nostdin",
        "-y",
        "-f",
        "rawvideo",
        "-pixel_format",
        "rgb24",
        "-video_size",
        f"{WIDTH}x{HEIGHT}",
        "-framerate",
        str(fps),
        "-i",
        "pipe:0",
        "-an",
        "-vcodec",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(directory / "replay.mp4"),
    ]
    with (
        mujoco.Renderer(model, width=WIDTH, height=HEIGHT) as renderer,
        subprocess.Popen(args, stdin=subprocess.PIPE) as process,
    ):
        copied = mujoco.MjData(model)
        next_frame = None

        def frame(data, still=None):
            nonlocal next_frame
            if next_frame is None:
                next_frame = data.time
            if still is None and data.time < next_frame - 1e-8:
                return
            mujoco.mj_copyState(
                model, data, copied, mujoco.mjtState.mjSTATE_INTEGRATION
            )
            mujoco.mj_forward(model, copied)
            renderer.update_scene(copied, camera=camera, scene_option=options)
            if scene_edit is not None:
                scene_edit(renderer.scene, copied)
            pixels = renderer.render()
            if image_edit is not None:
                pixels = image_edit(pixels, copied.time)
            if still is not None:
                Image.fromarray(pixels).save(directory / still)
            if data.time >= next_frame - 1e-8:
                process.stdin.write(pixels.tobytes())
                next_frame += 1.0 / fps

        try:
            yield frame
        finally:
            process.stdin.close()
            if process.wait():
                raise RuntimeError("FFmpeg did not encode the replay")


def view(lookat, distance, azimuth, elevation):
    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(camera)
    camera.lookat[:] = lookat
    camera.distance, camera.azimuth, camera.elevation = distance, azimuth, elevation
    return camera


def hammer(args):
    from hl_lab.adroit.demos import load
    from hl_lab.adroit.hammer import Timing, command, source_motions
    from hl_lab.adroit.model import make
    from hl_lab.adroit.visual import hammer_camera, options_for

    report = json.loads(args.report.read_text())
    row = next(
        item
        for item in report["trials"]
        if item["seed"] == args.seed and item["mode"] == args.mode
    )
    parameter = row["template"]
    recipe = Timing(
        parameter["episode"], tuple(parameter["lengths"]), parameter["alignment"]
    )
    _, episodes = load("hammer", args.data)
    with make("hammer") as env:
        base = env.unwrapped
        sources = source_motions(base, episodes)
        env.reset(seed=args.seed)
        motion = command(
            recipe,
            sources[recipe.episode],
            row["board_height_m"],
            env.spec.max_episode_steps,
            uniform=args.mode == "uniform-nearest",
        )
        camera = hammer_camera()
        options = options_for(False)
        options.sitegroup[0] = 1
        last_success = False
        ticks = 0
        with recording(base.model, args.output, camera, options) as sample:
            sample(base.data, "start.png")
            for action in motion.actions:
                _, _, _, _, info = env.step(action)
                success = bool(info["success"])
                sample(
                    base.data,
                    "first-goal.png" if success and not last_success else None,
                )
                last_success = success
                ticks += success
            sample(base.data, "finish.png")
        if ticks != row["successful_ticks"]:
            raise RuntimeError(
                "Rendered Hammer replay did not reproduce the scored goal ticks"
            )
    return row


def pomdar(args):
    from hl_lab.adroit.pomdar import compile_scene, scene_template
    from hl_lab.adroit.pomdar_grasp import Fixture, Grasp

    report = json.loads(args.report.read_text())
    archive = json.loads(args.release.read_text())
    item = archive["fixtures"][args.fixture]
    row = next(
        trial
        for trial in report["fixtures"][args.fixture]["trials"]
        if trial["seed"] == args.seed and trial["mode"] == args.mode
    )
    sim = args.root / "sim"
    model = compile_scene(
        sim,
        scene_template(sim / "launch_mujoco_orca.py"),
        sim / "tasks" / f"{args.fixture}.xml",
    )
    fixture = Fixture(model)
    center = fixture.reset(np.asarray(row["reset_offset_m"]))
    target = (
        center if args.mode == "aligned" else np.asarray(item["nominal_object_center"])
    )
    trajectory = fixture.trajectory(Grasp(**item["recipe"]), target)
    camera = view((0.19, 0.055, 0.17), 0.8, 136, -37)
    options = mujoco.MjvOption()
    options.geomgroup[3] = 0
    with recording(model, args.output, camera, options) as sample:
        sample(fixture.data, "start.png")
        result = fixture.execute(trajectory, center, lambda _model, data: sample(data))
        sample(fixture.data, "finish.png")
    if result["correctness"] != row["correctness"]:
        raise RuntimeError(
            "Rendered PoMDAR replay did not reproduce the scored outcome"
        )
    return row


def bidex(args):
    from bidex_memory import Trial

    sys.path.insert(0, str(args.root.resolve()))
    from bidex import BiDexEnv, load_task

    report = json.loads(args.report.read_text())
    row = next(
        item
        for item in report["trials"]
        if item["seed"] == args.seed and item["mode"] == args.mode
    )
    env = BiDexEnv(
        load_task("Memory", report["variant"]),
        control_mode="ee",
        cameras=[],
        seed=args.seed,
    )
    camera = view((0.10, 0.0, 1.02), 1.43, 8, -46)
    options = mujoco.MjvOption()
    options.geomgroup[3] = 0
    try:
        with recording(env.model, args.output, camera, options) as sample:
            trial = Trial(
                env,
                args.seed,
                lambda _model, data: sample(
                    data, "start.png" if data.time == 0 else None
                ),
            )
            result = trial.run(args.mode)
            sample(env.data, "finish.png")
    finally:
        env.close()
    for metric in (
        "native",
        "press_trace",
        "contact_supported_lift_m",
        "contact_verified_success",
    ):
        if row[metric] != result[metric]:
            raise RuntimeError(f"Rendered BiDex-100 replay did not reproduce {metric}")
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="suite", required=True)
    adroit = commands.add_parser("hammer")
    adroit.add_argument("--data", type=Path, default=Path("runs/adroit/data"))
    orca = commands.add_parser("pomdar")
    orca.add_argument(
        "--root", type=Path, default=Path("runs/adroit/benchmarks/pomdar/upstream")
    )
    orca.add_argument("--release", type=Path, required=True)
    orca.add_argument("--fixture", required=True)
    memory = commands.add_parser("bidex")
    memory.add_argument(
        "--root", type=Path, default=Path("runs/adroit/benchmarks/bidex/upstream")
    )
    for suite in (adroit, orca, memory):
        suite.add_argument("--report", required=True, type=Path)
        suite.add_argument("--output", required=True, type=Path)
        suite.add_argument("--seed", required=True, type=int)
        suite.add_argument("--mode", required=True)
    args = parser.parse_args()
    row = {"hammer": hammer, "pomdar": pomdar, "bidex": bidex}[args.suite](args)
    (args.output / "trial.json").write_text(
        json.dumps(row, indent=2, allow_nan=False) + "\n"
    )
    print(args.output / "replay.mp4")
