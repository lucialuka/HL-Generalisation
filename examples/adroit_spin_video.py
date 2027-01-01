"""Render the stock ADROIT pen-spin proof with trackable, render-only tip colors."""

import argparse
import hashlib
import json
import shutil
import subprocess
from copy import copy
from pathlib import Path

import mujoco
import numpy as np
from dexterity_video import recording, view
from PIL import Image, ImageDraw, ImageFont

from hl_lab.adroit.model import make
from hl_lab.adroit.spin import held_at_end, replay_actions, reset_pen
from hl_lab.adroit.validate import write_report


def video(args):
    report = json.loads(args.report.read_bytes())
    actions = np.load(args.actions, allow_pickle=False)
    rows = report["samples"]
    trial = report.get("trial")
    if trial:
        baseline = {**trial["spin"], "numerical_warnings": trial["warnings"]}
        seed, shift = trial["seed"], np.asarray(trial["shift"])
        switches = trial["switches"]
    else:
        baseline = report["result"]
        seed, shift = report["seed"], np.zeros(3)
        switches = []
    start, finish = baseline["interval_samples"]
    axes = np.array([row["pen_axis_in_palm"] for row in rows])
    timestamps = np.array([row["time_s"] for row in rows])
    phase = np.unwrap(np.arctan2(axes[:, 0], axes[:, 2]))
    progress = np.abs((phase - phase[start]) / (2 * np.pi))
    progress[:start] = 0
    progress[finish:] = abs(baseline["signed_turns"])
    progress = np.maximum.accumulate(progress)
    font = ImageFont.load_default(size=24)
    mode_font = ImageFont.load_default(size=19)
    if not baseline["sustained"]:
        raise ValueError("The supplied trace has fewer than two retained turns")

    def panel(angle, elevation, zoom, name):
        with make("pen") as env:
            reset_pen(env, seed, shift)
            task = env.unwrapped
            model = task.model
            top, bottom = task.obj_t_site_id, task.obj_b_site_id
            ghost = model.body("target").id
            visual = copy(model)
            visual.geom_group[visual.geom_bodyid == ghost] = 5
            options = mujoco.MjvOption()
            options.geomgroup[5] = False
            camera = view([-0.033, -0.238, 0.24], zoom, angle, elevation)

            def edit_scene(scene, data):
                for site, color in (
                    (top, [1.0, 0.31, 0.12, 1.0]),
                    (bottom, [0.08, 0.55, 1.0, 1.0]),
                ):
                    if scene.ngeom >= scene.maxgeom:
                        raise RuntimeError(
                            "No scene slots available for the tip markers"
                        )
                    mujoco.mjv_initGeom(
                        scene.geoms[scene.ngeom],
                        mujoco.mjtGeom.mjGEOM_SPHERE,
                        np.array([0.012, 0.012, 0.012]),
                        data.site_xpos[site],
                        np.eye(3).reshape(-1),
                        np.asarray(color, dtype=np.float32),
                    )
                    scene.ngeom += 1

            def edit_frame(pixels, tick):
                index = max(
                    0,
                    min(
                        len(rows) - 1,
                        int(np.searchsorted(timestamps, tick, side="right") - 1),
                    ),
                )
                shown = Image.fromarray(pixels)
                penc = ImageDraw.Draw(shown)
                penc.rounded_rectangle(
                    (18, 18, 430, 119 if switches else 93), radius=9, fill="#17283a"
                )
                penc.text(
                    (31, 25), f"{name}   ·   {tick:04.2f} s", font=font, fill="#edf6ff"
                )
                penc.text(
                    (31, 56),
                    f"{progress[index]:.2f} peak retained turns",
                    font=font,
                    fill="#94e5d2",
                )
                if switches:
                    stage = "track"
                    for change in switches:
                        if tick < change["tick"] * task.dt:
                            break
                        stage = change["mode"]
                    label = {
                        "track": "Track",
                        "turn": "Replan rotation",
                        "catch": "Catch",
                    }
                    penc.text((31, 88), label[stage], font=mode_font, fill="#c7d3df")
                return np.asarray(shown)

            target = args.output / name.lower().replace(" ", "-")
            with recording(
                visual,
                target,
                camera,
                options,
                fps=50,
                scene_edit=edit_scene,
                image_edit=edit_frame,
            ) as frame:
                frame(task.data, "start.png")
                measured, samples = replay_actions(env, actions, after_step=frame)
                frame(task.data, "catch.png")
            if measured != baseline or samples != rows:
                raise ValueError("Native replay metrics differ from the control trace")
            return target / "replay.mp4", held_at_end(samples, model.opt.timestep)

    left, hold = panel(129, -40, 0.68, "Angled view")
    right, top_hold = panel(90, -82, 0.64, "Overhead view")
    if top_hold != hold or not hold["held"]:
        raise ValueError("The rendered motion did not retain the pen at the end")
    ffmpeg = shutil.which("ffmpeg")
    subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-nostdin",
            "-n",
            "-i",
            str(left),
            "-i",
            str(right),
            "-filter_complex",
            f"hstack=inputs=2:shortest=1,setpts=PTS/{args.speed}",
            "-r",
            "50",
            "-an",
            "-c:v",
            "libx264",
            "-threads",
            "2",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(args.output / "replay.mp4"),
        ],
        check=True,
    )
    with args.actions.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    write_report(
        args.output / "replay.json",
        {
            "scope": "Full native ADROIT model replay, with labeled tip markers on render copies",
            "seed": seed,
            "shift": shift.tolist(),
            "motion_sha256": digest,
            "playback_rate": args.speed,
            "verified_against_search_trace": True,
            "results": baseline,
            "final_grasp": hold,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("actions", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--speed", type=float, choices=(0.5, 1.0), default=0.5)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a fresh replay output directory")
    video(args)


if __name__ == "__main__":
    main()
