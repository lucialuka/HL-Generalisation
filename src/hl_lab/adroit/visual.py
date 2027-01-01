"""Render the actual ADROIT mesh and collision groups without changing mechanics."""

import json
import shutil
import subprocess
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

from .model import JOINT_GROUPS, TASKS, make


def camera_for(data: mujoco.MjData) -> mujoco.MjvCamera:
    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(camera)
    camera.lookat[:] = data.site("S_grasp").xpos
    camera.lookat[1] -= 0.042
    camera.distance = 0.53
    camera.azimuth = 128
    camera.elevation = -44
    return camera


def hammer_camera() -> mujoco.MjvCamera:
    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(camera)
    camera.lookat[:] = (0.015, -0.15, 0.16)
    camera.distance, camera.azimuth, camera.elevation = 0.76, 134, -33
    return camera


def options_for(collision: bool) -> mujoco.MjvOption:
    result = mujoco.MjvOption()
    result.geomgroup[1] = not collision
    result.geomgroup[3] = 0
    result.geomgroup[4] = collision
    result.sitegroup[:] = 0
    result.sitegroup[4] = collision
    result.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = collision
    return result


def _program(base, home: np.ndarray, tick: int) -> tuple[np.ndarray, str]:
    action = home.copy()
    stage = tick // 48
    if stage >= len(JOINT_GROUPS):
        return action, "return to initial posture"
    group, joints = tuple(JOINT_GROUPS.items())[stage]
    fraction = float(np.sin(np.pi * (tick % 48) / 48) ** 2)
    for name in joints:
        actuator = base.model.actuator(f"A_{name}").id
        value = 0.44 if name[-1] in "012" else -0.18
        if group == "wrist":
            value = 0.32 if name == "WRJ1" else -0.32
        action[actuator] += fraction * (value - action[actuator])
    return action.astype(np.float32), group


def render(
    task: str,
    directory: Path,
    seed: int = 4100,
    *,
    video: bool = True,
    collision: bool = False,
) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    with make(task) as env:
        env.reset(seed=seed)
        base = env.unwrapped
        model, data = base.model, base.data
        camera = camera_for(data)
        options = options_for(collision)
        width, height = 960, 540
        with mujoco.Renderer(model, width=width, height=height) as renderer:
            renderer.update_scene(data, camera=camera, scene_option=options)
            Image.fromarray(renderer.render()).save(directory / "hand.png")
            camera.azimuth += 160
            renderer.update_scene(data, camera=camera, scene_option=options)
            Image.fromarray(renderer.render()).save(directory / "opposite-view.png")
            camera.azimuth -= 160
            if not video:
                return
            ffmpeg = shutil.which("ffmpeg")
            if not ffmpeg:
                raise ValueError("FFmpeg is required to render an ADROIT replay")
            addresses = model.jnt_qposadr[model.actuator_trnid[:, 0]]
            home = np.clip((data.qpos[addresses] - base.act_mean) / base.act_rng, -1, 1)
            command = [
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
                f"{width}x{height}",
                "-framerate",
                "25",
                "-i",
                "pipe:0",
                "-an",
                "-vcodec",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(directory / "commissioning.mp4"),
            ]
            records = []
            with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
                for tick in range(320):
                    action, group = _program(base, home, tick)
                    # Commissioning continues beyond Gymnasium's task cap without changing physics or commands.
                    _, _, _, _, info = base.step(action)
                    if tick % 4 == 0:
                        renderer.update_scene(data, camera=camera, scene_option=options)
                        encoder.stdin.write(renderer.render().tobytes())
                        records.append(
                            {
                                "time_s": float(data.time),
                                "excited_joint_group": group,
                                "contacts": int(data.ncon),
                                "joint_positions": data.qpos[addresses].tolist(),
                                "benchmark_success_at_frame": bool(info["success"]),
                            }
                        )
                encoder.stdin.close()
                if encoder.wait():
                    raise RuntimeError("FFmpeg could not encode the ADROIT replay")
    (directory / "commissioning.json").write_text(
        json.dumps(
            {
                "environment": TASKS[task].env_id,
                "seed": seed,
                "purpose": "open-loop joint commissioning",
                "frames": records,
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
