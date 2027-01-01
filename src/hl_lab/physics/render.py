"""Render the recorded MuJoCo states with the experiment camera."""

import shutil
import struct
import subprocess
import zlib
from pathlib import Path

import mujoco
import numpy as np

from .lab import OBSERVATION_RATE


def png_bytes(image: np.ndarray) -> bytes:
    rows, columns, _ = image.shape

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    header = struct.pack(">IIBBBBB", columns, rows, 8, 2, 0, 0, 0)
    pixels = b"".join(b"\x00" + row.tobytes() for row in image)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(pixels, level=1))
        + chunk(b"IEND", b"")
    )


def export(directory: Path, *, video: bool = True, time: float | None = None, contacts: bool = False) -> None:
    model = mujoco.MjModel.from_xml_path(str(directory / "scene.xml"))
    data = mujoco.MjData(model)
    with np.load(directory / "trajectory.npz") as trajectory:
        times, positions, velocities = (trajectory[name] for name in ("time", "qpos", "qvel"))
    frame = int(np.argmin(abs(times - (times[-1] / 2 if time is None else time))))
    width, height = 800, 450
    options = mujoco.MjvOption()
    options.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = contacts
    with mujoco.Renderer(model, width=width, height=height) as renderer:

        def image(index: int) -> np.ndarray:
            data.time = times[index]
            data.qpos[:] = positions[index]
            data.qvel[:] = velocities[index]
            mujoco.mj_forward(model, data)
            renderer.update_scene(data, camera="experiment", scene_option=options)
            return renderer.render()

        (directory / "frame.png").write_bytes(png_bytes(image(frame)))
        if video:
            ffmpeg = shutil.which("ffmpeg")
            if ffmpeg is None:
                raise ValueError("FFmpeg is required to export video. The still frame is already saved.")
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
                str(OBSERVATION_RATE),
                "-i",
                "pipe:0",
                "-an",
                "-vcodec",
                "libx264",
                "-preset",
                "fast",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(directory / "replay.mp4"),
            ]
            with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
                for index in range(len(times)):
                    encoder.stdin.write(image(index).tobytes())
                encoder.stdin.close()
                if encoder.wait() != 0:
                    raise RuntimeError("The experiment video encoder failed")
