"""Run the shaft-roll gait and render a replay of the retained turns."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from hl_lab.adroit.visual import camera_for, options_for
from hl_lab.dex.plant import HandPlant
from hl_lab.dex.roll import RollRecorder
from hl_lab.dex.roll_gait import RollGait, RollGaitConfig


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, default=Path("runs/dex/roll/replay"))
    parser.add_argument("--stride", type=int, default=40)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    plant = HandPlant(seed=args.seed)
    plant.reset(args.seed)
    renderer = mujoco.Renderer(plant.model, width=640, height=480)
    camera = camera_for(plant.data)
    camera.distance = 0.42
    camera.azimuth = 140
    camera.elevation = -28
    options = options_for(False)
    font = ImageFont.load_default(size=18)
    frames: list[tuple[np.ndarray, float]] = []
    step = {"n": 0}
    roll = {"recorder": None}

    def capture(plant: HandPlant) -> None:
        step["n"] += 1
        if roll["recorder"] is None:
            roll["recorder"] = RollRecorder(plant)
        roll["recorder"](plant)
        if step["n"] % args.stride:
            return
        renderer.update_scene(plant.data, camera=camera, scene_option=options)
        turns = roll["recorder"].roll / (2 * np.pi)
        frames.append((renderer.render().copy(), turns))

    result = RollGait(plant, RollGaitConfig(seed=args.seed)).run(observer=capture)
    renderer.close()
    plant.close()

    (args.output / "result.json").write_text(json.dumps(result.to_dict(), indent=2))
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise SystemExit("ffmpeg is required to write the replay")
    video = args.output / "replay.mp4"
    command = [
        ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
        "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", "640x480",
        "-framerate", "25", "-i", "pipe:0", "-an", "-vcodec", "libx264",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(video),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        assert encoder.stdin is not None
        for index, (frame, turns) in enumerate(frames):
            image = Image.fromarray(frame)
            draw = ImageDraw.Draw(image)
            label = f"shaft roll  frame {index}  net {turns:+.2f} turns"
            draw.rectangle((8, 8, 430, 34), fill=(0, 0, 0))
            draw.text((14, 12), label, fill=(255, 255, 255), font=font)
            encoder.stdin.write(np.asarray(image).tobytes())
        encoder.stdin.close()
        if encoder.wait() != 0:
            raise SystemExit("ffmpeg failed")
    print(json.dumps(result.to_dict(), indent=2))
    print(f"wrote {video} ({len(frames)} frames)")


if __name__ == "__main__":
    main()
