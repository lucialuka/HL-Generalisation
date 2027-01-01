"""Display native ADROIT simulation during calibration, inference, and testing."""

import json
import shutil
import subprocess
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from pathlib import Path
from threading import Event, Lock, Thread
from time import monotonic, sleep
from urllib.parse import urlsplit

import mujoco
from PIL import Image

from .benchmark import CALIBRATION_SEEDS
from .demos import load
from .model import make
from .planning import catalog, execute_candidate, select_plan
from .policy import Experience
from .shifts import _nominal_support, disturbed_rollout
from .validate import require_commissioning, write_report
from .visual import camera_for, hammer_camera, options_for

PAGE = Path(__file__).resolve().parents[1] / "web" / "adroit.html"
WIDTH, HEIGHT, FPS = 800, 450, 25


def run_stage(
    stage,
    seed,
    condition,
    data,
    audit,
    release,
    progress,
    frame,
    *,
    task,
    hammer_release,
):
    require_commissioning(audit)
    if (stage == "calibration") != (seed in CALIBRATION_SEEDS):
        raise ValueError("Use a calibration seed only for the calibration view")
    if task == "hammer":
        return run_hammer(stage, seed, data, audit, hammer_release, progress, frame)
    source, episodes = load("pen", data)
    memory = Experience(
        "pen", [episode for episode in episodes if episode.episode % 5 != 4]
    )
    with make("pen") as env, make("pen") as twin:
        candidates = catalog(episodes, env.spec.max_episode_steps)
        if stage != "calibration":
            stored = json.loads(release.read_text())["tasks"]["pen"]
            if (
                stored["dataset_sha256"] != source["sha256"]
                or not stored["compression"]
            ):
                raise ValueError(
                    "The compact Pen catalog must match the installed demonstration data"
                )
            available = {(item.episode, item.speed): item for item in candidates}
            candidates = [
                available[item["episode"], item["speed"]]
                for item in stored["compression"]["retained"]
            ]
        chosen = select_plan(twin, candidates, seed, progress)
        supports = _nominal_support(twin, chosen, seed)
        env.reset(seed=seed)
        base = env.unwrapped
        camera = camera_for(base.data)
        options = options_for(False)
        copied = mujoco.MjData(base.model)
        with mujoco.Renderer(base.model, height=HEIGHT, width=WIDTH) as renderer:

            def publish(base_env, tick, mode, contacts, succeeded, force):
                if (tick + 1) % 4:
                    return
                mujoco.mj_copyData(copied, base_env.model, base_env.data)
                mujoco.mj_forward(base_env.model, copied)
                renderer.update_scene(copied, camera=camera, scene_option=options)
                frame(
                    renderer.render(),
                    {
                        "tick": tick + 1,
                        "time_s": copied.time,
                        "mode": mode,
                        "contacted_digits": contacts,
                        "goal": succeeded,
                        "force_n": force,
                    },
                )

            selected_condition = condition if stage == "test" else "nominal"
            selected_policy = "contact" if stage == "test" else "plan"
            return disturbed_rollout(
                env,
                chosen,
                supports,
                memory,
                seed,
                selected_condition,
                selected_policy,
                publish,
            )


def run_hammer(stage, seed, data, audit, release, progress, frame) -> dict:
    from .hammer import (
        HammerSearch,
        _best,
        _height,
        command,
        contact_audit,
        motion_bank,
        nearest_timing,
        read_archive,
        source_motions,
    )

    metadata, episodes = load("hammer", data)
    archive, templates = (
        ({}, []) if stage == "calibration" else read_archive(release, audit, metadata)
    )
    with make("hammer") as env, make("hammer") as shadow:
        base = env.unwrapped
        sources = source_motions(shadow.unwrapped, episodes)
        observation, _ = env.reset(seed=seed)
        shadow.reset(seed=seed)
        height = _height(base)
        horizon = env.spec.max_episode_steps
        predicted = None
        if stage == "inference":
            timing = templates[nearest_timing(archive, height)]
            chosen = command(timing, sources[timing.episode], height, horizon)
        else:
            if stage == "calibration":
                templates = motion_bank(sources)
            candidates = [
                command(item, sources[item.episode], height, horizon)
                for item in templates
            ]
            search = HammerSearch(shadow.unwrapped, 6)
            try:
                scores = search.predict(candidates, progress=progress)
            finally:
                search.close()
            index = _best(scores)
            timing, chosen, predicted = (
                templates[index],
                candidates[index],
                int(scores[index, 0]),
            )

        copied = mujoco.MjData(base.model)
        nail = int(base.model.joint("nail_dir").qposadr[0])
        home_nail = base.data.qpos[nail]
        reach, lift, strike = timing.lengths
        camera = hammer_camera()
        options = options_for(False)
        options.sitegroup[0] = 1
        with mujoco.Renderer(base.model, height=HEIGHT, width=WIDTH) as renderer:

            def publish(base_env, tick, succeeded):
                if tick % 4 and tick != horizon:
                    return
                mujoco.mj_copyData(copied, base_env.model, base_env.data)
                mujoco.mj_forward(base_env.model, copied)
                renderer.update_scene(copied, camera=camera, scene_option=options)
                phase = (
                    "Reach"
                    if tick <= reach
                    else "Lift"
                    if tick <= reach + lift
                    else "Drive"
                )
                if tick > reach + lift + strike:
                    phase = "Hold"
                frame(
                    renderer.render(),
                    {
                        "tick": tick,
                        "time_s": copied.time,
                        "mode": phase,
                        "goal": succeeded,
                        "nail_travel_mm": float((copied.qpos[nail] - home_nail) * 1000),
                    },
                )

            result = execute_candidate(env, chosen, observation, seed, observer=publish)
        contact = contact_audit(shadow.unwrapped, chosen.actions)
        ticks = result["successful_ticks"]
        if ticks != contact["audited_goal_ticks"] or (
            predicted is not None and ticks != predicted
        ):
            raise RuntimeError(
                "Hammer native goal ticks differ from the independent replay"
            )
        assisted = (
            contact["tool_nail_contact_substeps"] > 0
            and not contact["direct_hand_nail_contact_substeps"]
        )
        return {
            **result,
            "contact_audit": contact,
            "tool_verified_success": assisted and ticks >= 20,
        }


def serve(
    stage, seed, condition, data, audit, release, port, demo, *, task, hammer_release
) -> None:
    start = Event()
    lock = Lock()
    status = {
        "stage": stage,
        "task": task,
        "seed": seed,
        "condition": condition if task == "pen" and stage == "test" else "nominal",
        "state": "ready",
        "frame": 0,
    }
    latest = b""
    started_at = None

    def progress(index, count, best) -> None:
        with lock:
            status.update(candidates=index, candidate_count=count, best_goal_ticks=best)

    def frame(pixels, telemetry) -> None:
        nonlocal latest, started_at
        if started_at is None:
            started_at = monotonic()
        sleep(max(0.0, started_at + telemetry["time_s"] - monotonic()))
        stream = BytesIO()
        Image.fromarray(pixels).save(stream, format="JPEG", quality=83)
        with lock:
            latest = stream.getvalue()
            status.update(state="running", frame=status["frame"] + 1, **telemetry)

    class Handler(BaseHTTPRequestHandler):
        def reply(self, content, mime, code=200):
            self.send_response(code)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(content)

        def do_GET(self):
            path = urlsplit(self.path).path
            if path == "/":
                self.reply(PAGE.read_bytes(), "text/html; charset=utf-8")
            elif path == "/state":
                with lock:
                    content = json.dumps(status, allow_nan=False).encode()
                self.reply(content, "application/json")
            elif path == "/frame" and latest:
                self.reply(latest, "image/jpeg")
            else:
                self.reply(b"", "text/plain", 404)

        def do_POST(self):
            with lock:
                if self.path != "/run":
                    code = 404
                elif status["state"] in ("planning", "running"):
                    code = 409
                else:
                    status["state"] = "planning"
                    start.set()
                    code = 202
            self.reply(b"{}", "application/json", code)

        def log_message(self, *args):
            return

    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        print(
            f"ADROIT live viewer at http://127.0.0.1:{server.server_port}", flush=True
        )
        if demo:
            start.set()
        try:
            while True:
                start.wait()
                started_at = None
                with lock:
                    start.clear()
                    status.update(
                        state="planning",
                        candidates=0,
                        candidate_count=None,
                        best_goal_ticks=0,
                        tick=None,
                        mode=None,
                        result=None,
                        error=None,
                    )
                try:
                    result = run_stage(
                        stage,
                        seed,
                        condition,
                        data,
                        audit,
                        release,
                        progress,
                        frame,
                        task=task,
                        hammer_release=hammer_release,
                    )
                    with lock:
                        status.update(state="finished", result=result)
                except (ValueError, OSError, RuntimeError, KeyError) as error:
                    with lock:
                        status.update(state="error", error=str(error))
        finally:
            server.shutdown()
            worker.join()


def record(
    stage, seed, condition, data, audit, release, directory, *, task, hammer_release
) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise ValueError("FFmpeg is required for a rollout recording")
    directory.mkdir(parents=True, exist_ok=True)
    frames = []
    arguments = [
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
        str(FPS),
        "-i",
        "pipe:0",
        "-an",
        "-vcodec",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(directory / "rollout.mp4"),
    ]
    with subprocess.Popen(arguments, stdin=subprocess.PIPE) as encoder:

        def frame(pixels, telemetry):
            frames.append(telemetry)
            encoder.stdin.write(pixels.tobytes())

        try:
            result = run_stage(
                stage,
                seed,
                condition,
                data,
                audit,
                release,
                None,
                frame,
                task=task,
                hammer_release=hammer_release,
            )
        finally:
            encoder.stdin.close()
            if encoder.wait() and frames:
                raise RuntimeError("FFmpeg could not encode the rollout")
    write_report(
        directory / "rollout.json",
        {"task": task, "stage": stage, "trial": result, "frames": frames},
    )
