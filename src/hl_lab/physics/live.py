"""Loopback viewer that runs a paced episode and displays the actual physics scene."""

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Event, Thread
from urllib.parse import urlsplit

import mujoco

from .lab import build, integrate
from .render import png_bytes
from .scenes import Task

PAGE = Path(__file__).resolve().parents[1] / "web" / "physics.html"


def serve(task: str, profile: str, seed: int, mode: str, params: dict | None, port: int, demo: bool) -> None:
    request = Event()
    frame = b""
    status = {
        "task": task,
        "profile": profile,
        "controller": mode,
        "seed": seed,
        "state": "ready",
        "frame": 0,
    }
    scene_options = mujoco.MjvOption()
    scene_options.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = True

    class Viewer(BaseHTTPRequestHandler):
        def send(self, content: bytes, mime: str, status_code: int = 200) -> None:
            self.send_response(status_code)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(content)

        def do_GET(self) -> None:
            path = urlsplit(self.path).path
            if path == "/":
                self.send(PAGE.read_bytes(), "text/html; charset=utf-8")
            elif path == "/state":
                self.send(json.dumps(status.copy(), allow_nan=False).encode(), "application/json")
            elif path == "/frame" and frame:
                self.send(frame, "image/png")
            else:
                self.send(b"", "text/plain", 404)

        def do_POST(self) -> None:
            if self.path != "/run" or self.headers.get_content_type() != "application/json":
                self.send(b"", "application/json", 400)
            elif status["state"] == "running" or request.is_set():
                self.send(b"{}", "application/json", 409)
            else:
                request.set()
                self.send(b"{}", "application/json", 202)

        def log_message(self, format: str, *args: object) -> None:
            return

    with ThreadingHTTPServer(("127.0.0.1", port), Viewer) as server:
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        print(f"3-D experiment viewer at http://127.0.0.1:{server.server_port}", flush=True)
        if demo:
            request.set()
        try:
            while True:
                request.wait()
                status.update(state="running", time=0.0, phase="initializing", contacts=0, outcome=None)
                request.clear()
                plant = build(task, profile, seed, mode, params)
                with mujoco.Renderer(plant.model, width=800, height=450) as renderer:
                    snapshot = mujoco.MjData(plant.model)
                    next_frame = 0.0

                    def publish(current: Task, snapshot: mujoco.MjData = snapshot) -> None:
                        nonlocal frame, next_frame
                        time = float(current.data.time)
                        if time < next_frame:
                            return
                        next_frame += 1 / 15
                        snapshot.time = time
                        snapshot.qpos[:] = current.data.qpos
                        snapshot.qvel[:] = current.data.qvel
                        mujoco.mj_forward(current.model, snapshot)
                        renderer.update_scene(snapshot, camera="experiment", scene_option=scene_options)
                        frame = png_bytes(renderer.render())
                        status.update(
                            frame=status["frame"] + 1,
                            time=time,
                            phase=current.phase,
                            contacts=current.data.ncon,
                        )

                    trial = integrate(plant, pace=True, publish=publish)
                status.update(
                    state="finished", outcome="Success" if trial.outcome["success"] else "Criterion missed"
                )
        finally:
            server.shutdown()
            worker.join()
