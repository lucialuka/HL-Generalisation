"""Loopback HTTP dashboard for live experiments and recorded bench telemetry."""

import json
import logging
import os
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Event, Lock, Thread
from urllib.parse import parse_qs, urlsplit

from .experiment import simulate
from .memory import Archive
from .model import Structure
from .plant import SCENARIOS, Scenario
from .study import TEST_MODES

WEB = Path(__file__).with_name("web")
PHASES = ("training", "inference", "testing")
LOGGER = logging.getLogger(__name__)


class Stopped(Exception):
    """The viewer requested a stop between control samples."""


class LiveState:
    def __init__(self, archive: Archive, release: tuple[Structure, ...], archive_path: Path | None):
        self.archive = archive
        self.release = release
        self.archive_path = archive_path
        self.lock = Lock()
        self.cancel = Event()
        self.frames: deque[tuple[int, dict]] = deque(maxlen=1400)
        self.serial = 0
        self.run_id = 0
        self.metadata: dict = {"status": "ready", "source": "simulation"}
        self.metrics: dict | None = None

    def start(self, scenario: Scenario, phase: str, mode: str, seed: int, speed: float) -> None:
        if phase not in PHASES or mode not in TEST_MODES or speed not in (1, 2, 4):
            raise ValueError("invalid stage, controller, or playback speed")
        if phase == "training" and (
            scenario.split != "development" or scenario.change not in ("none", "shift")
        ):
            raise ValueError("choose a labelled calibration trial for training")
        with self.lock:
            if self.metadata["status"] == "running":
                raise ValueError("a run is already active")
            self.cancel.clear()
            self.frames.clear()
            self.run_id += 1
            self.metrics = None
            self.metadata = {
                "status": "running",
                "source": "simulation",
                "scenario": scenario.name,
                "phase": phase,
                "mode": mode,
                "seed": seed,
                "channels": scenario.channels,
                "law": scenario.law,
            }
        Thread(target=self._run, args=(scenario, phase, mode, seed, speed), daemon=True).start()

    def _append(self, sample: dict) -> None:
        with self.lock:
            self.serial += 1
            self.frames.append((self.serial, sample))

    def _publish(self, sample: dict) -> None:
        if self.cancel.is_set():
            raise Stopped
        self._append(sample)

    def _run(self, scenario: Scenario, phase: str, mode: str, seed: int, speed: float) -> None:
        status, error, metrics = "finished", None, None
        try:
            result = simulate(
                scenario,
                mode,
                seed,
                self.archive,
                extra=self.release,
                sink=self._publish,
                pace=speed,
                phase=phase,
                collect=phase == "training",
            )
            metrics = result.metrics
            if result.experience is not None:
                records = [item for item in self.archive.records if item.trial != result.experience.trial]
                self.archive = Archive.compact([*records, result.experience])
                if self.archive_path:
                    self.archive.write(self.archive_path)
        except Stopped:
            status = "stopped"
        except Exception as exc:
            LOGGER.exception("Live experiment failed")
            status, error = "failed", str(exc)
        with self.lock:
            self.metadata["status"] = status
            self.metadata["error"] = error
            self.metrics = metrics

    def read(self, after: int) -> dict:
        with self.lock:
            return {
                "run_id": self.run_id,
                "last": self.serial,
                "metadata": self.metadata.copy(),
                "archive_records": self.metadata.get("archive_records", len(self.archive.records)),
                "metrics": self.metrics,
                "samples": [sample for number, sample in self.frames if number > after],
            }


class TraceState(LiveState):
    def __init__(self, path: Path):
        super().__init__(Archive(), (), None)
        self.path = path
        self.metadata = {"status": "waiting", "source": "hardware"}
        self.position = 0
        self.inode = None
        self.run_id = 1
        self.reader_lock = Lock()

    def read(self, after: int) -> dict:
        with self.reader_lock:
            try:
                with self.path.open() as handle:
                    info = os.fstat(handle.fileno())
                    if info.st_ino != self.inode or info.st_size < self.position:
                        self.position = 0
                        self.inode = info.st_ino
                        self.frames.clear()
                        self.run_id += 1
                        self.metadata = {"status": "waiting", "source": "hardware"}
                        self.metrics = None
                    handle.seek(self.position)
                    for line in handle:
                        if not line.endswith("\n"):
                            break
                        record = json.loads(line)
                        kind = record.pop("type", "sample")
                        if kind == "sample":
                            self._append(record)
                        elif kind == "run":
                            self.metadata = record
                        elif kind == "summary":
                            self.metrics = record
                            self.metadata["status"] = record.get("status", "finished")
                            if "error" in record:
                                self.metadata["error"] = record["error"]
                        self.position += len(line.encode("utf-8"))
            except FileNotFoundError:
                pass
        return super().read(after)


def serve(
    port: int,
    archive: Archive,
    release: tuple[Structure, ...],
    archive_path: Path | None = None,
    trace: Path | None = None,
    demo: bool = False,
) -> None:
    state = TraceState(trace) if trace else LiveState(archive, release, archive_path)

    class Handler(BaseHTTPRequestHandler):
        def _send(self, body: bytes, mime: str, code: int = 200) -> None:
            self.send_response(code)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, data, code: int = 200) -> None:
            self._send(json.dumps(data, allow_nan=False).encode(), "application/json", code)

        def do_GET(self) -> None:
            url = urlsplit(self.path)
            if url.path == "/api/catalog":
                self._json(
                    {
                        "phases": PHASES,
                        "modes": TEST_MODES,
                        "read_only": trace is not None,
                        "scenarios": [
                            {
                                "name": item.name,
                                "law": item.law,
                                "split": item.split,
                                "calibration": item.split == "development"
                                and item.change in ("none", "shift"),
                            }
                            for item in SCENARIOS.values()
                        ],
                    }
                )
            elif url.path == "/api/live":
                try:
                    after = int(parse_qs(url.query).get("after", ["0"])[0])
                    self._json(state.read(after))
                except (ValueError, OSError) as exc:
                    self._json({"error": str(exc)}, 400)
            elif url.path in ("/", "/style.css", "/app.js"):
                name, mime = {
                    "/": ("index.html", "text/html; charset=utf-8"),
                    "/style.css": ("style.css", "text/css; charset=utf-8"),
                    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
                }[url.path]
                self._send((WEB / name).read_bytes(), mime)
            else:
                self._json({"error": "unknown route"}, 404)

        def do_POST(self) -> None:
            if trace is not None:
                self._json({"error": "the trace viewer is read-only"}, 405)
                return
            if self.headers.get_content_type() != "application/json":
                self._json({"error": "expected application/json"}, 415)
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 4096:
                    raise ValueError("invalid request body size")
                body = json.loads(self.rfile.read(size))
                if self.path == "/api/run":
                    seed = int(body["seed"])
                    if not 0 <= seed < 2**32:
                        raise ValueError("seed must be an unsigned 32-bit integer")
                    state.start(
                        SCENARIOS[body["scenario"]], body["phase"], body["mode"], seed, float(body["speed"])
                    )
                elif self.path == "/api/stop":
                    state.cancel.set()
                else:
                    self._json({"error": "unknown route"}, 404)
                    return
                self._json({"ok": True})
            except (KeyError, TypeError, ValueError) as exc:
                self._json({"error": str(exc)}, 400)

        def log_message(self, fmt: str, *args: object) -> None:
            if args and str(args[0]).startswith(("GET /api/live", "GET /favicon")):
                return
            super().log_message(fmt, *args)

    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        print(f"Experiment dashboard at http://127.0.0.1:{server.server_port}", flush=True)
        if demo and not trace:
            state.start(SCENARIOS["tank-composed"], "testing", "composed", 1001, 1)
        try:
            server.serve_forever()
        finally:
            state.cancel.set()
