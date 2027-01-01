"""Fetch the numeric fields and metadata from DexJoCo2's pinned LeRobot release."""

import argparse
import hashlib
import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from urllib.parse import quote
from urllib.request import urlopen

REPOSITORY = "DexJoCo/DexJoCo2-LeRobot"
REVISION = "63a7ad61483d3d9f12eca8f1cb6ccd7850cf21ad"
TASKS = (
    "assembly",
    "cabinet_retrieval",
    "card_swiping",
    "childproof_bottle",
    "click_mouse",
    "fold_glasses",
    "hammer_nail",
    "hanoi",
    "insert_usb",
    "microwave_cook",
    "photograph",
    "pick_bucket",
    "pipette_transfer",
    "power_screwdriving",
    "safe_unlocking",
    "unlock_phone",
    "water_plant",
    "weigh_boxes",
)


def digest(path: Path, file: dict) -> tuple[str, str]:
    expected = file.get("lfs")
    with path.open("rb") as stream:
        if expected:
            return hashlib.file_digest(stream, "sha256").hexdigest(), expected["oid"]
        blob = hashlib.sha1(f"blob {file['size']}\0".encode(), usedforsecurity=False)
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            blob.update(chunk)
        return blob.hexdigest(), file["oid"]


def valid(path: Path, file: dict) -> bool:
    if not path.is_file() or path.stat().st_size != file["size"]:
        return False
    actual, expected = digest(path, file)
    return actual == expected


def files_for(endpoint: str, task: str) -> list[dict]:
    url = f"{endpoint}/api/datasets/{REPOSITORY}/tree/{REVISION}/{task}?recursive=true"
    with urlopen(url, timeout=30) as response:
        listing = json.load(response)
    files = []
    for item in listing:
        if item["type"] != "file":
            continue
        path = PurePosixPath(item["path"])
        if path.parts[0] != task or ".." in path.parts:
            raise ValueError(f"Unexpected release path {path}")
        directory = path.parts[1]
        if directory == "data" or directory == "meta" or path.name == "checksums.json":
            files.append(item)
    if not any(
        "/data/" in item["path"] and item["path"].endswith(".parquet") for item in files
    ):
        raise ValueError(f"Release listing lacks numeric data for {task}")
    return files


def fetch_file(
    endpoint: str, root: Path, file: dict, *, repository=REPOSITORY, revision=REVISION
) -> dict:
    target = root / file["path"]
    if not valid(target, file):
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_suffix(target.suffix + ".part")
        url = (
            f"{endpoint}/datasets/{repository}/resolve/{revision}/{quote(file['path'])}"
        )
        with urlopen(url, timeout=40) as response, partial.open("wb") as stream:
            remaining = file["size"] + 1
            while remaining:
                chunk = response.read(min(remaining, 1 << 20))
                if not chunk:
                    break
                stream.write(chunk)
                remaining -= len(chunk)
        if not valid(partial, file):
            raise RuntimeError(f"Release checksum mismatch for {file['path']}")
        partial.replace(target)
    with target.open("rb") as stream:
        sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
    return {"path": file["path"], "bytes": file["size"], "sha256": sha256}


def fetch(root: Path, endpoint: str, tasks: list[str], workers: int) -> None:
    root.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        files = [
            item
            for listing in pool.map(lambda task: files_for(endpoint, task), tasks)
            for item in listing
        ]
        total = sum(row["size"] for row in files if not valid(root / row["path"], row))
        if total > shutil.disk_usage(root).free:
            raise RuntimeError(
                f"The pinned numeric dataset needs {total:,} available bytes"
            )
        print(
            f"Fetching {len(files)} numeric and metadata files, {total / 1e6:.1f} MB to download",
            flush=True,
        )
        verified = list(pool.map(lambda item: fetch_file(endpoint, root, item), files))
    manifest = root / "manifest.json"
    staging = manifest.with_suffix(".tmp")
    staging.write_text(
        json.dumps(
            {
                "dataset": REPOSITORY,
                "revision": REVISION,
                "tasks": tasks,
                "files": verified,
            },
            indent=2,
        )
        + "\n"
    )
    staging.replace(manifest)
    print(manifest, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    parser.add_argument("--hub", default="https://huggingface.co")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1 or len(set(args.tasks)) != len(args.tasks):
        parser.error("Use distinct tasks and at least one download worker")
    fetch(args.root, args.hub.rstrip("/"), args.tasks, args.workers)
