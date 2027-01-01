"""Extract verified numeric trajectories from the pinned DexJoCo-X Training v1 tar."""

import argparse
import hashlib
import io
import json
import tarfile
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from tempfile import NamedTemporaryFile
from threading import Lock
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


@dataclass(frozen=True)
class Member:
    path: str
    offset: int
    header_bytes: int
    size: int
    sha256: str


def padded(bytes_count: int) -> int:
    return ((bytes_count + 511) // 512) * 512


def bundle_index(package: dict) -> dict[str, Member]:
    """Index the regular files before the archive's prepared, hardlinked readers."""
    records = package["files"]
    sums_size = sum(67 + len(item["path"].encode("utf-8")) for item in records)
    offset = 0
    found = {}
    for row in records:
        path = row["path"]
        if path == "bundle/catalog.json":
            # The archive inserts SHA256SUMS after the root README files.
            offset += 512 + padded(sums_size)
        if path.startswith("prepared/"):
            break
        header = tarfile.TarInfo(path)
        header.size = row["bytes"]
        count = len(header.tobuf(tarfile.PAX_FORMAT))
        if path.startswith("bundle/"):
            found[path] = Member(path, offset, count, header.size, row["sha256"])
        offset += count + padded(header.size)
    return found


class Archive:
    def __init__(self, package: dict, endpoint: str):
        hub = package["huggingface"]
        filename = hub["path_prefix"] + package["archive"]
        self.origin = (
            f"{endpoint}/datasets/{hub['repo_id']}/resolve/{hub['revision']}/{filename}"
        )
        self.length = package["bytes"]
        self.lock = Lock()
        self.location = None

    def _range(self, url: str, first: int, last: int) -> tuple[bytes, str]:
        request = Request(
            url,
            headers={"Range": f"bytes={first}-{last}", "Accept-Encoding": "identity"},
        )
        expected = f"bytes {first}-{last}/{self.length}"
        count = last - first + 1
        with urlopen(request, timeout=45) as response:
            if (
                response.status != 206
                or response.headers.get("Content-Range") != expected
            ):
                raise ValueError(
                    f"Archive server did not return the requested range {expected}"
                )
            result, location = response.read(count + 1), response.geturl()
        if len(result) != count:
            raise ValueError(f"Incomplete archive range {expected}")
        return result, location

    def _download(self, first: int, last: int) -> bytes:
        with self.lock:
            if self.location is None:
                _, self.location = self._range(self.origin, 0, 0)
            location = self.location
        try:
            return self._range(location, first, last)[0]
        except HTTPError as error:
            if location == self.origin or error.code not in (401, 403):
                raise
            with self.lock:
                if location == self.location:
                    _, self.location = self._range(self.origin, 0, 0)
                location = self.location
            return self._range(location, first, last)[0]

    def read(self, member: Member) -> bytes:
        first = member.offset
        last = first + member.header_bytes + member.size - 1
        for attempt in range(3):
            try:
                data = self._download(first, last)
                break
            except (URLError, TimeoutError, ConnectionError) as error:
                transient = not isinstance(error, HTTPError) or error.code in (
                    429,
                    500,
                    502,
                    503,
                    504,
                )
                if not transient or attempt == 2:
                    raise
                time.sleep(0.5 * 2**attempt)
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:") as bundle:
            header = bundle.next()
            if (
                header is None
                or not header.isfile()
                or (header.name, header.size) != (member.path, member.size)
            ):
                raise ValueError(
                    f"Archive header does not match the index at {member.path}"
                )
            payload = bundle.extractfile(header).read()
        if hashlib.sha256(payload).hexdigest() != member.sha256:
            raise ValueError(f"Archive member checksum differs for {member.path}")
        return payload


def publish(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        dir=path.parent, prefix=f".{path.name}.", delete=False
    ) as stream:
        staging = Path(stream.name)
        try:
            stream.write(payload)
            stream.close()
            staging.replace(path)
        finally:
            staging.unlink(missing_ok=True)


def cached(root: Path, member: Member) -> bytes | None:
    target = root / member.path
    if target.is_file() and target.stat().st_size == member.size:
        data = target.read_bytes()
        if hashlib.sha256(data).hexdigest() == member.sha256:
            return data
    return None


def save_group(archive: Archive, root: Path, same: list[Member]) -> int:
    existing = [cached(root, member) for member in same]
    payload = next((body for body in existing if body is not None), None)
    required = payload is None
    if required:
        payload = archive.read(same[0])
    for member, local in zip(same, existing, strict=True):
        if local is None:
            publish(root / member.path, payload)
    return same[0].size if required else 0


def select(
    upstream: Path, package: dict, tasks, hands, count: int
) -> dict[str, list[dict]]:
    catalog = json.loads((upstream / "dataset/catalog.json").read_bytes())
    tasks, hands = tasks or catalog["tasks"], hands or catalog["hands"]
    if (
        set(tasks) - set(catalog["tasks"])
        or set(hands) - set(catalog["hands"])
        or len(set(tasks)) != len(tasks)
        or len(set(hands)) != len(hands)
        or not 1 <= count <= 50
    ):
        raise ValueError(
            "Select distinct released tasks and hands and 1–50 training episodes per cell"
        )
    chosen = {}
    for task in tasks:
        path = upstream / "dataset/manifests" / f"{task}.json"
        source = path.read_bytes()
        if (
            hashlib.sha256(source).hexdigest()
            != package["source"]["manifest_sha256"][path.name]
        ):
            raise ValueError(f"Pinned dataset manifest checksum differs for {task}")
        rows = json.loads(source)
        chosen[task] = []
        for hand in hands:
            group = sorted(
                (row for row in rows if row["hand"] == hand),
                key=lambda row: row["scene_id"],
            )
            if len(group) != 50 or any(
                row["task"] != task or row["split"] != "train" for row in group
            ):
                raise ValueError(f"Unexpected published training cell {task}/{hand}")
            chosen[task].extend(
                group
                if count == 50
                else [group[i * len(group) // count] for i in range(count)]
            )
    return chosen


def fetch(
    upstream: Path, root: Path, endpoint: str, tasks, hands, count: int, workers: int
) -> None:
    package_file = upstream / "dataset/PACKAGES.json"
    package = json.loads(package_file.read_bytes())
    selected = select(upstream, package, tasks, hands, count)
    members = bundle_index(package)
    groups = defaultdict(dict)
    for rows in selected.values():
        for row in rows:
            for kind in ("contract", "tensor"):
                part = PurePosixPath(row[kind])
                path = str(PurePosixPath("bundle") / part)
                member = members[path]
                if (
                    part.is_absolute()
                    or ".." in part.parts
                    or member.sha256 != row[f"{kind}_sha256"]
                ):
                    raise ValueError(
                        f"Training manifest and archive member disagree for {path}"
                    )
                groups[member.sha256][member.path] = member
    archive = Archive(package, endpoint)
    episodes = sum(len(rows) for rows in selected.values())
    print(
        f"Authenticating {episodes} numeric episodes in {len(groups)} unique archive ranges",
        flush=True,
    )
    remote_bytes = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = [
            pool.submit(save_group, archive, root, list(group.values()))
            for group in groups.values()
        ]
        for index, job in enumerate(as_completed(jobs), 1):
            remote_bytes += job.result()
            if index % 100 == 0:
                print(f"{index}/{len(groups)} archive members verified", flush=True)
    row_counts = {}
    for task, rows in selected.items():
        path = root / "bundle/manifests" / f"{task}.json"
        publish(path, (json.dumps(rows, indent=2) + "\n").encode())
        row_counts[task] = len(rows)
    report = {
        "dataset": package["huggingface"]["repo_id"],
        "revision": package["huggingface"]["revision"],
        "version": package["dataset_version"],
        "archive_sha256": package["sha256"],
        "package_index_sha256": hashlib.sha256(package_file.read_bytes()).hexdigest(),
        "source_manifest_sha256": {
            f"{name}.json": package["source"]["manifest_sha256"][f"{name}.json"]
            for name in selected
        },
        "episode_counts": row_counts,
        "hands": sorted({row["hand"] for rows in selected.values() for row in rows}),
        "episode_selection": "uniform index spacing within published training cell",
        "numeric_files_verified": sum(len(group) for group in groups.values()),
        "numeric_payload_bytes_verified": sum(
            member.size for group in groups.values() for member in group.values()
        ),
        "numeric_payload_bytes_downloaded": remote_bytes,
    }
    publish(root / "provenance.json", (json.dumps(report, indent=2) + "\n").encode())
    print(root / "provenance.json", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("upstream", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--hub", default="https://huggingface.co")
    parser.add_argument("--tasks", nargs="+")
    parser.add_argument("--hands", nargs="+")
    parser.add_argument("--per-cell", type=int, default=50)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Use at least one download worker")
    fetch(
        args.upstream,
        args.output,
        args.hub.rstrip("/"),
        args.tasks,
        args.hands,
        args.per_cell,
        args.workers,
    )
