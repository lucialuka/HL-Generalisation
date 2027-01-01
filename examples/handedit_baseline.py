"""Score unchanged inputs on published HandEdit samples using its offline metrics."""

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from statistics import median
from urllib.request import urlopen

from dexjoco2_data import fetch_file

REPOSITORY = "HandEdit/HandEdit"
REVISION = "b973ef3e5f2cd61c3212f7d6a4e92c3a2001972a"
TRACKS = ("Hand", "Hand-Arm")
GROUPS = ("originals", "pseudo_gt", "robot_masks", "hand_masks")


def listing(endpoint: str, directory: str) -> dict:
    url = f"{endpoint}/api/datasets/{REPOSITORY}/tree/{REVISION}/{directory}"
    with urlopen(url, timeout=30) as response:
        rows = json.load(response)
    return {
        row["path"]: row
        for row in rows
        if row["type"] == "file"
        and PurePosixPath(row["path"]).parent == PurePosixPath(directory)
    }


def select(rows: list[dict], count: int) -> list[dict]:
    by_targets = defaultdict(list)
    for row in rows:
        by_targets[row["target_robot"]].append(row)
    ordered = [
        sorted(items, key=lambda row: row["id"])
        for _, items in sorted(by_targets.items())
    ]
    return [
        row
        for i in range(max(map(len, ordered)))
        for group in ordered
        for row in group[i : i + 1]
    ][:count]


def fetch(root: Path, endpoint: str, count: int) -> None:
    selected, files = {}, {}

    def download(row):
        return fetch_file(endpoint, root, row, repository=REPOSITORY, revision=REVISION)

    with ThreadPoolExecutor(max_workers=3) as pool:
        for track in TRACKS:
            prefix = f"test-samples/{track}"
            index = f"{prefix}/metadata/test-samples.json"
            entry = listing(endpoint, f"{prefix}/metadata")[index]

            files[index] = download(entry)
            metadata = json.loads((root / index).read_bytes())
            directories = [f"{prefix}/{group}" for group in GROUPS]
            available = {
                path: row
                for entries in pool.map(
                    lambda directory: listing(endpoint, directory), directories
                )
                for path, row in entries.items()
            }
            matched = []
            for item in metadata["samples"]:
                paths = {
                    name: f"{prefix}/" + item["image_paths"][name].replace("\\", "/")
                    for name in GROUPS
                }
                if all(path in available for path in paths.values()):
                    matched.append(
                        {
                            "id": item["id"],
                            "target_robot": item["target_robot"],
                            "source_dataset": item["source_dataset"],
                            "paths": paths,
                        }
                    )
            if len(matched) < count:
                raise ValueError(
                    f"Only {len(matched)} complete preview pairs were found in {track}"
                )
            subset = select(matched, count)
            required = [
                available[path] for row in subset for path in row["paths"].values()
            ]
            for retrieved in pool.map(download, required):
                files[retrieved["path"]] = retrieved
            selected[track] = {
                "sample_count": len(metadata["samples"]),
                "complete_pairs": len(matched),
                "samples": subset,
            }
            print(
                f"{track}: {len(subset)} verified preview samples across {len({row['target_robot'] for row in subset})} targets",
                flush=True,
            )
    report = {
        "dataset": REPOSITORY,
        "revision": REVISION,
        "tracks": selected,
        "files": files,
    }
    atomic_report(root / "manifest.json", report)


def atomic_report(path: Path, report: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def score(root: Path, upstream: Path, output: Path) -> None:
    sys.path.insert(0, str(upstream))
    from handedit_eval.io_utils import (
        load_image_rgb,
        load_mask,
        resize_mask_to,
        resize_to_match,
    )
    from handedit_eval.metrics.generic import masked_mse, ssim_rgb
    from handedit_eval.metrics.handedit import _skin_mask

    manifest = json.loads((root / "manifest.json").read_bytes())
    if (manifest["dataset"], manifest["revision"]) != (REPOSITORY, REVISION):
        raise ValueError("Use the pinned HandEdit test preview")
    results = {}
    for track, release in manifest["tracks"].items():
        rows = []
        for sample in release["samples"]:
            paths = {name: root / path for name, path in sample["paths"].items()}
            for name, path in paths.items():
                expected = manifest["files"][sample["paths"][name]]["sha256"]
                with path.open("rb") as stream:
                    actual = hashlib.file_digest(stream, "sha256").hexdigest()
                if actual != expected:
                    raise ValueError(f"Preview checksum mismatch for {path}")
            original, reference = (
                load_image_rgb(str(paths[name])) for name in ("originals", "pseudo_gt")
            )
            resized = original.shape != reference.shape
            original, reference = resize_to_match(original, reference)
            robot, human = (
                resize_mask_to(reference.shape[:2], load_mask(str(paths[name])))
                for name in ("robot_masks", "hand_masks")
            )
            edit_region = (robot | human).astype(bool)
            if not 0 < edit_region.sum() < edit_region.size:
                raise ValueError(
                    f"Image shape or mask does not match the released preview ID {sample['id']}"
                )
            fraction = float(edit_region.mean())
            error = masked_mse(original, reference)
            edit_error = masked_mse(original, reference, edit_region)
            rows.append(
                {
                    "id": sample["id"],
                    "source_dataset": sample["source_dataset"],
                    "target_robot": sample["target_robot"],
                    "input_resized_to_reference": resized,
                    "no_edit_ssim": ssim_rgb(original, reference),
                    "edit_region_fraction": fraction,
                    "edit_region_error_share": float(fraction * edit_error / error)
                    if error
                    else None,
                    "original_removal": float(
                        1.0 - _skin_mask(original)[edit_region].mean()
                    ),
                    "reference_removal": float(
                        1.0 - _skin_mask(reference)[edit_region].mean()
                    ),
                }
            )
        metrics = (
            "no_edit_ssim",
            "edit_region_fraction",
            "edit_region_error_share",
            "original_removal",
            "reference_removal",
        )
        results[track] = {
            "samples": len(rows),
            "complete_pairs_in_preview": release["complete_pairs"],
            "targets": sorted({row["target_robot"] for row in rows}),
            "median": {
                name: median(row[name] for row in rows if row[name] is not None)
                for name in metrics
            },
            "trials": rows,
        }
        print(
            f"{track}: {len(rows)} trials, no-edit median SSIM {results[track]['median']['no_edit_ssim']:.3f}",
            flush=True,
        )
    atomic_report(
        output,
        {
            "scope": "unchanged-input and reference controls on released test-preview pairs",
            "revision": REVISION,
            "tracks": results,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fetch_args = commands.add_parser("fetch")
    fetch_args.add_argument("root", type=Path)
    fetch_args.add_argument("--hub", default="https://huggingface.co")
    fetch_args.add_argument("--count", type=int, default=18)
    score_args = commands.add_parser("score")
    score_args.add_argument("root", type=Path)
    score_args.add_argument("upstream", type=Path)
    score_args.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.command == "fetch":
        if args.count < 1:
            parser.error("Select at least one sample per track")
        fetch(args.root, args.hub.rstrip("/"), args.count)
    else:
        score(args.root, args.upstream.resolve(), args.output)
