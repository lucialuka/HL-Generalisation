"""Calibrate Pick Bucket reset poses from the released front RGB view."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from dexjocox_native import report_json, runtime_imports, training_cells
from dexjocox_pick_bucket import TASK, object_frames
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

OBJECTS = ("boxed_food_0", "bucket")
ANGLES = np.arange(32) * (2 * np.pi / 32)
DIRECTIONS = np.c_[np.cos(ANGLES), np.sin(ANGLES)]


def mesh_outline(model, name):
    body = model.body(name)
    surfaces = []
    for geom in np.flatnonzero(model.geom_bodyid == body.id):
        mesh = model.geom_dataid[geom]
        if mesh < 0:
            continue
        start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
        vertices = model.mesh_vert[start : start + count]
        fitted = Rotation.from_quat(model.geom_quat[geom], scalar_first=True)
        surfaces.append(fitted.apply(vertices) + model.geom_pos[geom])
    points = np.concatenate(surfaces)
    return points[ConvexHull(points).vertices]


def released_geometry(runtime):
    """Read the static front camera and CAD shapes during offline calibration."""
    camera = runtime.contract["cameras"]["front"]
    if camera["body"] != "world":
        raise ValueError("The RGB setup requires the released world-fixed front camera")
    table = runtime.m.body("table")
    surface = runtime.m.geom("table_visual")
    center = table.pos + surface.pos
    return {
        "camera": camera,
        "table_back_x": float(center[0] - surface.size[0]),
        "table_nominal_height": float(
            runtime.e._table_body_z0 + surface.pos[2] + surface.size[2]
        ),
        "objects": [
            {
                "name": name,
                "nominal_pose": np.r_[
                    runtime.m.body(name).pos, runtime.m.body(name).quat
                ].tolist(),
                "body_hull": mesh_outline(runtime.m, name).tolist(),
            }
            for name in OBJECTS
        ],
    }


class FrontCamera:
    def __init__(self, calibration, image_shape):
        self.height, self.width = image_shape[:2]
        spec = calibration["camera"]
        self.origin = np.asarray(spec["position_body_m"], dtype=float)
        self.rotation = Rotation.from_quat(
            spec["quaternion_body_wxyz"], scalar_first=True
        ).as_matrix()
        self.focal = self.height / (
            2 * np.tan(np.deg2rad(spec["vertical_fov_deg"]) / 2)
        )
        self.center = (np.array([self.width, self.height]) - 1) / 2

    def project(self, world):
        local = (world - self.origin) @ self.rotation
        return local[:, :2] * [1.0, -1.0] * (self.focal / -local[:, 2:3]) + self.center

    def back_edge_height(self, rgb, back_x, nominal):
        endpoints = np.array([[back_x, 0, nominal], [back_x, 0, nominal + 0.05]])
        candidates = self.project(endpoints)[:, 1]
        first = max(2, int(np.floor(candidates.min())) - 4)
        last = min(self.height - 3, int(np.ceil(candidates.max())) + 4)
        margin = np.r_[
            np.arange(self.width // 16, self.width // 8),
            np.arange(7 * self.width // 8, 15 * self.width // 16),
        ]
        profile = np.median(rgb[:, margin].mean(axis=2), axis=1)
        row = first + int(np.argmax(np.diff(profile[first : last + 1])))
        rise = float(profile[row + 1] - profile[row])
        if rise < 16:
            raise ValueError(
                "The light tabletop edge is not visible in the reset image"
            )
        level = (
            np.median(profile[row - 2 : row]) + np.median(profile[row + 2 : row + 4])
        ) * 0.5
        v = row + np.clip((level - profile[row]) / rise, 0, 1)
        local = np.array([0.0, (self.center[1] - v) / self.focal, -1.0])
        world = self.rotation @ local
        return float(self.origin[2] + (back_x - self.origin[0]) * world[2] / world[0])


def pixel_support(pixels):
    return np.max(pixels @ DIRECTIONS.T, axis=0)


def image_support(rgb):
    """Measure the red outlines in the two disjoint tabletop placement regions."""
    height, width = rgb.shape[:2]
    red, green, blue = np.moveaxis(rgb.astype(np.int16), 2, 0)
    mask = (red >= 60) & (red - green >= 29) & (red - blue >= 13)
    mask[: height // 4] = False
    mask[5 * height // 8 :] = False
    v, u = np.nonzero(mask)
    groups = (u >= width // 2, u < width // 2)
    outlines = []
    for group, minimum in zip(groups, (24, 180), strict=True):
        if np.count_nonzero(group) < minimum:
            raise ValueError("The front view does not resolve both Pick Bucket objects")
        outlines.append(pixel_support(np.c_[u[group], v[group]]))
    return np.asarray(outlines)


def projected_support(camera, vertices, pose):
    rotation = Rotation.from_quat(pose[3:], scalar_first=True)
    return pixel_support(camera.project(rotation.apply(vertices) + pose[:3]))


class PoseEstimator:
    def __init__(self, calibration):
        self.calibration = calibration
        self.camera = FrontCamera(calibration, calibration["image_shape"])
        self.objects = calibration["objects"]
        self.base = Rotation.from_quat(
            np.array([o["nominal_pose"][3:] for o in self.objects]), scalar_first=True
        )
        self.hulls = [
            self.base[i].apply(o["body_hull"]) for i, o in enumerate(self.objects)
        ]

    def estimate(self, rgb):
        if rgb.shape != tuple(self.calibration["image_shape"]) or rgb.dtype != np.uint8:
            raise ValueError("Expected the released uint8 front RGB frame")
        calibration = self.calibration
        table_height = self.camera.back_edge_height(
            rgb, calibration["table_back_x"], calibration["table_nominal_height"]
        )
        height_shift = np.clip(
            table_height
            - calibration["table_nominal_height"]
            + calibration["height_bias"],
            0,
            0.05,
        )
        observed = image_support(rgb) + np.array(calibration["outline_bias_px"])
        frames = []
        losses = []

        def errors(params, shape, z, support):
            x, y, yaw = params
            points = Rotation.from_rotvec([0, 0, yaw]).apply(shape) + [x, y, z]
            return pixel_support(self.camera.project(points)) - support

        for index, (shape, obj) in enumerate(
            zip(self.hulls, self.objects, strict=True)
        ):
            z = obj["nominal_pose"][2] + height_shift
            center = np.asarray(obj["xy_start"])

            min_bound = np.r_[center - 0.09, -np.deg2rad(15)]
            max_bound = np.r_[center + 0.09, np.deg2rad(15)]
            starts = (0.0, -0.15, 0.15) if index == 0 else (0.0,)
            result = min(
                (
                    least_squares(
                        errors,
                        np.r_[center, yaw],
                        args=(shape, z, observed[index]),
                        bounds=(min_bound, max_bound),
                        x_scale=[0.04, 0.04, 0.15],
                        loss="soft_l1",
                        f_scale=0.55,
                        max_nfev=22,
                    )
                    for yaw in starts
                ),
                key=lambda value: value.cost,
            )
            x, y, yaw = result.x
            orientation = Rotation.from_rotvec([0, 0, yaw]) * self.base[index]
            frames.append(np.r_[x, y, z, orientation.as_quat(scalar_first=True)])
            losses.append(float(np.sqrt(np.mean(result.fun**2))))
        return np.array(frames), losses


def capture(upstream, dataset, output):
    runtime_imports(upstream, render=True)
    from runtime import Runtime

    cells = training_cells(dataset / "bundle", [TASK])
    images, poses, episodes = [], [], []
    common = None
    for (_, hand), rows in cells.items():
        runtime = Runtime(TASK, hand, rows[0]["seed"], "arm40_v1", render=True)
        try:
            geometry = released_geometry(runtime)
            if common is None:
                common = geometry
            elif geometry != common:
                raise ValueError(
                    f"The shared Pick Bucket calibration differs for {hand}"
                )
            for row in rows:
                runtime.e.reset(seed=row["seed"])
                images.append(runtime.observation()["base"])
                poses.append(object_frames(runtime))
                episodes.append(
                    {
                        key: row[key]
                        for key in ("hand", "scene_id", "seed", "tensor_sha256")
                    }
                )
            print(f"Captured {len(rows)} training resets for {hand}", flush=True)
        finally:
            runtime.close()
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "training-rgb.npz", images=images, poses=poses)
    report_json(
        output / "training-rgb.json", {"geometry": common, "episodes": episodes}
    )


def calibrate(capture_dir, output):
    images_path = capture_dir / "training-rgb.npz"
    archive = json.loads((capture_dir / "training-rgb.json").read_bytes())
    with np.load(images_path, allow_pickle=False) as values:
        images, poses = values["images"], values["poses"]
    calibration = archive["geometry"]
    calibration["image_shape"] = list(images.shape[1:])
    camera = FrontCamera(calibration, calibration["image_shape"])
    metadata = archive["episodes"]
    # Odd source scenes remain unused when fitting a systematic contour offset.
    fit_set = [
        i
        for i, row in enumerate(metadata)
        if int(row["scene_id"].rsplit("_", 1)[1]) % 2 == 0
    ]
    calib_z = calibration["table_nominal_height"]
    differences = []
    biases = []
    for i in fit_set:
        image, anchors = images[i], poses[i]
        truth_height = (
            anchors[0, 2] - calibration["objects"][0]["nominal_pose"][2] + calib_z
        )
        detected_height = camera.back_edge_height(
            image, calibration["table_back_x"], calib_z
        )
        differences.append(truth_height - detected_height)
        supports = np.array(
            [
                projected_support(camera, obj["body_hull"], pose)
                for obj, pose in zip(calibration["objects"], anchors, strict=True)
            ]
        )
        biases.append(supports - image_support(image))
    calibration["height_bias"] = float(np.median(differences))
    calibration["outline_bias_px"] = np.median(biases, axis=0).tolist()
    for index, obj in enumerate(calibration["objects"]):
        obj["xy_start"] = np.median(poses[fit_set, index, :2], axis=0).tolist()
    with images_path.open("rb") as stream:
        calibration["training_snapshot_sha256"] = hashlib.file_digest(
            stream, "sha256"
        ).hexdigest()
    calibration["fitted_sources"] = [metadata[i] for i in fit_set]
    report_json(output, calibration)
    estimator = PoseEstimator(calibration)
    records = []
    for i, row in enumerate(metadata):
        start = time.perf_counter_ns()
        estimate, residual = estimator.estimate(images[i])
        elapsed = (time.perf_counter_ns() - start) / 1e6
        difference = (
            Rotation.from_quat(estimate[:, 3:], scalar_first=True)
            * Rotation.from_quat(poses[i, :, 3:], scalar_first=True).inv()
        )
        records.append(
            {
                **row,
                "fitted": i in fit_set,
                "translation_error_mm": (
                    1000 * np.linalg.norm(estimate[:, :3] - poses[i, :, :3], axis=1)
                ).tolist(),
                "rotation_error_deg": np.rad2deg(difference.magnitude()).tolist(),
                "pose_inference_ms": elapsed,
                "outline_residual_px": residual,
            }
        )
    report_json(
        output.with_suffix(".poses.json"), {"objects": OBJECTS, "episodes": records}
    )
    print(
        f"Calibrated on {len(fit_set)} released training resets and checked {len(records) - len(fit_set)} remaining resets",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="stage", required=True)
    cache = commands.add_parser("capture")
    cache.add_argument("upstream", type=Path)
    cache.add_argument("dataset", type=Path)
    cache.add_argument("output", type=Path)
    fit = commands.add_parser("fit")
    fit.add_argument("capture", type=Path)
    fit.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.stage == "capture":
        capture(args.upstream.resolve(), args.dataset.resolve(), args.output)
    else:
        calibrate(args.capture, args.output)


if __name__ == "__main__":
    main()
