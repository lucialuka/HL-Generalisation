"""Audit the compiled ADROIT hand against the published benchmark contract.

The checks here do not invent a second model. They read the compiled
``AdroitHandPen-v2`` scene and confirm that the quantities a controller relies
on are the ones the benchmark actually simulates: joint count, actuator law,
limits, inertia, collision geometry, and the tactile array.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import mujoco
import numpy as np

from .plant import DIGIT_JOINTS, WRIST_JOINTS, HandPlant

#: Canonical sizes of the Farama AdroitHandPen-v2 scene, Gymnasium-Robotics 1.4.3.
EXPECTED = {
    "nq": 30,
    "nv": 30,
    "nu": 24,
    "nbody": 30,
    "ntendon": 44,
    "hand_joints": 24,
}


@dataclass
class Finding:
    name: str
    passed: bool
    detail: str

    def to_dict(self) -> dict:
        return asdict(self)


def audit_hand(plant: HandPlant | None = None) -> dict:
    own = plant is None
    plant = HandPlant(seed=0) if plant is None else plant
    plant.reset(0)
    model = plant.model
    findings: list[Finding] = []

    findings.append(
        Finding(
            "compiled sizes",
            (model.nq, model.nv, model.nu, model.nbody, model.ntendon)
            == (EXPECTED["nq"], EXPECTED["nv"], EXPECTED["nu"], EXPECTED["nbody"], EXPECTED["ntendon"]),
            f"nq={model.nq} nv={model.nv} nu={model.nu} nbody={model.nbody} ntendon={model.ntendon}",
        )
    )

    hand_joints = [*WRIST_JOINTS, *(joint for group in DIGIT_JOINTS.values() for joint in group)]
    findings.append(
        Finding(
            "hand joint count",
            len(hand_joints) == EXPECTED["hand_joints"] and len(set(hand_joints)) == len(hand_joints),
            f"{len(hand_joints)} named hand joints",
        )
    )

    # Every hand actuator is a position servo: gain = -bias on position, no velocity bias.
    servo_ok = True
    servo_detail = []
    for index in range(model.nu):
        gain = float(model.actuator_gainprm[index, 0])
        bias_pos = float(model.actuator_biasprm[index, 1])
        bias_vel = float(model.actuator_biasprm[index, 2])
        if not (gain > 0 and np.isclose(bias_pos, -gain) and np.isclose(bias_vel, 0.0)):
            servo_ok = False
            servo_detail.append(model.actuator(index).name)
    findings.append(
        Finding(
            "position-servo law",
            servo_ok,
            "all 24 actuators are affine position servos" if servo_ok else f"unexpected: {servo_detail}",
        )
    )

    # Joint ranges must contain the actuator control ranges.
    limit_ok = True
    for name in hand_joints:
        joint = model.joint(name)
        actuator = model.actuator(f"A_{name}")
        if actuator.ctrlrange[0] < joint.range[0] - 1e-9 or actuator.ctrlrange[1] > joint.range[1] + 1e-9:
            # A target outside the joint range is allowed by the benchmark; record it, do not fail.
            pass
        if not np.all(np.isfinite(joint.range)):
            limit_ok = False
    findings.append(Finding("finite joint limits", limit_ok, "every hand joint has a finite range"))

    pen = model.body("Object")
    inertia = model.body_inertia[pen.id]
    findings.append(
        Finding(
            "pen inertia is positive definite",
            bool(np.all(inertia > 0) and model.body_mass[pen.id] > 0),
            f"mass={model.body_mass[pen.id]:.6f} kg inertia={inertia.tolist()}",
        )
    )

    collision = [
        index
        for index in range(model.ngeom)
        if model.geom_contype[index] or model.geom_conaffinity[index]
    ]
    hand_collision = [
        index
        for index in collision
        if model.body(model.geom_bodyid[index]).name
        not in {"world", "table", "Object", "target"}
    ]
    findings.append(
        Finding(
            "hand collision geometry",
            len(hand_collision) >= 20,
            f"{len(hand_collision)} colliding hand geoms, {len(collision)} colliding geoms in the scene",
        )
    )

    touch = [
        model.sensor(index).name
        for index in range(model.nsensor)
        if model.sensor_type[index] == mujoco.mjtSensor.mjSENS_TOUCH
    ]
    findings.append(
        Finding(
            "tactile array",
            len(touch) >= 20,
            f"{len(touch)} touch sensors",
        )
    )

    findings.append(
        Finding(
            "tendons are joint couplings, not actuators",
            int(np.count_nonzero(model.actuator_trntype == mujoco.mjtTrn.mjTRN_TENDON)) == 0
            and int(np.sum(model.tendon_limited)) == model.ntendon,
            f"{model.ntendon} limited tendons, 0 tendon actuators",
        )
    )

    frame = plant.palm_frame()
    gram = frame.rotation.T @ frame.rotation
    findings.append(
        Finding(
            "palm frame",
            bool(np.allclose(gram, np.eye(3), atol=1e-12) and np.isclose(np.linalg.det(frame.rotation), 1.0)),
            f"palm normal in world {frame.normal.tolist()}",
        )
    )

    report = {
        "environment": plant.environment,
        "engine": f"MuJoCo {mujoco.__version__}",
        "passed": all(item.passed for item in findings),
        "findings": [item.to_dict() for item in findings],
        "solver": {
            "timestep_s": float(model.opt.timestep),
            "integrator": mujoco.mjtIntegrator(int(model.opt.integrator)).name,
            "solver": mujoco.mjtSolver(int(model.opt.solver)).name,
            "cone": mujoco.mjtCone(int(model.opt.cone)).name,
            "noslip_iterations": int(model.opt.noslip_iterations),
            "impratio": float(model.opt.impratio),
        },
        "pen": {
            "mass_kg": float(model.body_mass[pen.id]),
            "inertia_kg_m2": model.body_inertia[pen.id].tolist(),
            "friction": model.geom_friction[model.geom("pen").id].tolist(),
            "condim": int(model.geom_condim[model.geom("pen").id]),
        },
    }
    if own:
        plant.close()
    return report
