"""The plant wrapper must agree with the engine it wraps."""

import mujoco
import numpy as np
import pytest

from hl_lab.dex.kinematics import damped_pseudoinverse, resolve
from hl_lab.dex.plant import DIGIT_JOINTS, HandPlant
from hl_lab.dex.verify import run_all


@pytest.fixture(scope="module")
def plant():
    handle = HandPlant(seed=0)
    yield handle
    handle.close()


def test_palm_frame_is_right_handed_and_orthonormal(plant):
    plant.reset(0)
    frame = plant.palm_frame()
    rotation = frame.rotation
    assert np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-12)
    assert np.isclose(np.linalg.det(rotation), 1.0, atol=1e-12)
    assert np.allclose(np.cross(frame.tangent_1, frame.tangent_2), frame.normal, atol=1e-12)


def test_palm_normal_is_close_to_world_up_at_reset(plant):
    plant.reset(0)
    assert plant.palm_frame().normal[2] > 0.99


def test_fingertip_jacobian_matches_finite_differences(plant):
    plant.reset(0)
    for _ in range(200):
        plant.step()
    model, data = plant.model, plant.data
    for digit in DIGIT_JOINTS:
        analytic = plant.tip_jacobian(digit)
        base = data.qpos.copy()
        numeric = np.zeros_like(analytic)
        step = 1e-7
        for column, address in enumerate(plant.digit_qpos[digit]):
            data.qpos[:] = base
            data.qpos[address] += step
            mujoco.mj_kinematics(model, data)
            mujoco.mj_comPos(model, data)
            forward = plant.tip_position(digit)
            data.qpos[:] = base
            data.qpos[address] -= step
            mujoco.mj_kinematics(model, data)
            mujoco.mj_comPos(model, data)
            backward = plant.tip_position(digit)
            numeric[:, column] = (forward - backward) / (2 * step)
        data.qpos[:] = base
        mujoco.mj_forward(model, data)
        assert np.max(np.abs(analytic - numeric)) < 1e-6, digit


def test_position_servo_law_matches_the_documented_form(plant):
    """Torque must equal gain times the difference between target and angle."""
    plant.reset(0)
    model, data = plant.model, plant.data
    for _ in range(50):
        plant.step()
    # mj_step leaves actuator_force at the value computed for the preceding
    # state, so the derived quantities must be refreshed before comparing.
    mujoco.mj_forward(model, data)
    gains = plant.position_gain
    for actuator in range(model.nu):
        joint = model.actuator_trnid[actuator, 0]
        angle = data.qpos[model.jnt_qposadr[joint]]
        expected = gains[actuator] * (data.ctrl[actuator] - angle)
        assert data.actuator_force[actuator] == pytest.approx(expected, abs=1e-9)


def test_inverse_kinematics_reaches_a_reachable_target(plant):
    plant.reset(0)
    model, data = plant.model, plant.data
    for name, value in (("OBJTx", 0.6), ("OBJTy", 0.6), ("OBJTz", 0.6)):
        data.qpos[model.joint(name).qposadr[0]] = value
    mujoco.mj_forward(model, data)
    target = np.array([0.035, 0.045, 0.012])
    for _ in range(80):
        result = resolve(plant, "ff", target)
        data.qpos[plant.digit_qpos["ff"]] = result.targets
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
    assert np.linalg.norm(plant.tip_position("ff") - target) < 5e-4


def test_damped_pseudoinverse_is_stable_at_a_singularity():
    jacobian = np.array([[1.0, 1.0], [0.0, 0.0], [0.0, 0.0]])
    inverse = damped_pseudoinverse(jacobian, damping=0.05)
    assert np.all(np.isfinite(inverse))
    assert np.linalg.norm(inverse) < 1e3


def test_physics_engine_passes_every_analytic_check():
    report = run_all()
    failures = [check.name for check in report.checks if not check.passed]
    assert not failures, failures
