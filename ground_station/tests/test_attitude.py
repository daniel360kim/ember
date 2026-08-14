"""Pure attitude math used by charts and the 3D orientation view. No Qt."""

import math

import numpy as np
import pytest

from ember_gs.core.attitude import quat_to_euler_deg, quat_to_matrix4

R2 = math.sqrt(0.5)  # sin/cos of 45 deg — half-angle of a 90 deg rotation


def test_identity():
    assert np.allclose(quat_to_matrix4(1, 0, 0, 0), np.eye(4))
    assert quat_to_euler_deg(1, 0, 0, 0) == (0.0, 0.0, 0.0)


def test_zero_quat_maps_to_identity():
    assert np.allclose(quat_to_matrix4(0, 0, 0, 0), np.eye(4))


@pytest.mark.parametrize("quat,axis,vec_in,vec_out", [
    # 90 deg about Z maps +X to +Y
    ((R2, 0, 0, R2), "z", (1, 0, 0), (0, 1, 0)),
    # 90 deg about X maps +Y to +Z
    ((R2, R2, 0, 0), "x", (0, 1, 0), (0, 0, 1)),
    # 90 deg about Y maps +Z to +X
    ((R2, 0, R2, 0), "y", (0, 0, 1), (1, 0, 0)),
    # 180 deg about X maps +Z to -Z
    ((0, 1, 0, 0), "x", (0, 0, 1), (0, 0, -1)),
])
def test_known_rotations(quat, axis, vec_in, vec_out):
    mat = quat_to_matrix4(*quat)
    rotated = mat @ np.array([*vec_in, 1.0])
    assert np.allclose(rotated[:3], vec_out, atol=1e-12), axis


def test_matrix_is_rotation():
    mat = quat_to_matrix4(0.9, 0.1, -0.2, 0.3)  # unnormalized on purpose
    r = mat[:3, :3]
    assert np.allclose(r @ r.T, np.eye(3), atol=1e-12)
    assert np.isclose(np.linalg.det(r), 1.0)
    assert np.allclose(mat[3], [0, 0, 0, 1])
    assert np.allclose(mat[:3, 3], 0)


def test_matrix_matches_euler():
    # A rotation of +30 deg pitch: matrix maps body +Z the same way as the
    # ZYX euler decomposition says it should.
    half = math.radians(30) / 2
    quat = (math.cos(half), 0.0, math.sin(half), 0.0)
    roll, pitch, yaw = quat_to_euler_deg(*quat)
    assert roll == pytest.approx(0.0, abs=1e-9)
    assert pitch == pytest.approx(30.0)
    assert yaw == pytest.approx(0.0, abs=1e-9)
    mat = quat_to_matrix4(*quat)
    z_body = mat @ np.array([0, 0, 1, 1.0])
    assert z_body[0] == pytest.approx(math.sin(math.radians(30)))
    assert z_body[2] == pytest.approx(math.cos(math.radians(30)))
