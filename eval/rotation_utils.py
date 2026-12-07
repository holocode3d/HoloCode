"""Rotation conversion utilities shared by eval scripts."""
import ast
import math
import re

import numpy as np
import torch


def euler_to_quat(euler):
    """Convert Euler angles (XYZ order, radians) to quaternion (w, x, y, z)."""
    roll, pitch, yaw = euler
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)

    w = cr * cp * cy + sr * sp * sy
    x = sr * cp * cy - cr * sp * sy
    y = cr * sp * cy + sr * cp * sy
    z = cr * cp * sy - sr * sp * cy
    return (w, x, y, z)


def rot6d_to_quat(rot6d):
    """
    Convert 6D continuous representation to quaternion (w, x, y, z).
    Uses Gram-Schmidt orthogonalization to recover rotation matrix.
    """
    # rot6d = (r00, r10, r20, r01, r11, r21) - first two columns of rotation matrix
    a1 = np.array([rot6d[0], rot6d[1], rot6d[2]])
    a2 = np.array([rot6d[3], rot6d[4], rot6d[5]])

    # Gram-Schmidt orthogonalization
    b1 = a1 / (np.linalg.norm(a1) + 1e-8)
    b2 = a2 - np.dot(b1, a2) * b1
    b2 = b2 / (np.linalg.norm(b2) + 1e-8)
    b3 = np.cross(b1, b2)

    # Construct rotation matrix (column-major)
    R = np.column_stack([b1, b2, b3])

    return mat3_to_quat(R)


def axis_angle_to_quat(axis_angle):
    """
    Convert compact axis-angle representation (axis × angle, 3 values) to quaternion (w, x, y, z).
    """
    ax, ay, az = axis_angle
    angle = math.sqrt(ax * ax + ay * ay + az * az)

    if angle < 1e-8:
        return (1.0, 0.0, 0.0, 0.0)

    axis_x = ax / angle
    axis_y = ay / angle
    axis_z = az / angle

    half_angle = angle / 2.0
    sin_half = math.sin(half_angle)
    cos_half = math.cos(half_angle)

    return (cos_half, axis_x * sin_half, axis_y * sin_half, axis_z * sin_half)


def mat3_to_quat(R):
    """
    Convert 3x3 rotation matrix to quaternion (w, x, y, z).
    Uses Shepperd's method for numerical stability.
    """
    trace = R[0, 0] + R[1, 1] + R[2, 2]

    if trace > 0:
        s = 0.5 / math.sqrt(trace + 1.0)
        w = 0.25 / s
        x = (R[2, 1] - R[1, 2]) * s
        y = (R[0, 2] - R[2, 0]) * s
        z = (R[1, 0] - R[0, 1]) * s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = 2.0 * math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s

    return (w, x, y, z)


def _to_float_seq(val):
    """
    Convert rotation input to flat tuple of floats.
    Supports list/tuple/np.ndarray/torch.Tensor and one-level nested wrappers.
    """
    if isinstance(val, str):
        text = val.strip()
        if not text:
            raise ValueError("empty string cannot be parsed as rotation")
        try:
            parsed = ast.literal_eval(text)
        except Exception:
            parsed = None
        if parsed is not None and parsed is not val:
            return _to_float_seq(parsed)
        nums = re.findall(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?", text)
        if nums:
            return tuple(float(x) for x in nums)
        return (float(text),)
    if isinstance(val, torch.Tensor):
        return tuple(float(v) for v in val.detach().cpu().reshape(-1).tolist())
    if isinstance(val, np.ndarray):
        return tuple(float(v) for v in np.asarray(val).reshape(-1).tolist())
    if isinstance(val, (list, tuple)):
        if len(val) == 1 and isinstance(val[0], (list, tuple, np.ndarray, torch.Tensor)):
            return _to_float_seq(val[0])
        return tuple(float(v) for v in val)
    return (float(val),)


def _normalize_quat_tuple(quat):
    norm = math.sqrt(sum(v * v for v in quat))
    if norm < 1e-8:
        return (1.0, 0.0, 0.0, 0.0)
    return tuple(v / norm for v in quat)


def _infer_rot_mode_by_dim(rot_dim, preferred_mode=None):
    if rot_dim == 4:
        return "quat"
    if rot_dim == 6:
        return "rot6d"
    if rot_dim == 3:
        if preferred_mode in ("euler", "axis_angle"):
            return preferred_mode
        return "axis_angle"
    raise ValueError(
        f"Unsupported rotation length={rot_dim}. Expected one of 3(axis_angle/euler), 4(quat), 6(rot6d)."
    )


def convert_to_quat(rot, rot_mode):
    """Convert rotation from specified mode to quaternion (w, x, y, z)."""
    seq = _to_float_seq(rot)
    dim = len(seq)
    mode = rot_mode

    expected_dim = {"quat": 4, "euler": 3, "rot6d": 6, "axis_angle": 3}
    if mode not in expected_dim:
        raise ValueError(f"Unknown rot_mode: {rot_mode}")

    if dim != expected_dim[mode]:
        mode = _infer_rot_mode_by_dim(dim, preferred_mode=mode)

    if mode == "quat":
        return _normalize_quat_tuple(seq)
    elif mode == "euler":
        return _normalize_quat_tuple(euler_to_quat(seq))
    elif mode == "rot6d":
        return _normalize_quat_tuple(rot6d_to_quat(seq))
    elif mode == "axis_angle":
        return _normalize_quat_tuple(axis_angle_to_quat(seq))
    raise ValueError(f"Unknown rot_mode: {mode}")
