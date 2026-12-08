"""3D geometry, scale sanitization, and rotation helpers for GRPO rewards."""
import math
import os
from typing import Optional, Tuple

import numpy as np
import torch

from eval.rotation_utils import (
    _infer_rot_mode_by_dim,
    _normalize_quat_tuple,
    _to_float_seq,
    axis_angle_to_quat,
    convert_to_quat,
    euler_to_quat,
    mat3_to_quat,
    rot6d_to_quat,
)

# Rotation format: 'auto' infers it from the length (4=quat, 3=axis_angle, 6=rot6d).
# Note: euler and axis_angle are both 3-D; 'auto' cannot tell them apart, so set
# ROT_MODE explicitly for euler.
ROT_MODE = os.environ.get("ROT_MODE", "auto")
DEFAULT_SCALE_CLIP_MIN = 1e-4
DEFAULT_SCALE_CLIP_MAX = 10.0


def _import_pytorch3d():
    from pytorch3d.ops import box3d_overlap
    from pytorch3d.transforms import quaternion_to_matrix

    return box3d_overlap, quaternion_to_matrix


def _to_scale_seq(val) -> Tuple[float, ...]:
    """Convert scale input to a numeric tuple; treat missing entries as unit scale."""
    if val is None:
        return (1.0,)
    if isinstance(val, torch.Tensor):
        return _to_scale_seq(val.detach().cpu().reshape(-1).tolist())
    if isinstance(val, np.ndarray):
        return _to_scale_seq(np.asarray(val).reshape(-1).tolist())
    if isinstance(val, str):
        return _to_scale_seq(_to_float_seq(val))
    if isinstance(val, (list, tuple)):
        if len(val) == 1 and isinstance(val[0], (list, tuple, np.ndarray, torch.Tensor)):
            return _to_scale_seq(val[0])
        seq = tuple(1.0 if x is None else float(x) for x in val)
        return seq if seq else (1.0,)
    return (float(val),)


def _sanitize_scale_seq(
    seq: Tuple[float, ...],
    *,
    scale_min: Optional[float] = DEFAULT_SCALE_CLIP_MIN,
    scale_max: Optional[float] = DEFAULT_SCALE_CLIP_MAX,
) -> Tuple[float, ...]:
    out = []
    for val in seq:
        cur = float(val)
        if not math.isfinite(cur):
            cur = 1.0
        if scale_min is not None:
            cur = max(float(scale_min), cur)
        if scale_max is not None:
            cur = min(float(scale_max), cur)
        out.append(cur)
    return tuple(out) if out else (1.0,)


def _broadcast_seq(seq: Tuple[float, ...], target_len: int) -> Tuple[float, ...]:
    if len(seq) == target_len:
        return seq
    if len(seq) == 1:
        return seq * target_len
    if len(seq) > target_len:
        return seq[:target_len]
    return seq + (seq[-1],) * (target_len - len(seq))


def _align_scale_pair(
    gt_scale,
    pred_scale,
    *,
    scale_min: Optional[float] = DEFAULT_SCALE_CLIP_MIN,
    scale_max: Optional[float] = DEFAULT_SCALE_CLIP_MAX,
) -> Tuple[Tuple[float, ...], Tuple[float, ...]]:
    gt_seq = _sanitize_scale_seq(_to_scale_seq(gt_scale), scale_min=scale_min, scale_max=scale_max)
    pred_seq = _sanitize_scale_seq(_to_scale_seq(pred_scale), scale_min=scale_min, scale_max=scale_max)
    target_len = max(len(gt_seq), len(pred_seq))
    return _broadcast_seq(gt_seq, target_len), _broadcast_seq(pred_seq, target_len)


def _detect_rot_mode(rot) -> str:
    """Infer the rotation mode from its length (4=quat, 3=axis_angle, 6=rot6d)."""
    if ROT_MODE != "auto":
        return ROT_MODE
    seq = _to_float_seq(rot)
    return _infer_rot_mode_by_dim(len(seq))


class GeometryUtils:
    """3D geometry helpers (all rotations as quaternions)."""

    @staticmethod
    def get_bbox_corners(loc, rot_quat, scale) -> torch.Tensor:
        """Convert (loc, rot_quat, scale) to OBB corners for IoU calculation.
        rot_quat must be a quaternion (w, x, y, z).
        """
        _, quaternion_to_matrix = _import_pytorch3d()

        loc = torch.tensor(loc, dtype=torch.float32)
        scale = torch.tensor(_to_scale_seq(scale), dtype=torch.float32)

        # Prevent scale from being too small to avoid NaN
        scale = torch.clamp(scale, min=1e-4)
        rot = torch.tensor(rot_quat, dtype=torch.float32)

        # Standard unit cube corners
        unit_corners = torch.tensor([
            [-0.5, -0.5, -0.5], [ 0.5, -0.5, -0.5], [ 0.5,  0.5, -0.5], [-0.5,  0.5, -0.5],
            [-0.5, -0.5,  0.5], [ 0.5, -0.5,  0.5], [ 0.5,  0.5,  0.5], [-0.5,  0.5,  0.5],
        ], dtype=torch.float32)

        if scale.numel() == 1:
            corners = unit_corners * scale
        else:
            corners = unit_corners * scale.view(1, 3)

        R = quaternion_to_matrix(rot)
        corners = corners @ R.T
        corners = corners + loc.view(1, 3)
        return corners.unsqueeze(0)

    @staticmethod
    def compute_iou(gt_tuple: Tuple, pred_tuple: Tuple) -> float:
        """IoU of two 3D boxes (rotations must already be quaternions)."""
        box3d_overlap, _ = _import_pytorch3d()
        _, gloc, grot, gscale, _ = gt_tuple
        _, ploc, prot, pscale, _ = pred_tuple
        box_gt = GeometryUtils.get_bbox_corners(gloc, grot, gscale)
        box_pred = GeometryUtils.get_bbox_corners(ploc, prot, pscale)
        _, iou = box3d_overlap(box_gt, box_pred)
        iou = iou.item()
        # Huge coordinates overflow float32 and can yield NaN; a NaN reward
        # would poison the group advantages, so score such boxes as 0.
        return iou if math.isfinite(iou) else 0.0

    @staticmethod
    def l2(a, b) -> float:
        """L2 distance; raises ValueError if the lengths differ (e.g. a 2-D loc)."""
        return math.sqrt(sum((float(x) - float(y)) ** 2 for x, y in zip(a, b, strict=True)))

    @staticmethod
    def to_seq(val) -> Tuple:
        """Convert to a float tuple."""
        return _to_float_seq(val)

    @staticmethod
    def normalize_quat(q) -> Tuple:
        """Normalize a quaternion."""
        return _normalize_quat_tuple(GeometryUtils.to_seq(q))

    @staticmethod
    def quat_angle_deg(q1, q2) -> float:
        """Angle between two quaternions in degrees."""
        qa = GeometryUtils.normalize_quat(q1)
        qb = GeometryUtils.normalize_quat(q2)
        dot = sum(a * b for a, b in zip(qa, qb))
        dot = max(-1.0, min(1.0, dot))
        return math.degrees(2 * math.acos(abs(dot)))

    @staticmethod
    def quat_angle_from_identity(q) -> float:
        """Angle of a quaternion relative to identity, in degrees."""
        identity = (1.0, 0.0, 0.0, 0.0)
        return GeometryUtils.quat_angle_deg(q, identity)
