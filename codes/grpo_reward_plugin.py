"""
GRPO reward plugin for 3D scene layout generation (ms-swift >= 3.11).

Each completion is a list of ``create(name, loc, rot, scale, ...)`` calls; it
is parsed and compared object-by-object (matched by ``name``) with the ground
truth to produce per-sample rewards. Registered reward names:
``iou_3d``, ``rse_3d``, ``aoe_3d``, ``raoe_3d``, ``rate_3d``, ``acc25_3d``,
``acc50_3d``, ``format_3d``, ``combined_3d``.

Usage:
    swift rlhf --rlhf_type grpo \
        --external_plugins codes/grpo_reward_plugin.py \
        --reward_funcs iou_3d acc25_3d acc50_3d format_3d \
        ...

See ``scripts/train_arranger_grpo.sh``.
Set ``ROT_MODE`` (auto/quat/axis_angle/euler/rot6d) to force a rotation format.
"""

import os
import ast
import re
import math
import warnings
from typing import List, Dict, Tuple, Optional
import numpy as np
import torch
from pytorch3d.ops import box3d_overlap
from pytorch3d.transforms import quaternion_to_matrix

try:
    # ms-swift >= 4.0 moves reward registries from `swift.plugin` to `swift.rewards`.
    from swift.rewards import ORM, orms
except ImportError:
    try:
        # ms-swift < 4.0
        from swift.plugin import ORM, orms
    except ImportError as exc:
        raise ImportError(
            "Cannot import ms-swift reward registry. "
            "For ms-swift >= 4.0 use `swift.rewards`; for older releases use `swift.plugin`."
        ) from exc

# Rotation format: 'auto' infers it from the length (4=quat, 3=axis_angle, 6=rot6d).
# Note: euler and axis_angle are both 3-D; 'auto' cannot tell them apart, so set
# ROT_MODE explicitly for euler.
ROT_MODE = os.environ.get('ROT_MODE', 'auto')
DEFAULT_SCALE_CLIP_MIN = 1e-4
DEFAULT_SCALE_CLIP_MAX = 10.0
CREATE_CALL_CANDIDATE_RE = re.compile(r"\bcreate\w*\s*\(", re.IGNORECASE)


# =============================================================================
# 1. Rotation conversion (identical to eval_metrics.py)
# =============================================================================

def _to_float_seq(val) -> Tuple[float, ...]:
    """Convert rotation-like inputs to a flat float tuple."""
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


def _normalize_quat_tuple(quat: Tuple[float, ...]) -> Tuple[float, float, float, float]:
    norm = math.sqrt(sum(v * v for v in quat))
    if norm < 1e-8:
        return (1.0, 0.0, 0.0, 0.0)
    return tuple(v / norm for v in quat)


def _infer_rot_mode_by_dim(rot_dim: int, preferred_mode: Optional[str] = None) -> str:
    if rot_dim == 4:
        return 'quat'
    if rot_dim == 6:
        return 'rot6d'
    if rot_dim == 3:
        if preferred_mode in ('euler', 'axis_angle'):
            return preferred_mode
        return 'axis_angle'
    raise ValueError(
        f"Unsupported rotation length={rot_dim}. Expected 3(axis_angle/euler), 4(quat), or 6(rot6d)."
    )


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
    if ROT_MODE != 'auto':
        return ROT_MODE
    seq = _to_float_seq(rot)
    return _infer_rot_mode_by_dim(len(seq))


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


def mat3_to_quat(R):
    """Convert 3x3 rotation matrix to quaternion (w, x, y, z). Shepperd's method."""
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


def rot6d_to_quat(rot6d):
    """Convert 6D continuous representation to quaternion (w, x, y, z)."""
    a1 = np.array([rot6d[0], rot6d[1], rot6d[2]])
    a2 = np.array([rot6d[3], rot6d[4], rot6d[5]])

    b1 = a1 / (np.linalg.norm(a1) + 1e-8)
    b2 = a2 - np.dot(b1, a2) * b1
    b2 = b2 / (np.linalg.norm(b2) + 1e-8)
    b3 = np.cross(b1, b2)

    R = np.column_stack([b1, b2, b3])
    return mat3_to_quat(R)


def axis_angle_to_quat(axis_angle):
    """Convert compact axis-angle (3 values) to quaternion (w, x, y, z)."""
    ax, ay, az = axis_angle
    angle = math.sqrt(ax * ax + ay * ay + az * az)
    if angle < 1e-8:
        return (1.0, 0.0, 0.0, 0.0)
    axis_x, axis_y, axis_z = ax / angle, ay / angle, az / angle
    half_angle = angle / 2.0
    sin_half = math.sin(half_angle)
    cos_half = math.cos(half_angle)
    return (cos_half, axis_x * sin_half, axis_y * sin_half, axis_z * sin_half)


def convert_to_quat(rot, rot_mode):
    """Convert rotation from specified mode to quaternion (w, x, y, z)."""
    seq = _to_float_seq(rot)
    dim = len(seq)
    expected_dim = {'quat': 4, 'euler': 3, 'rot6d': 6, 'axis_angle': 3}
    if rot_mode not in expected_dim:
        raise ValueError(f"Unknown rot_mode: {rot_mode}")
    mode = rot_mode
    if dim != expected_dim[mode]:
        mode = _infer_rot_mode_by_dim(dim, preferred_mode=mode)
    if mode == 'quat':
        return _normalize_quat_tuple(seq)
    if mode == 'euler':
        return _normalize_quat_tuple(euler_to_quat(seq))
    if mode == 'rot6d':
        return _normalize_quat_tuple(rot6d_to_quat(seq))
    if mode == 'axis_angle':
        return _normalize_quat_tuple(axis_angle_to_quat(seq))
    raise ValueError(f"Unknown rot_mode: {mode}")


# =============================================================================
# 2. Geometry utilities (all rotations as quaternions)
# =============================================================================

class GeometryUtils:
    """3D geometry helpers."""

    @staticmethod
    def get_bbox_corners(loc, rot_quat, scale) -> torch.Tensor:
        """Convert (loc, rot_quat, scale) to OBB corners for IoU calculation.
        rot_quat must be a quaternion (w, x, y, z).
        """
        loc = torch.tensor(loc, dtype=torch.float32)
        scale = torch.tensor(_to_scale_seq(scale), dtype=torch.float32)

        # Prevent scale from being too small to avoid NaN
        scale = torch.clamp(scale, min=1e-4)
        rot = torch.tensor(rot_quat, dtype=torch.float32)

        # Standard unit cube corners
        _corners = torch.tensor([
            [-0.5, -0.5, -0.5], [ 0.5, -0.5, -0.5], [ 0.5,  0.5, -0.5], [-0.5,  0.5, -0.5],
            [-0.5, -0.5,  0.5], [ 0.5, -0.5,  0.5], [ 0.5,  0.5,  0.5], [-0.5,  0.5,  0.5]
        ], dtype=torch.float32)

        if scale.numel() == 1:
            corners = _corners * scale
        else:
            corners = _corners * scale.view(1, 3)

        R = quaternion_to_matrix(rot)
        corners = corners @ R.T
        corners = corners + loc.view(1, 3)
        return corners.unsqueeze(0)

    @staticmethod
    def compute_iou(gt_tuple: Tuple, pred_tuple: Tuple) -> float:
        """IoU of two 3D boxes (rotations must already be quaternions)."""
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


# =============================================================================
# 3. Parser
# =============================================================================

def _resolve_match_key(name, obj_name=None):
    """Match objects by `name` only."""
    if isinstance(name, str):
        return name.strip()
    return name


def _create_eval(name, loc=(0, 0, 0), rot=(0, 0, 0), scale=None, obj_name=None, des=None, eval=True):
    """Stand-in for create() used when parsing generated code."""
    return {
        "match_key": _resolve_match_key(name, obj_name=obj_name),
        "item": (name, loc, rot, scale, des),
    }


def parse_output(text: str) -> Dict[str, Tuple]:
    """
    Parse a model output string and collect all create() calls.

    Returns:
        Dict[str, Tuple]: {match_key: (name, loc, rot, scale, des)}
    """
    if text is None:
        return {}
    if not isinstance(text, str):
        text = str(text)
    if not text.strip():
        return {}

    # Restricted evaluation environment
    env = {"create": _create_eval, "__builtins__": {}}
    results = {}

    for raw in text.strip().splitlines():
        line = raw.strip()
        if not line:
            continue
        try:
            obj_data = eval(line, env, {})
            if isinstance(obj_data, dict) and "match_key" in obj_data and "item" in obj_data:
                # An unhashable name (e.g. a list) raises TypeError; skip the line.
                results[obj_data["match_key"]] = obj_data["item"]
        except Exception:
            continue
    return results


def compute_executable_format_reward(text: str) -> float:
    """
    Evaluate every candidate create*() line and return the fraction that
    executes successfully, in [0.0, 1.0].
    """
    if text is None:
        return 0.0
    if not isinstance(text, str):
        text = str(text)
    if not text.strip():
        return 0.0

    env = {"create": _create_eval, "__builtins__": {}}
    total_candidates = 0
    success_count = 0

    for raw in text.strip().splitlines():
        line = raw.strip()
        if not line or line.startswith("```"):
            continue
        if not CREATE_CALL_CANDIDATE_RE.search(line):
            continue

        total_candidates += 1
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", SyntaxWarning)
                parsed = eval(line, env, {})
            if isinstance(parsed, dict) and "match_key" in parsed and "item" in parsed:
                success_count += 1
        except Exception:
            continue

    if total_candidates == 0:
        return 0.0
    return success_count / total_candidates


def _empty_metrics() -> Dict[str, float]:
    return {"iou": 0.0, "rse": 1.0, "aoe": 180.0, "rate": 1.0, "raoe": 1.0, "acc25": 0.0, "acc50": 0.0}


def _append_metrics(metrics: Dict[str, List[float]], values: Dict[str, float]) -> None:
    for metric_name, metric_val in values.items():
        metrics[metric_name].append(metric_val)


def _prepare_quat_pair(gt_tuple: Tuple, pred_tuple: Tuple) -> Tuple[Tuple, Tuple, Tuple, Tuple]:
    _, gloc, grot, gscale, _ = gt_tuple
    _, ploc, prot, pscale, _ = pred_tuple
    rot_mode = _detect_rot_mode(grot)
    gt_quat = convert_to_quat(grot, rot_mode)
    pred_quat = convert_to_quat(prot, rot_mode)
    gt_item_quat = (gt_tuple[0], gloc, gt_quat, gscale, gt_tuple[4])
    pred_item_quat = (pred_tuple[0], ploc, pred_quat, pscale, pred_tuple[4])
    return gt_item_quat, pred_item_quat, gt_quat, pred_quat


def compute_iou_for_sample(pred_text: str, gt_text: str) -> float:
    """Compute mean IoU over object union; missing/failed objects count as IoU=0."""
    pred_objs = parse_output(pred_text)
    gt_objs = parse_output(gt_text)
    all_keys = set(pred_objs.keys()) | set(gt_objs.keys())

    if not all_keys:
        return 0.0

    ious = []
    for key in all_keys:
        if key not in pred_objs or key not in gt_objs:
            ious.append(0.0)
            continue
        try:
            gt_quat, pred_quat, _, _ = _prepare_quat_pair(gt_objs[key], pred_objs[key])
            ious.append(GeometryUtils.compute_iou(gt_quat, pred_quat))
        except Exception:
            ious.append(0.0)
    return sum(ious) / len(ious)


def compute_metrics_for_sample(pred_text: str, gt_text: str) -> Dict[str, float]:
    """
    Compare prediction and GT for one sample and return all metrics.

    Returns:
        Dict with keys: iou, rse, aoe, rate, raoe, acc25, acc50
    """
    pred_objs = parse_output(pred_text)
    gt_objs = parse_output(gt_text)

    all_keys = set(pred_objs.keys()) | set(gt_objs.keys())
    if not all_keys:
        return _empty_metrics()

    metrics = {"iou": [], "rse": [], "aoe": [], "rate": [], "raoe": [], "acc25": [], "acc50": []}

    for key in all_keys:
        if key not in pred_objs or key not in gt_objs:
            # Missing objects count as failures in the denominator
            _append_metrics(metrics, _empty_metrics())
            continue

        pred = pred_objs[key]
        gt = gt_objs[key]

        try:
            _, ploc, prot, pscale, _ = pred
            _, gloc, grot, gscale, _ = gt
        except Exception:
            _append_metrics(metrics, _empty_metrics())
            continue

        iou_val = 0.0
        acc25_val = 0.0
        acc50_val = 0.0
        rate_val = 1.0
        rse_val = 1.0
        aoe_val = 180.0
        raoe_val = 1.0

        try:
            gt_item_quat, pred_item_quat, grot_quat, prot_quat = _prepare_quat_pair(gt, pred)
            iou_val = GeometryUtils.compute_iou(gt_item_quat, pred_item_quat)
            acc25_val = 1.0 if iou_val >= 0.25 else 0.0
            acc50_val = 1.0 if iou_val >= 0.50 else 0.0
            angle_diff = GeometryUtils.quat_angle_deg(grot_quat, prot_quat)
            aoe_val = angle_diff
            gt_angle_from_identity = GeometryUtils.quat_angle_from_identity(grot_quat)
            raoe_val = angle_diff / gt_angle_from_identity if gt_angle_from_identity > 1e-6 else angle_diff / 180.0
        except Exception:
            pass

        try:
            abs_trans_err = GeometryUtils.l2(gloc, ploc)
            gt_trans_norm = GeometryUtils.l2(gloc, (0, 0, 0))
            rate_val = abs_trans_err / gt_trans_norm if gt_trans_norm > 1e-6 else abs_trans_err
        except Exception:
            pass

        try:
            g_seq, p_seq = _align_scale_pair(
                gscale,
                pscale,
                scale_min=DEFAULT_SCALE_CLIP_MIN,
                scale_max=DEFAULT_SCALE_CLIP_MAX,
            )
            abs_scale_err = GeometryUtils.l2(g_seq, p_seq)
            gt_scale_norm = math.sqrt(sum(v * v for v in g_seq))
            rse_val = abs_scale_err / gt_scale_norm if gt_scale_norm > 1e-6 else abs_scale_err
        except Exception:
            pass

        metrics["iou"].append(iou_val)
        metrics["acc25"].append(acc25_val)
        metrics["acc50"].append(acc50_val)
        metrics["rate"].append(rate_val)
        metrics["rse"].append(rse_val)
        metrics["aoe"].append(aoe_val)
        metrics["raoe"].append(raoe_val)

    # Average over objects
    return {k: sum(v) / len(v) for k, v in metrics.items()}


# =============================================================================
# 4. Ground-truth extraction
# =============================================================================

def extract_ground_truth(solution: Optional[List[str]], kwargs: dict, batch_size: int) -> List[Optional[str]]:
    """
    Extract ground truth from the supported data formats:
    1. ``solution`` field (standard GRPO)
    2. ``labels`` / ``answer`` / ``response`` fields
    3. ``messages`` (last assistant turn)
    """
    # 1. Explicit solution
    if solution is not None:
        return solution

    # 2. Other common field names
    for key in ['labels', 'answer', 'response']:
        if key in kwargs and kwargs[key] is not None:
            return kwargs[key]

    # 3. Extract from messages
    if 'messages' in kwargs:
        messages_list = kwargs['messages']
        gt_list = []
        for messages in messages_list:
            # messages is a list of dicts
            if isinstance(messages, list):
                for msg in reversed(messages):
                    if msg.get('role') == 'assistant':
                        gt_list.append(msg.get('content', ''))
                        break
                else:
                    gt_list.append(None)
            else:
                gt_list.append(None)
        return gt_list

    # 4. Nothing found
    return [None] * batch_size


# =============================================================================
# 5. Reward classes (ORM subclasses)
# =============================================================================

class IoU3DReward(ORM):
    """
    3D IoU reward in [0.0, 1.0] (higher is better).
    """

    def __call__(self, completions: List[str], solution: Optional[List[str]] = None, **kwargs) -> List[float]:
        solution = extract_ground_truth(solution, kwargs, len(completions))

        rewards = []
        for pred, gt in zip(completions, solution):
            if gt is None:
                rewards.append(0.0)
                continue
            rewards.append(compute_iou_for_sample(pred, gt))
        return rewards


class RSE3DReward(ORM):
    """
    Relative Scale Error reward: max(0, 1 - rse).
    """
    def __call__(self, completions: List[str], solution: Optional[List[str]] = None, **kwargs) -> List[float]:
        solution = extract_ground_truth(solution, kwargs, len(completions))

        rewards = []
        for pred, gt in zip(completions, solution):
            if gt is None:
                rewards.append(0.0)
                continue
            m = compute_metrics_for_sample(pred, gt)
            rewards.append(max(0.0, 1.0 - m["rse"]))
        return rewards


class AOE3DReward(ORM):
    """
    Absolute Orientation Error reward: max(0, 1 - deg / 180).
    """
    def __call__(self, completions: List[str], solution: Optional[List[str]] = None, **kwargs) -> List[float]:
        solution = extract_ground_truth(solution, kwargs, len(completions))

        rewards = []
        for pred, gt in zip(completions, solution):
            if gt is None:
                rewards.append(0.0)
                continue
            m = compute_metrics_for_sample(pred, gt)
            rewards.append(max(0.0, 1.0 - (m["aoe"] / 180.0)))
        return rewards


class RAOE3DReward(ORM):
    """
    Relative Orientation Error reward: max(0, 1 - raoe), where
    RAOE = angle_diff / gt_angle_from_identity.
    """
    def __call__(self, completions: List[str], solution: Optional[List[str]] = None, **kwargs) -> List[float]:
        solution = extract_ground_truth(solution, kwargs, len(completions))

        rewards = []
        for pred, gt in zip(completions, solution):
            if gt is None:
                rewards.append(0.0)
                continue
            m = compute_metrics_for_sample(pred, gt)
            rewards.append(max(0.0, 1.0 - m["raoe"]))
        return rewards


class RATE3DReward(ORM):
    """
    Relative Translation Error reward: max(0, 1 - rate).
    """
    def __call__(self, completions: List[str], solution: Optional[List[str]] = None, **kwargs) -> List[float]:
        solution = extract_ground_truth(solution, kwargs, len(completions))

        rewards = []
        for pred, gt in zip(completions, solution):
            if gt is None:
                rewards.append(0.0)
                continue
            m = compute_metrics_for_sample(pred, gt)
            rewards.append(max(0.0, 1.0 - m["rate"]))
        return rewards


class Acc25_3DReward(ORM):
    """
    Accuracy@0.25 reward: fraction of objects with IoU >= 0.25.
    """
    def __call__(self, completions: List[str], solution: Optional[List[str]] = None, **kwargs) -> List[float]:
        solution = extract_ground_truth(solution, kwargs, len(completions))

        rewards = []
        for pred, gt in zip(completions, solution):
            if gt is None:
                rewards.append(0.0)
                continue
            m = compute_metrics_for_sample(pred, gt)
            rewards.append(m["acc25"])
        return rewards


class Acc50_3DReward(ORM):
    """
    Accuracy@0.50 reward: fraction of objects with IoU >= 0.50.
    """
    def __call__(self, completions: List[str], solution: Optional[List[str]] = None, **kwargs) -> List[float]:
        solution = extract_ground_truth(solution, kwargs, len(completions))

        rewards = []
        for pred, gt in zip(completions, solution):
            if gt is None:
                rewards.append(0.0)
                continue
            m = compute_metrics_for_sample(pred, gt)
            rewards.append(m["acc50"])
        return rewards


class Format3DReward(ORM):
    """
    Format reward: fraction of create() lines that execute successfully.
    """
    def __call__(self, completions: List[str], **kwargs) -> List[float]:
        rewards = []
        for completion in completions:
            rewards.append(compute_executable_format_reward(completion))
        return rewards


class Combined3DReward(ORM):
    """
    Optional combined reward: weighted mean of IoU, RSE, RAOE, RATE and
    format rewards (relative errors).
    """
    def __init__(self, iou_weight=1.0, rse_weight=1.0, raoe_weight=1.0, rate_weight=1.0, format_weight=0.1):
        self.iou_weight = iou_weight
        self.rse_weight = rse_weight
        self.raoe_weight = raoe_weight  # relative orientation error
        self.rate_weight = rate_weight
        self.format_weight = format_weight

    def __call__(self, completions: List[str], solution: Optional[List[str]] = None, **kwargs) -> List[float]:
        solution = extract_ground_truth(solution, kwargs, len(completions))

        rewards = []
        for pred, gt in zip(completions, solution):
            if gt is None:
                rewards.append(0.0)
                continue

            m = compute_metrics_for_sample(pred, gt)

            # Per-term rewards (relative errors)
            iou_r = m["iou"]
            rse_r = max(0.0, 1.0 - m["rse"])
            raoe_r = max(0.0, 1.0 - m["raoe"])
            rate_r = max(0.0, 1.0 - m["rate"])
            format_r = compute_executable_format_reward(pred)

            # Weighted sum
            total = (
                self.iou_weight * iou_r +
                self.rse_weight * rse_r +
                self.raoe_weight * raoe_r +
                self.rate_weight * rate_r +
                self.format_weight * format_r
            )
            # Normalize
            total_weight = self.iou_weight + self.rse_weight + self.raoe_weight + self.rate_weight + self.format_weight
            rewards.append(total / total_weight)

        return rewards


# =============================================================================
# 6. Register rewards with ms-swift
# =============================================================================

orms['iou_3d'] = IoU3DReward
orms['rse_3d'] = RSE3DReward
orms['aoe_3d'] = AOE3DReward
orms['raoe_3d'] = RAOE3DReward
orms['rate_3d'] = RATE3DReward
orms['acc25_3d'] = Acc25_3DReward
orms['acc50_3d'] = Acc50_3DReward
orms['format_3d'] = Format3DReward
orms['combined_3d'] = Combined3DReward
