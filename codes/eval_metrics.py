#!/usr/bin/env python3
"""Compute 3D layout metrics for predicted ``create(...)`` scene code.

Each JSONL row holds a prediction in ``response`` and ground truth in
``labels``/``solution``/``answer``. Objects are matched by name and scored with
ATE/RATE (translation), AOE (orientation), ASE/RSE (scale), oriented-box IoU
(PyTorch3D) and Acc@0.25/0.50. Missing or extra objects count as failures.
Optional: per-scene ranking (``--scene-rank-metric``).

Usage:
    python codes/eval_metrics.py -i outputs/result.jsonl \
        -m ate,aoe,ase,rate,rse,iou,acc25,acc50,aoe_hist --rot-mode axis_angle

Results are written next to the input as ``<stem>_metrics*.txt``.
See ``scripts/eval_layout.sh``.
"""
import argparse
import ast
import json
import math
import re
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace

import torch
import numpy as np
from pytorch3d.ops import box3d_overlap
from pytorch3d.transforms import quaternion_to_matrix

# Ensure project root is in sys.path so that `eval.*` sub-packages are importable
# whether this script is run directly (python codes/eval_metrics.py) or as a module.
_project_root = str(Path(__file__).resolve().parents[1])
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

# ==========================================
# Rotation Conversion Functions (moved to eval/rotation_utils.py)
# ==========================================
try:
    from eval.rotation_utils import (
        convert_to_quat,
        _to_float_seq,
    )
except ImportError:
    from rotation_utils import (
        convert_to_quat,
        _to_float_seq,
    )

# ==========================================
# Blender stub (so codes.gen_func can be imported without bpy)
# ==========================================
def ensure_bpy():
    if "bpy" not in sys.modules:
        sys.modules["bpy"] = SimpleNamespace(ops=None, context=None, data=None)

def load_create():
    ensure_bpy()
    try:
        from codes.gen_func import create as base_create
        return base_create
    except Exception:
        def base_create(name, loc=(0, 0, 0), rot=(0, 0, 0), scale=None, obj_name=None, des=None, eval=False):
            if not eval:
                raise RuntimeError("Fallback create only supports eval=True")
            return name, loc, rot, scale, des
        return base_create

CREATE = load_create()

def _resolve_match_key(name, obj_name=None):
    """Match objects by `name` only."""
    if isinstance(name, str):
        return name.strip()
    return name

def create_eval(name, loc=(0, 0, 0), rot=(0, 0, 0), scale=None, obj_name=None, des=None):
    return {
        "match_key": _resolve_match_key(name, obj_name=obj_name),
        "item": CREATE(name, loc=loc, rot=rot, scale=scale, obj_name=obj_name, des=des, eval=True),
    }


def _strip_think_content(text):
    """
    Remove `<think>...</think>` segments before parsing model output.
    Keeps only content outside reasoning tags so evaluation focuses on emitted code.
    """
    if text is None:
        return ""
    if not isinstance(text, str):
        text = str(text)
    if not text:
        return ""

    out = []
    i = 0
    depth = 0
    lower_text = text.lower()
    open_tag = "<think"
    close_tag = "</think>"

    while i < len(text):
        if lower_text.startswith(open_tag, i):
            end = text.find(">", i)
            if end == -1:
                break
            depth += 1
            i = end + 1
            continue
        if lower_text.startswith(close_tag, i):
            if depth > 0:
                depth -= 1
            i += len(close_tag)
            continue
        if depth == 0:
            out.append(text[i])
        i += 1

    return "".join(out)


def _iter_parse_lines(text):
    """
    Yield parseable layout lines only.
    After stripping reasoning blocks, we keep `create(...)` lines and ignore
    surrounding prose / markers that should not affect evaluation.
    """
    cleaned = _strip_think_content(text)
    for raw in cleaned.splitlines():
        line = raw.strip()
        if not line:
            continue
        if "create(" not in line:
            continue
        yield line

# ==========================================
# Parsing and geometry helpers
# ==========================================

def parse_block(text, errors=None, context=""):
    if text is None:
        return {}
    if not isinstance(text, str):
        text = str(text)
    if not text.strip():
        return {}
    env = {"__builtins__": {}, "create": create_eval}
    results = {}
    for line in _iter_parse_lines(text):
        try:
            # Suppress noisy SyntaxWarning from malformed model outputs while keeping hard errors.
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", SyntaxWarning)
                parsed = eval(line, env, {})
            if isinstance(parsed, dict) and "match_key" in parsed and "item" in parsed:
                results[parsed["match_key"]] = parsed["item"]
        except Exception as exc:
            if errors is not None:
                prefix = f"{context}: " if context else ""
                errors.append(f"{prefix}parse failed for '{line}': {exc}")
            continue
    return results

def extract_gt_text(data):
    """
    Extract GT text from common fields in exported JSONL rows.
    Priority: labels -> solution -> answer, but prefer parseable layout code.
    """
    candidates = []
    for key in ("labels", "solution", "answer"):
        value = data.get(key)
        if value is None:
            continue
        if isinstance(value, str):
            text = value.strip()
            if text:
                candidates.append(text)

    # Prefer fields that look like executable layout code.
    for text in candidates:
        if "create(" in text:
            return text

    if candidates:
        return candidates[0]
    return ""

def get_bbox_corners(loc, rot, scale):
    """
    Convert (loc, rot, scale) to a (1, 8, 3) tensor of box corners.
    PyTorch3D box3d_overlap requires a specific corner order to define faces.
    """
    # Convert inputs to tensors
    loc = torch.tensor(loc, dtype=torch.float32)
    
    if scale is None:
        scale = torch.ones(3)
    else:
        scale = torch.tensor(scale, dtype=torch.float32)

    # Clamp every scale component to >= 1e-4 so flat objects (rugs, paintings)
    # do not trigger "Planes have zero areas" in box3d_overlap
    scale = torch.clamp(scale, min=1e-4)

    rot = torch.tensor(rot, dtype=torch.float32) # (w, x, y, z)

    # 1. Unit cube corners (PyTorch3D order)
    _corners = torch.tensor([
        [-0.5, -0.5, -0.5], [ 0.5, -0.5, -0.5], [ 0.5,  0.5, -0.5], [-0.5,  0.5, -0.5],
        [-0.5, -0.5,  0.5], [ 0.5, -0.5,  0.5], [ 0.5,  0.5,  0.5], [-0.5,  0.5,  0.5]
    ], dtype=torch.float32) # (8, 3)

    # 2. Scale
    if scale.numel() == 1:
        corners = _corners * scale
    else:
        corners = _corners * scale.view(1, 3)

    # 3. Rotate
    R = quaternion_to_matrix(rot) # (3, 3)
    corners = corners @ R.T # (8, 3)

    # 4. Translate
    corners = corners + loc.view(1, 3)

    return corners.unsqueeze(0) # (1, 8, 3)

def compute_iou_pytorch3d(gt_tuple, pred_tuple):
    """
    Exact oriented-box IoU with PyTorch3D.
    """
    try:
        _, gloc, grot, gscale, _ = gt_tuple
        _, ploc, prot, pscale, _ = pred_tuple

        # (1, 8, 3) corners
        box_gt = get_bbox_corners(gloc, grot, gscale)
        box_pred = get_bbox_corners(ploc, prot, pscale)

        # Overlap
        _, iou = box3d_overlap(box_gt, box_pred)
        iou = iou.item()
        # Huge coordinates overflow float32 and can yield NaN; one NaN would
        # turn the dataset mIoU into NaN, so score such boxes as 0.
        return iou if math.isfinite(iou) else 0.0
    except Exception:
        # Degenerate geometry etc.: return 0.0 instead of aborting
        return 0.0

# ==========================================
# Classic metrics (ATE, AOE, ASE)
# ==========================================
DEFAULT_SCALE_CLIP_MIN = 1e-4
DEFAULT_SCALE_CLIP_MAX = 10.0

def l2(a, b):
    return math.sqrt(sum((float(x) - float(y)) ** 2 for x, y in zip(a, b)))

def to_seq(val):
    return tuple(val) if isinstance(val, (list, tuple)) else (float(val),)


def _coerce_scale_scalar(val, default=1.0):
    """
    Convert scale-like value to finite real scalar.
    Handles complex hallucinations such as `0.5J` gracefully.
    """
    if val is None:
        return float(default)
    if isinstance(val, complex):
        real = float(val.real)
        imag = float(val.imag)
        if abs(imag) <= 1e-8:
            return real
        if abs(real) <= 1e-8:
            return abs(imag)
        return abs(val)
    try:
        out = float(val)
    except Exception:
        return float(default)
    if not math.isfinite(out):
        return float(default)
    return out


def _parse_scale_scalar(val):
    """Strict scale scalar parser used during evaluation."""
    if val is None:
        return 1.0
    if isinstance(val, complex):
        real = float(val.real)
        imag = float(val.imag)
        if abs(imag) <= 1e-8:
            out = real
        elif abs(real) <= 1e-8:
            out = abs(imag)
        else:
            out = abs(val)
    else:
        try:
            out = float(val)
        except Exception as exc:
            raise ValueError(f"invalid scale scalar: {val!r}") from exc
    if not math.isfinite(out):
        raise ValueError(f"non-finite scale scalar: {val!r}")
    return out


def _to_scale_seq(val):
    """Convert scale to numeric sequence; treat missing values as unit scale."""
    if val is None:
        return (1.0,)
    if isinstance(val, torch.Tensor):
        return _to_scale_seq(val.detach().cpu().reshape(-1).tolist())
    if isinstance(val, np.ndarray):
        return _to_scale_seq(np.asarray(val).reshape(-1).tolist())
    if isinstance(val, str):
        text = val.strip()
        if not text:
            raise ValueError("empty string cannot be parsed as scale")
        try:
            parsed = ast.literal_eval(text)
        except Exception:
            parsed = None
        if parsed is not None and parsed is not val:
            return _to_scale_seq(parsed)
        nums = re.findall(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?", text)
        if nums:
            return tuple(_parse_scale_scalar(x) for x in nums)
        raise ValueError(f"invalid scale string: {val!r}")
    if isinstance(val, (list, tuple)):
        if len(val) == 1 and isinstance(val[0], (list, tuple, np.ndarray, torch.Tensor)):
            return _to_scale_seq(val[0])
        seq = tuple(_parse_scale_scalar(x) for x in val)
        return seq if seq else (1.0,)
    return (_parse_scale_scalar(val),)


def _sanitize_scale_seq(
    seq,
    *,
    scale_min=DEFAULT_SCALE_CLIP_MIN,
    scale_max=DEFAULT_SCALE_CLIP_MAX,
):
    out = []
    for val in seq:
        cur = _coerce_scale_scalar(val, default=1.0)
        if scale_min is not None:
            cur = max(float(scale_min), cur)
        if scale_max is not None:
            cur = min(float(scale_max), cur)
        out.append(cur)
    return tuple(out) if out else (1.0,)

def _broadcast_seq(seq, target_len):
    if len(seq) == target_len:
        return seq
    if len(seq) == 1:
        return seq * target_len
    if len(seq) > target_len:
        return seq[:target_len]
    return seq + (seq[-1],) * (target_len - len(seq))

def _align_scale_pair(
    gt,
    pred,
    *,
    scale_min=DEFAULT_SCALE_CLIP_MIN,
    scale_max=DEFAULT_SCALE_CLIP_MAX,
):
    gt_seq = _sanitize_scale_seq(_to_scale_seq(gt), scale_min=scale_min, scale_max=scale_max)
    pr_seq = _sanitize_scale_seq(_to_scale_seq(pred), scale_min=scale_min, scale_max=scale_max)
    target_len = max(len(gt_seq), len(pr_seq))
    return _broadcast_seq(gt_seq, target_len), _broadcast_seq(pr_seq, target_len)

def scale_err(
    gt,
    pred,
    *,
    scale_min=DEFAULT_SCALE_CLIP_MIN,
    scale_max=DEFAULT_SCALE_CLIP_MAX,
):
    gt_seq, pr_seq = _align_scale_pair(gt, pred, scale_min=scale_min, scale_max=scale_max)
    if len(gt_seq) == 1:
        return abs(gt_seq[0] - pr_seq[0])
    return l2(gt_seq, pr_seq)

def normalize_quat(q):
    seq = to_seq(q)
    norm = math.sqrt(sum(v * v for v in seq))
    return tuple(v / norm for v in seq) if norm else seq

def quat_angle_deg(q1, q2):
    qa, qb = normalize_quat(q1), normalize_quat(q2)
    dot = sum(a * b for a, b in zip(qa, qb))
    dot = max(-1.0, min(1.0, dot))
    return math.degrees(2 * math.acos(abs(dot)))

def relative_translation_err(gt_loc, pred_loc):
    """Relative translation error: |pred - gt| / |gt|."""
    abs_err = l2(gt_loc, pred_loc)
    gt_norm = l2(gt_loc, (0, 0, 0))
    # Avoid division by zero: return the absolute error when GT is at the origin
    return abs_err / gt_norm if gt_norm > 1e-6 else abs_err

def relative_scale_err(
    gt_scale,
    pred_scale,
    *,
    scale_min=DEFAULT_SCALE_CLIP_MIN,
    scale_max=DEFAULT_SCALE_CLIP_MAX,
):
    """Relative scale error: |pred - gt| / |gt|."""
    abs_err = scale_err(gt_scale, pred_scale, scale_min=scale_min, scale_max=scale_max)
    # Norm of the GT scale
    gt_seq, _ = _align_scale_pair(gt_scale, pred_scale, scale_min=scale_min, scale_max=scale_max)
    gt_norm = math.sqrt(sum(v * v for v in gt_seq))
    # Avoid division by zero
    return abs_err / gt_norm if gt_norm > 1e-6 else abs_err


def _failure_ate(ref_item):
    """Penalty ATE for missing/invalid object pairs."""
    if ref_item is None:
        return 1.0
    try:
        loc = ref_item[1]
        return max(1.0, l2(loc, (0, 0, 0)))
    except Exception:
        return 1.0


def _failure_ase(ref_item, *, scale_min=DEFAULT_SCALE_CLIP_MIN, scale_max=DEFAULT_SCALE_CLIP_MAX):
    """Penalty ASE for missing/invalid object pairs."""
    if ref_item is None:
        return 1.0
    try:
        scale = ref_item[3]
        return max(1.0, scale_err(scale, 1.0, scale_min=scale_min, scale_max=scale_max))
    except Exception:
        return 1.0


def _accumulate_failure_metrics(
    *,
    totals,
    metric_counts,
    ref_item,
    scale_clip_min,
    scale_clip_max,
    aoe_hist_name=None,
):
    """Count one failed object into all enabled metrics."""
    if "ate" in totals:
        totals["ate"] += _failure_ate(ref_item)
        metric_counts["ate"] += 1
    if "rate" in totals:
        totals["rate"] += 1.0
        metric_counts["rate"] += 1
    if "aoe" in totals:
        totals["aoe"] += AOE_MAX_DEG
        metric_counts["aoe"] += 1
    if "aoe_hist" in totals:
        totals["aoe_hist"][-1] += 1
    if "ase" in totals:
        totals["ase"] += _failure_ase(
            ref_item,
            scale_min=scale_clip_min,
            scale_max=scale_clip_max,
        )
        metric_counts["ase"] += 1
    if "rse" in totals:
        totals["rse"] += 1.0
        metric_counts["rse"] += 1
    if "iou" in totals:
        totals["iou"] += 0.0
        metric_counts["iou"] += 1
    if "acc25" in totals:
        metric_counts["acc25"] += 1
    if "acc50" in totals:
        metric_counts["acc50"] += 1

    if aoe_hist_name is not None:
        scene_name, obj_name = aoe_hist_name
        # AOE=180 for failed objects.
        return (scene_name, obj_name, float(AOE_MAX_DEG))
    return None

# ==========================================
# Main evaluation loop
# ==========================================

ALLOWED_METRICS = {
    "loc": "ate", "rot": "aoe", "scale": "ase",
    "ate": "ate", "aoe": "aoe", "ase": "ase",
    "iou": "iou", "box_iou": "iou",
    "acc25": "acc25", "acc50": "acc50",
    "aoe_hist": "aoe_hist", "aoe_dist": "aoe_hist", "aoe_distribution": "aoe_hist",
    "rate": "rate", "rel_ate": "rate", "relative_ate": "rate",
    "rse": "rse", "rel_ase": "rse", "relative_ase": "rse",
}

AOE_BIN_SIZE_DEG = 30
AOE_MAX_DEG = 180


def _extract_image_path_from_item(item):
    if isinstance(item, str) and item.strip():
        return item.strip()
    if isinstance(item, dict):
        for key in ("path", "image_path", "image", "file"):
            val = item.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
    return None


def _scene_name_from_row(data, fallback):
    images = data.get("images")
    if isinstance(images, (list, tuple)) and images:
        raw = _extract_image_path_from_item(images[0])
        if raw:
            path = Path(raw)
            return path.parent.name or path.stem or fallback
    if isinstance(images, (str, dict)):
        raw = _extract_image_path_from_item(images)
        if raw:
            path = Path(raw)
            return path.parent.name or path.stem or fallback
    return fallback


RANKABLE_SCENE_METRICS = {"ate", "rate", "aoe", "ase", "rse", "iou", "acc25", "acc50"}
LOWER_IS_WORSE_METRICS = {"iou", "acc25", "acc50"}


def _init_metric_storage(metrics):
    totals = {}
    metric_counts = {}
    for metric in metrics:
        if metric == "aoe_hist":
            totals[metric] = [0] * (AOE_MAX_DEG // AOE_BIN_SIZE_DEG)
        else:
            totals[metric] = 0.0
            metric_counts[metric] = 0
    return totals, metric_counts


def _compute_metric_averages(totals, metric_counts, default_count):
    averages = {}
    for key, total in totals.items():
        if isinstance(total, list):
            averages[key] = total
            continue
        denom = metric_counts.get(key, default_count)
        averages[key] = total / denom if denom else float("nan")
    return averages


def _get_scene_bucket(scene_stats, scene_name, metrics):
    bucket = scene_stats.get(scene_name)
    if bucket is None:
        totals, metric_counts = _init_metric_storage(metrics)
        bucket = {
            "scene_name": scene_name,
            "pair_count": 0,
            "totals": totals,
            "metric_counts": metric_counts,
        }
        scene_stats[scene_name] = bucket
    return bucket


def _accumulate_pair_metrics(
    *,
    totals,
    metric_counts,
    gt_item,
    pred_item,
    iou_val,
    aoe_val,
    scale_clip_min,
    scale_clip_max,
    scale_valid=True,
    scale_ref_item=None,
):
    if "ate" in totals:
        totals["ate"] += l2(gt_item[1], pred_item[1])
        metric_counts["ate"] += 1
    if "rate" in totals:
        totals["rate"] += relative_translation_err(gt_item[1], pred_item[1])
        metric_counts["rate"] += 1
    if "aoe" in totals and aoe_val is not None:
        totals["aoe"] += aoe_val
        metric_counts["aoe"] += 1
    if "aoe_hist" in totals and aoe_val is not None:
        bin_idx = min(int(aoe_val // AOE_BIN_SIZE_DEG), len(totals["aoe_hist"]) - 1)
        totals["aoe_hist"][bin_idx] += 1
    if "ase" in totals:
        if scale_valid:
            totals["ase"] += scale_err(
                gt_item[3],
                pred_item[3],
                scale_min=scale_clip_min,
                scale_max=scale_clip_max,
            )
        else:
            totals["ase"] += _failure_ase(
                scale_ref_item if scale_ref_item is not None else gt_item,
                scale_min=scale_clip_min,
                scale_max=scale_clip_max,
            )
        metric_counts["ase"] += 1
    if "rse" in totals:
        if scale_valid:
            totals["rse"] += relative_scale_err(
                gt_item[3],
                pred_item[3],
                scale_min=scale_clip_min,
                scale_max=scale_clip_max,
            )
        else:
            totals["rse"] += 1.0
        metric_counts["rse"] += 1
    if "iou" in totals:
        totals["iou"] += iou_val
        metric_counts["iou"] += 1
    if "acc25" in totals:
        metric_counts["acc25"] += 1
        if iou_val >= 0.25:
            totals["acc25"] += 1.0
    if "acc50" in totals:
        metric_counts["acc50"] += 1
        if iou_val >= 0.50:
            totals["acc50"] += 1.0


def _resolve_scene_rank_metric(raw_metric, metrics):
    if raw_metric:
        metric_key = raw_metric.strip().lower()
        if metric_key not in ALLOWED_METRICS:
            raise ValueError(
                f"Unknown scene-rank metric: {raw_metric}. "
                f"Allowed: {sorted(RANKABLE_SCENE_METRICS)}"
            )
        canonical = ALLOWED_METRICS[metric_key]
        if canonical not in RANKABLE_SCENE_METRICS:
            raise ValueError(
                f"Metric `{canonical}` does not support scene ranking. "
                f"Choose one of {sorted(RANKABLE_SCENE_METRICS)}."
            )
        return canonical

    return None


def _format_metric_value(metric, value):
    if isinstance(value, float) and math.isnan(value):
        return "nan"
    if metric in {"rate", "rse", "acc25", "acc50"}:
        return f"{value * 100:.2f}%"
    return f"{value:.6f}"


def _build_metrics_report(
    *,
    input_path,
    metrics,
    rot_mode,
    scale_clip_min,
    scale_clip_max,
    averages,
    count,
    metric_counts,
    missing,
):
    lines = [
        f"Input: {input_path}",
        f"Metrics: {', '.join(metrics)}",
        f"Rotation mode: {rot_mode}",
        f"Scale clip for ASE/RSE: min={scale_clip_min}, max={scale_clip_max}",
        "",
        f"Pairs compared: {count}",
    ]
    lines.append("-" * 30)

    if "ate" in averages:
        lines.append(f"ATE (Translation L2)     : {averages['ate']:.6f}")
    if "rate" in averages:
        lines.append(f"RATE (Relative ATE)      : {averages['rate'] * 100:.2f}%")
    if "aoe" in averages:
        lines.append(f"AOE (Rotation Deg)       : {averages['aoe']:.6f}")
    if "ase" in averages:
        lines.append(f"ASE (Scale Error)        : {averages['ase']:.6f}")
    if "rse" in averages:
        lines.append(f"RSE (Relative Scale Err) : {averages['rse'] * 100:.2f}%")
    if "iou" in averages:
        lines.append(f"mIoU (Mean IoU)          : {averages['iou']:.6f}")
    if "acc25" in averages:
        lines.append(f"Acc@0.25 (IoU>=0.25)     : {averages['acc25'] * 100:.2f}%")
    if "acc50" in averages:
        lines.append(f"Acc@0.50 (IoU>=0.50)     : {averages['acc50'] * 100:.2f}%")
    if "aoe_hist" in averages:
        lines.append("AOE distribution (30 deg bins):")
        bins = averages["aoe_hist"]
        for idx, cnt in enumerate(bins):
            start = idx * AOE_BIN_SIZE_DEG
            end = min(start + AOE_BIN_SIZE_DEG, AOE_MAX_DEG)
            closing = "]" if end == AOE_MAX_DEG else ")"
            label = f"[{start},{end}{closing}"
            percent = (cnt / count * 100) if count else 0.0
            lines.append(f"  {label:>10}: {cnt:5d} ({percent:6.2f}%)")

    lines.append("-" * 30)
    lines.append(f"Warnings/Missing: {len(missing)}")
    return "\n".join(lines)


def _compute_group_averages(scene_slice, report_metrics):
    """Compute weighted-average metrics across a slice of (scene_name, bucket) pairs."""
    totals = {m: 0.0 for m in report_metrics}
    counts = {m: 0 for m in report_metrics}
    for _, bucket in scene_slice:
        for metric in report_metrics:
            val = bucket["averages"].get(metric, float("nan"))
            cnt = bucket["metric_counts"].get(metric, bucket["pair_count"])
            if cnt > 0 and not (isinstance(val, float) and math.isnan(val)):
                totals[metric] += val * cnt
                counts[metric] += cnt
    return {m: totals[m] / counts[m] for m in report_metrics if counts[m] > 0}


def _build_scenes_report(*, scene_stats, metrics, worst_metric, worst_topk=0, best_topk=0, min_pairs=1):
    valid_scenes = []
    for scene_name, bucket in scene_stats.items():
        if bucket["pair_count"] < min_pairs:
            continue
        averages = bucket["averages"]
        value = averages.get(worst_metric, float("nan"))
        denom = bucket["metric_counts"].get(worst_metric, bucket["pair_count"])
        if denom <= 0 or (isinstance(value, float) and math.isnan(value)):
            continue
        valid_scenes.append((scene_name, bucket))

    if worst_metric in LOWER_IS_WORSE_METRICS:
        valid_scenes.sort(key=lambda item: (item[1]["averages"][worst_metric], item[0].lower()))
    else:
        valid_scenes.sort(key=lambda item: (-item[1]["averages"][worst_metric], item[0].lower()))

    total = len(valid_scenes)
    report_metrics = [metric for metric in metrics if metric in RANKABLE_SCENE_METRICS]

    def _scene_line(rank, scene_name, bucket):
        averages = bucket["averages"]
        parts = [
            f"{worst_metric}={_format_metric_value(worst_metric, averages[worst_metric])}",
            f"pairs={bucket['pair_count']}",
        ]
        for metric in report_metrics:
            if metric == worst_metric:
                continue
            denom = bucket["metric_counts"].get(metric, bucket["pair_count"])
            value = averages.get(metric, float("nan"))
            if denom <= 0 or (isinstance(value, float) and math.isnan(value)):
                continue
            parts.append(f"{metric}={_format_metric_value(metric, value)}")
        return f"{rank:>3}. {scene_name} | " + " | ".join(parts)

    lines = [f"Scene ranking by `{worst_metric}`  (total valid scenes: {total})"]

    def _avg_summary_line(label, scene_slice):
        avgs = _compute_group_averages(scene_slice, report_metrics)
        parts = [f"{m}={_format_metric_value(m, avgs[m])}" for m in report_metrics if m in avgs]
        return f"  Avg of {label}: " + " | ".join(parts)

    if worst_topk > 0:
        shown = min(worst_topk, total)
        direction = "lower is worse" if worst_metric in LOWER_IS_WORSE_METRICS else "higher is worse"
        lines += ["", f"=== Worst {shown} scenes ({direction}) ===", ""]
        if not valid_scenes:
            lines.append("No valid scene-level values were available for ranking.")
        else:
            worst_slice = valid_scenes[:shown]
            lines.append(_avg_summary_line(f"worst {shown}", worst_slice))
            lines.append("")
            for rank, (sn, bkt) in enumerate(worst_slice, 1):
                lines.append(_scene_line(rank, sn, bkt))

    if best_topk > 0:
        shown = min(best_topk, total)
        lines += ["", f"=== Best {shown} scenes ===", ""]
        if not valid_scenes:
            lines.append("No valid scene-level values were available for ranking.")
        else:
            best_slice = list(reversed(valid_scenes[max(0, total - shown):]))
            lines.append(_avg_summary_line(f"best {shown}", best_slice))
            lines.append("")
            for rank, (sn, bkt) in enumerate(best_slice, 1):
                lines.append(_scene_line(rank, sn, bkt))

    return "\n".join(lines)


def evaluate(
    jsonl_path,
    metrics,
    show_progress=True,
    rot_mode="axis_angle",
    scale_clip_min=DEFAULT_SCALE_CLIP_MIN,
    scale_clip_max=DEFAULT_SCALE_CLIP_MAX,
):
    totals, metric_counts = _init_metric_storage(metrics)

    # Counters
    count = 0  # object-pair count (for legacy metrics)
    missing = []
    parse_errors = []
    large_aoe_items = []  # entries with AOE > 150
    scene_stats = {}

    with open(jsonl_path) as f:
        lines = f.readlines()

    iterator = lines
    if show_progress and lines:
        try:
            from tqdm import tqdm

            iterator = tqdm(lines, total=len(lines), desc="Evaluating", unit="line")
        except ImportError:
            pass

    for idx, line in enumerate(iterator, 1):
        data = json.loads(line)
        scene_name = _scene_name_from_row(data, fallback=f"line_{idx}")
        scene_bucket = _get_scene_bucket(scene_stats, scene_name, metrics)

        effective_rot_mode = rot_mode
        pred = parse_block(data.get("response", ""), errors=parse_errors, context=f"line {idx} pred")
        gt_text = extract_gt_text(data)
        gt = parse_block(gt_text, errors=parse_errors, context=f"line {idx} gt")

        loc_invalid = set()
        for name, item in pred.items():
            try:
                loc = _to_float_seq(item[1])
                if len(loc) != 3 or not all(math.isfinite(v) for v in loc):
                    raise ValueError("location must contain three finite numbers")
            except Exception as exc:
                loc_invalid.add(name)
                loc = None
                missing.append(
                    f"line {idx}: invalid location for {name} (pred_loc={item[1]!r}); "
                    f"use failure metrics. error: {exc}"
                )
            pred[name] = (item[0], loc, item[2], item[3], item[4])

        # Geometric metrics use the union of objects as denominator
        shared = (set(pred) & set(gt)) - loc_invalid
        miss_pred = (set(gt) - set(pred)) | (set(gt) & loc_invalid)
        miss_gt = set(pred) - set(gt)

        if miss_pred:
            missing.append(f"line {idx}: missing predictions for {sorted(miss_pred)}")
        if miss_gt:
            missing.append(f"line {idx}: missing GT for {sorted(miss_gt)}")

        # GT objects missing from the prediction count as failures
        for name in miss_pred:
            aoe_item = _accumulate_failure_metrics(
                totals=totals,
                metric_counts=metric_counts,
                ref_item=gt.get(name),
                scale_clip_min=scale_clip_min,
                scale_clip_max=scale_clip_max,
                aoe_hist_name=(scene_name, name),
            )
            if aoe_item is not None:
                large_aoe_items.append(aoe_item)
            _accumulate_failure_metrics(
                totals=scene_bucket["totals"],
                metric_counts=scene_bucket["metric_counts"],
                ref_item=gt.get(name),
                scale_clip_min=scale_clip_min,
                scale_clip_max=scale_clip_max,
            )
            count += 1
            scene_bucket["pair_count"] += 1

        # Extra predicted objects (miss_gt) also count as failures
        for name in miss_gt:
            aoe_item = _accumulate_failure_metrics(
                totals=totals,
                metric_counts=metric_counts,
                ref_item=pred.get(name),
                scale_clip_min=scale_clip_min,
                scale_clip_max=scale_clip_max,
                aoe_hist_name=(scene_name, name),
            )
            if aoe_item is not None:
                large_aoe_items.append(aoe_item)
            _accumulate_failure_metrics(
                totals=scene_bucket["totals"],
                metric_counts=scene_bucket["metric_counts"],
                ref_item=pred.get(name),
                scale_clip_min=scale_clip_min,
                scale_clip_max=scale_clip_max,
            )
            count += 1
            scene_bucket["pair_count"] += 1

        for name in shared:
            pred_item = pred[name]
            gt_item = gt[name]
            scale_needed = any(m in totals for m in ("ase", "rse", "iou", "acc25", "acc50"))
            scale_invalid = False
            if scale_needed:
                try:
                    _align_scale_pair(
                        gt_item[3],
                        pred_item[3],
                        scale_min=scale_clip_min,
                        scale_max=scale_clip_max,
                    )
                except Exception as exc:
                    scale_invalid = True
                    missing.append(
                        f"line {idx}: invalid scale for {name} "
                        f"(gt_scale={gt_item[3]!r}, pred_scale={pred_item[3]!r}); "
                        f"use failure metrics. error: {exc}"
                    )
            # Convert rotations only when a rotation-dependent metric is requested
            rot_needed = any(m in totals for m in ("iou", "acc25", "acc50", "aoe", "aoe_hist"))
            rot_invalid = False
            gt_rot_quat = None
            pred_rot_quat = None
            if rot_needed:
                try:
                    gt_rot_quat = convert_to_quat(gt_item[2], effective_rot_mode)
                    pred_rot_quat = convert_to_quat(pred_item[2], effective_rot_mode)
                except Exception as exc:
                    rot_invalid = True
                    missing.append(
                        f"line {idx}: invalid rotation for {name} "
                        f"(rot_mode={effective_rot_mode}, gt_rot={gt_item[2]!r}, pred_rot={pred_item[2]!r}); "
                        f"use fallback metrics. error: {exc}"
                    )

            # 1. IoU (0 for invalid rotation/scale, still counted)
            if any(m in totals for m in ("iou", "acc25", "acc50")) and not rot_invalid and not scale_invalid:
                gt_item_quat = (gt_item[0], gt_item[1], gt_rot_quat, gt_item[3], gt_item[4])
                pred_item_quat = (pred_item[0], pred_item[1], pred_rot_quat, pred_item[3], pred_item[4])
                iou_val = compute_iou_pytorch3d(gt_item_quat, pred_item_quat)
            else:
                iou_val = 0.0

            # 2. Accumulate metrics
            aoe_needed = any(m in totals for m in ("aoe", "aoe_hist"))
            if aoe_needed:
                # Invalid rotation gets the worst angle but stays in the statistics
                aoe_val = AOE_MAX_DEG if rot_invalid else quat_angle_deg(gt_rot_quat, pred_rot_quat)
            else:
                aoe_val = None

            _accumulate_pair_metrics(
                totals=totals,
                metric_counts=metric_counts,
                gt_item=gt_item,
                pred_item=pred_item,
                iou_val=iou_val,
                aoe_val=aoe_val,
                scale_clip_min=scale_clip_min,
                scale_clip_max=scale_clip_max,
                scale_valid=not scale_invalid,
                scale_ref_item=gt_item,
            )
            _accumulate_pair_metrics(
                totals=scene_bucket["totals"],
                metric_counts=scene_bucket["metric_counts"],
                gt_item=gt_item,
                pred_item=pred_item,
                iou_val=iou_val,
                aoe_val=aoe_val,
                scale_clip_min=scale_clip_min,
                scale_clip_max=scale_clip_max,
                scale_valid=not scale_invalid,
                scale_ref_item=gt_item,
            )
            if "aoe_hist" in totals and aoe_val is not None and aoe_val > 150:
                large_aoe_items.append((scene_name, name, aoe_val))

            count += 1
            scene_bucket["pair_count"] += 1

    averages = _compute_metric_averages(totals, metric_counts, count)
    for bucket in scene_stats.values():
        bucket["averages"] = _compute_metric_averages(
            bucket["totals"],
            bucket["metric_counts"],
            bucket["pair_count"],
        )

    if parse_errors:
        missing.extend(parse_errors)

    return averages, count, missing, large_aoe_items, metric_counts, scene_stats

def parse_metrics(raw):
    if not raw:
        raw = "ate,rate,aoe,ase,rse,iou,acc25,acc50"
    parts = [p.strip().lower() for p in raw.split(",") if p.strip()]
    if not parts or "all" in parts:
        parts = ["ate", "rate", "aoe", "ase", "rse", "iou", "acc25", "acc50"]
    metrics = []
    unknown = []
    seen = set()
    for p in parts:
        if p not in ALLOWED_METRICS:
            unknown.append(p)
            continue
        canonical = ALLOWED_METRICS[p]
        if canonical not in seen:
            seen.add(canonical)
            metrics.append(canonical)
    if unknown:
        raise ValueError(f"Unknown metrics: {unknown}. Allowed: {sorted(set(ALLOWED_METRICS))}")
    # Always collect histogram when AOE mean is requested — shown in the report automatically
    if "aoe" in metrics and "aoe_hist" not in metrics:
        metrics.append("aoe_hist")
    return metrics

def main():
    parser = argparse.ArgumentParser(description="Compute 3D metrics using PyTorch3D.")
    parser.add_argument(
        "-i", "--input", dest="jsonl", type=Path, required=True,
        help="Path to input JSONL"
    )
    parser.add_argument(
        "-m", "--metrics", dest="metrics", default="ate,rate,aoe,ase,rse,iou,acc25,acc50",
        help="Metrics to compute: ate, rate, aoe, ase, rse, iou, acc25, acc50, aoe_hist"
    )
    parser.add_argument(
        "--no-progress", dest="no_progress", action="store_true", help="Disable progress bar"
    )
    parser.add_argument(
        "--rot-mode", dest="rot_mode", default="axis_angle",
        choices=["quat", "euler", "rot6d", "axis_angle"],
        help="Rotation representation of the predictions: axis_angle (default; the released "
             "data and checkpoints use compact 3-D axis-angle), quat, euler, rot6d"
    )
    parser.add_argument(
        "--scale-clip-min",
        type=float,
        default=DEFAULT_SCALE_CLIP_MIN,
        help="Minimum valid scale for ASE/RSE (default: 1e-4). Set <=0 to disable.",
    )
    parser.add_argument(
        "--scale-clip-max",
        type=float,
        default=DEFAULT_SCALE_CLIP_MAX,
        help="Maximum valid scale for ASE/RSE (default: 10.0). Set <=0 to disable.",
    )
    parser.add_argument(
        "--scene-rank-metric",
        type=str,
        default=None,
        help=(
            "Metric used to rank scenes (worst/best). Supported: "
            "ate, rate, aoe, ase, rse, iou, acc25, acc50. "
            "Default: disabled when not provided."
        ),
    )
    parser.add_argument(
        "--worst-scene-topk",
        type=int,
        default=50,
        help="How many worst scenes to show (default: 50).",
    )
    parser.add_argument(
        "--best-scene-topk",
        type=int,
        default=0,
        help="How many best scenes to show (default: 0 = disabled).",
    )
    parser.add_argument(
        "--min-scene-pairs",
        dest="min_scene_pairs",
        type=int,
        default=2,
        help="Minimum object pairs a scene must have to be included in ranking (default: 2).",
    )
    args = parser.parse_args()

    metrics = parse_metrics(args.metrics)
    scene_rank_metric = _resolve_scene_rank_metric(args.scene_rank_metric, metrics)
    if scene_rank_metric is not None and scene_rank_metric not in metrics:
        metrics.append(scene_rank_metric)

    scale_clip_min = args.scale_clip_min if args.scale_clip_min > 0 else None
    scale_clip_max = args.scale_clip_max if args.scale_clip_max > 0 else None
    input_path = args.jsonl.expanduser().resolve()
    summary_output_path = input_path.parent / f"{input_path.stem}_metrics.txt"
    scenes_output_path = None
    if scene_rank_metric is not None:
        best_topk = args.best_scene_topk
        worst_topk = max(1, args.worst_scene_topk)
        if best_topk > 0:
            scenes_output_path = input_path.parent / f"{input_path.stem}_scenes_by_{scene_rank_metric}_top{best_topk}.txt"
        else:
            scenes_output_path = input_path.parent / f"{input_path.stem}_worst_scenes_by_{scene_rank_metric}_top{worst_topk}.txt"
    else:
        best_topk = 0
        worst_topk = max(1, args.worst_scene_topk)

    print(f"Evaluating {input_path} using PyTorch3D IoU...")
    print(f"Rotation mode: {args.rot_mode}")
    print(f"Scale clip for ASE/RSE: min={scale_clip_min}, max={scale_clip_max}")
    averages, count, missing, _large_aoe_items, metric_counts, scene_stats = evaluate(
        input_path,
        metrics,
        show_progress=not args.no_progress,
        rot_mode=args.rot_mode,
        scale_clip_min=scale_clip_min,
        scale_clip_max=scale_clip_max,
    )

    metrics_report = _build_metrics_report(
        input_path=input_path,
        metrics=metrics,
        rot_mode=args.rot_mode,
        scale_clip_min=scale_clip_min,
        scale_clip_max=scale_clip_max,
        averages=averages,
        count=count,
        metric_counts=metric_counts,
        missing=missing,
    )
    scenes_report = None
    if scene_rank_metric is not None:
        scenes_report = _build_scenes_report(
            scene_stats=scene_stats,
            metrics=metrics,
            worst_metric=scene_rank_metric,
            worst_topk=worst_topk,
            best_topk=best_topk,
            min_pairs=args.min_scene_pairs,
        )

    print()
    print(metrics_report)
    print(f"Summary saved to: {summary_output_path}")
    if scenes_output_path is not None:
        print(f"Scene ranking saved to: {scenes_output_path}")

    summary_output_path.write_text(metrics_report + "\n", encoding="utf-8")
    if scenes_output_path is not None and scenes_report is not None:
        scenes_output_path.write_text(scenes_report + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
