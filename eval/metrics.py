"""3D layout metric definitions, scale sanitization, and accumulators."""
import ast
import math
import re

import numpy as np
import torch


# ==========================================
# Constants & metric registry
# ==========================================
DEFAULT_SCALE_CLIP_MIN = 1e-4
DEFAULT_SCALE_CLIP_MAX = 10.0

AOE_BIN_SIZE_DEG = 30
AOE_MAX_DEG = 180

ALLOWED_METRICS = {
    "loc": "ate", "rot": "aoe", "scale": "ase",
    "ate": "ate", "aoe": "aoe", "ase": "ase",
    "iou": "iou", "box_iou": "iou",
    "acc25": "acc25", "acc50": "acc50",
    "aoe_hist": "aoe_hist", "aoe_dist": "aoe_hist", "aoe_distribution": "aoe_hist",
    "rate": "rate", "rel_ate": "rate", "relative_ate": "rate",
    "rse": "rse", "rel_ase": "rse", "relative_ase": "rse",
}

RANKABLE_SCENE_METRICS = {"ate", "rate", "aoe", "ase", "rse", "iou", "acc25", "acc50"}
LOWER_IS_WORSE_METRICS = {"iou", "acc25", "acc50"}


# ==========================================
# Vector, scale, and quaternion error math
# ==========================================
def l2(a, b):
    return math.sqrt(sum((float(x) - float(y)) ** 2 for x, y in zip(a, b)))


def to_seq(val):
    return tuple(val) if isinstance(val, (list, tuple)) else (float(val),)


def _coerce_scale_scalar(val, default=1.0):
    """Convert scale-like value to a finite real scalar.

    Handles complex hallucinations such as ``0.5J`` gracefully.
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
    """Relative translation error: ``|pred - gt| / |gt|``."""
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
    """Relative scale error: ``|pred - gt| / |gt|``."""
    abs_err = scale_err(gt_scale, pred_scale, scale_min=scale_min, scale_max=scale_max)
    gt_seq, _ = _align_scale_pair(gt_scale, pred_scale, scale_min=scale_min, scale_max=scale_max)
    gt_norm = math.sqrt(sum(v * v for v in gt_seq))
    return abs_err / gt_norm if gt_norm > 1e-6 else abs_err


# ==========================================
# Failure penalties & metric accumulators
# ==========================================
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


# ==========================================
# Metric name resolution
# ==========================================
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
