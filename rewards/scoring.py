"""Parsing, ground-truth extraction, and per-sample 3D reward scoring."""
import math
import re
import warnings
from typing import Dict, List, Optional, Tuple

from rewards.geometry import (
    DEFAULT_SCALE_CLIP_MAX,
    DEFAULT_SCALE_CLIP_MIN,
    GeometryUtils,
    _align_scale_pair,
    _detect_rot_mode,
    convert_to_quat,
)

CREATE_CALL_CANDIDATE_RE = re.compile(r"\bcreate\w*\s*\(", re.IGNORECASE)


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
    """Parse a model output string and collect all ``create()`` calls.

    Returns:
        Dict[str, Tuple]: ``{match_key: (name, loc, rot, scale, des)}``
    """
    if text is None:
        return {}
    if not isinstance(text, str):
        text = str(text)
    if not text.strip():
        return {}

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
    """Evaluate every candidate ``create*()`` line and return the fraction that
    executes successfully, in ``[0.0, 1.0]``.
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
    """Compare prediction and GT for one sample and return all metrics.

    Returns:
        Dict with keys: ``iou``, ``rse``, ``aoe``, ``rate``, ``raoe``, ``acc25``, ``acc50``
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

    return {k: sum(v) / len(v) for k, v in metrics.items()}


def extract_ground_truth(solution: Optional[List[str]], kwargs: dict, batch_size: int) -> List[Optional[str]]:
    """Extract ground truth from the supported data formats:
    1. ``solution`` field (standard GRPO)
    2. ``labels`` / ``answer`` / ``response`` fields
    3. ``messages`` (last assistant turn)
    """
    if solution is not None:
        return solution

    for key in ["labels", "answer", "response"]:
        if key in kwargs and kwargs[key] is not None:
            return kwargs[key]

    if "messages" in kwargs:
        messages_list = kwargs["messages"]
        gt_list = []
        for messages in messages_list:
            if isinstance(messages, list):
                for msg in reversed(messages):
                    if msg.get("role") == "assistant":
                        gt_list.append(msg.get("content", ""))
                        break
                else:
                    gt_list.append(None)
            else:
                gt_list.append(None)
        return gt_list

    return [None] * batch_size
