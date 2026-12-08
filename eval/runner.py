"""Core evaluation loop and CLI entry point for 3D layout metrics."""
import argparse
import json
import math
from pathlib import Path

from eval.geometry import compute_iou_pytorch3d
from eval.metrics import (
    AOE_MAX_DEG,
    DEFAULT_SCALE_CLIP_MAX,
    DEFAULT_SCALE_CLIP_MIN,
    _accumulate_failure_metrics,
    _accumulate_pair_metrics,
    _align_scale_pair,
    _compute_metric_averages,
    _get_scene_bucket,
    _init_metric_storage,
    _resolve_scene_rank_metric,
    parse_metrics,
    quat_angle_deg,
)
from eval.parser import (
    _scene_name_from_row,
    extract_gt_text,
    parse_block,
)
from eval.reporting import (
    _build_metrics_report,
    _build_scenes_report,
)
from eval.rotation_utils import (
    _to_float_seq,
    convert_to_quat,
)


def _record_failure(
    *,
    totals,
    metric_counts,
    scene_bucket,
    ref_item,
    scale_clip_min,
    scale_clip_max,
    scene_name,
    obj_name,
    large_aoe_items,
):
    """Accumulate one missing/extra object failure into global and scene buckets."""
    aoe_item = _accumulate_failure_metrics(
        totals=totals,
        metric_counts=metric_counts,
        ref_item=ref_item,
        scale_clip_min=scale_clip_min,
        scale_clip_max=scale_clip_max,
        aoe_hist_name=(scene_name, obj_name),
    )
    if aoe_item is not None:
        large_aoe_items.append(aoe_item)
    _accumulate_failure_metrics(
        totals=scene_bucket["totals"],
        metric_counts=scene_bucket["metric_counts"],
        ref_item=ref_item,
        scale_clip_min=scale_clip_min,
        scale_clip_max=scale_clip_max,
    )
    scene_bucket["pair_count"] += 1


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
            _record_failure(
                totals=totals,
                metric_counts=metric_counts,
                scene_bucket=scene_bucket,
                ref_item=gt.get(name),
                scale_clip_min=scale_clip_min,
                scale_clip_max=scale_clip_max,
                scene_name=scene_name,
                obj_name=name,
                large_aoe_items=large_aoe_items,
            )
            count += 1

        # Extra predicted objects (miss_gt) also count as failures
        for name in miss_gt:
            _record_failure(
                totals=totals,
                metric_counts=metric_counts,
                scene_bucket=scene_bucket,
                ref_item=pred.get(name),
                scale_clip_min=scale_clip_min,
                scale_clip_max=scale_clip_max,
                scene_name=scene_name,
                obj_name=name,
                large_aoe_items=large_aoe_items,
            )
            count += 1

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


def build_parser():
    parser = argparse.ArgumentParser(description="Compute 3D metrics using PyTorch3D.")
    parser.add_argument(
        "-i", "--input", dest="jsonl", type=Path, required=True,
        help="Path to input JSONL",
    )
    parser.add_argument(
        "-m", "--metrics", dest="metrics", default="ate,rate,aoe,ase,rse,iou,acc25,acc50",
        help="Metrics to compute: ate, rate, aoe, ase, rse, iou, acc25, acc50, aoe_hist",
    )
    parser.add_argument(
        "--no-progress", dest="no_progress", action="store_true",
        help="Disable progress bar",
    )
    parser.add_argument(
        "--rot-mode", dest="rot_mode", default="axis_angle",
        choices=["quat", "euler", "rot6d", "axis_angle"],
        help=(
            "Rotation representation of the predictions: axis_angle (default; the released "
            "data and checkpoints use compact 3-D axis-angle), quat, euler, rot6d"
        ),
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
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)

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
