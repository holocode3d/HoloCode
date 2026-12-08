"""Report formatting for overall 3D layout metrics and per-scene rankings."""
import math

from eval.metrics import (
    AOE_BIN_SIZE_DEG,
    AOE_MAX_DEG,
    LOWER_IS_WORSE_METRICS,
    RANKABLE_SCENE_METRICS,
)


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
    """Compute weighted-average metrics across a slice of ``(scene_name, bucket)`` pairs."""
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
