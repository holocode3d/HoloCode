#!/usr/bin/env python3
"""CLI entry point for 3D layout metrics on predicted ``create(...)`` scene code.

The implementation lives in the ``eval/`` package:
  - ``eval/parser.py``: ``create(...)`` parsing and JSONL row extraction
  - ``eval/geometry.py``: 3D oriented bounding box corners and PyTorch3D IoU
  - ``eval/metrics.py``: ATE/RATE/AOE/ASE/RSE math, scale sanitization, accumulators
  - ``eval/reporting.py``: overall summary and per-scene ranking reports
  - ``eval/runner.py``: evaluation loop and CLI
  - ``eval/rotation_utils.py``: rotation conversions to quaternion

Usage:
    python codes/eval_metrics.py -i outputs/result.jsonl \
        -m ate,aoe,ase,rate,rse,iou,acc25,acc50,aoe_hist --rot-mode axis_angle

Results are written next to the input as ``<stem>_metrics*.txt``.
See ``scripts/eval_layout.sh``.
"""
import sys
from pathlib import Path

# Ensure project root is in sys.path so that `eval.*` sub-packages are importable
# whether this script is run directly (python codes/eval_metrics.py) or as a module.
_project_root = str(Path(__file__).resolve().parents[1])
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

# Backward-compatible re-exports for callers importing from `codes.eval_metrics`.
from eval.geometry import (  # noqa: E402, F401
    compute_iou_pytorch3d,
    get_bbox_corners,
)
from eval.metrics import (  # noqa: E402, F401
    ALLOWED_METRICS,
    AOE_BIN_SIZE_DEG,
    AOE_MAX_DEG,
    DEFAULT_SCALE_CLIP_MAX,
    DEFAULT_SCALE_CLIP_MIN,
    LOWER_IS_WORSE_METRICS,
    RANKABLE_SCENE_METRICS,
    _accumulate_failure_metrics,
    _accumulate_pair_metrics,
    _align_scale_pair,
    _broadcast_seq,
    _coerce_scale_scalar,
    _compute_metric_averages,
    _failure_ase,
    _failure_ate,
    _get_scene_bucket,
    _init_metric_storage,
    _parse_scale_scalar,
    _resolve_scene_rank_metric,
    _sanitize_scale_seq,
    _to_scale_seq,
    l2,
    normalize_quat,
    parse_metrics,
    quat_angle_deg,
    relative_scale_err,
    relative_translation_err,
    scale_err,
    to_seq,
)
from eval.parser import (  # noqa: E402, F401
    CREATE,
    _extract_image_path_from_item,
    _iter_parse_lines,
    _resolve_match_key,
    _scene_name_from_row,
    _strip_think_content,
    create_eval,
    ensure_bpy,
    extract_gt_text,
    load_create,
    parse_block,
)
from eval.reporting import (  # noqa: E402, F401
    _build_metrics_report,
    _build_scenes_report,
    _compute_group_averages,
    _format_metric_value,
)
from eval.rotation_utils import (  # noqa: E402, F401
    _to_float_seq,
    convert_to_quat,
)
from eval.runner import (  # noqa: E402, F401
    build_parser,
    evaluate,
    main,
)


if __name__ == "__main__":
    main()
