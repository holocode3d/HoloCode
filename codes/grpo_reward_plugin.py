"""GRPO reward plugin entry point for 3D scene layout generation (ms-swift >= 3.11).

The implementation lives in the ``rewards/`` package (reusing ``eval/rotation_utils.py``):
  - ``rewards/geometry.py``: 3D box geometry, scale alignment, rotation utilities
  - ``rewards/scoring.py``: ``create(...)`` parsing, GT extraction, per-sample scoring
  - ``rewards/orms.py``: ms-swift ``ORM`` reward classes and registration

Registered reward names:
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
import sys
from pathlib import Path

# Ensure project root is on sys.path when loaded dynamically via `--external_plugins`.
_project_root = str(Path(__file__).resolve().parents[1])
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

# Backward-compatible re-exports for callers importing from `codes.grpo_reward_plugin`.
from rewards.geometry import (  # noqa: E402, F401
    DEFAULT_SCALE_CLIP_MAX,
    DEFAULT_SCALE_CLIP_MIN,
    ROT_MODE,
    GeometryUtils,
    _align_scale_pair,
    _broadcast_seq,
    _detect_rot_mode,
    _infer_rot_mode_by_dim,
    _normalize_quat_tuple,
    _sanitize_scale_seq,
    _to_float_seq,
    _to_scale_seq,
    axis_angle_to_quat,
    convert_to_quat,
    euler_to_quat,
    mat3_to_quat,
    rot6d_to_quat,
)
from rewards.orms import (  # noqa: E402, F401
    ORM,
    REWARD_REGISTRY,
    Acc25_3DReward,
    Acc50_3DReward,
    AOE3DReward,
    Combined3DReward,
    Format3DReward,
    IoU3DReward,
    RAOE3DReward,
    RATE3DReward,
    RSE3DReward,
    orms,
    register_rewards,
)
from rewards.scoring import (  # noqa: E402, F401
    CREATE_CALL_CANDIDATE_RE,
    _append_metrics,
    _create_eval,
    _empty_metrics,
    _prepare_quat_pair,
    _resolve_match_key,
    compute_executable_format_reward,
    compute_iou_for_sample,
    compute_metrics_for_sample,
    extract_ground_truth,
    parse_output,
)

register_rewards(orms)
