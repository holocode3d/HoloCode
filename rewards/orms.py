"""ms-swift ORM reward classes and registration for 3D layout GRPO."""
from typing import List, Optional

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

from rewards.scoring import (
    compute_executable_format_reward,
    compute_iou_for_sample,
    compute_metrics_for_sample,
    extract_ground_truth,
)


class _Base3DReward(ORM):
    """Shared batch loop for ground-truth-compared 3D layout rewards."""

    def _score_sample(self, pred: str, gt: str) -> float:
        raise NotImplementedError

    def __call__(self, completions: List[str], solution: Optional[List[str]] = None, **kwargs) -> List[float]:
        gt_list = extract_ground_truth(solution, kwargs, len(completions))
        return [
            0.0 if gt is None else self._score_sample(pred, gt)
            for pred, gt in zip(completions, gt_list)
        ]


class IoU3DReward(_Base3DReward):
    """3D IoU reward in [0.0, 1.0] (higher is better)."""

    def _score_sample(self, pred: str, gt: str) -> float:
        return compute_iou_for_sample(pred, gt)


class RSE3DReward(_Base3DReward):
    """Relative Scale Error reward: max(0, 1 - rse)."""

    def _score_sample(self, pred: str, gt: str) -> float:
        return max(0.0, 1.0 - compute_metrics_for_sample(pred, gt)["rse"])


class AOE3DReward(_Base3DReward):
    """Absolute Orientation Error reward: max(0, 1 - deg / 180)."""

    def _score_sample(self, pred: str, gt: str) -> float:
        return max(0.0, 1.0 - (compute_metrics_for_sample(pred, gt)["aoe"] / 180.0))


class RAOE3DReward(_Base3DReward):
    """Relative Orientation Error reward: max(0, 1 - raoe), where
    RAOE = angle_diff / gt_angle_from_identity.
    """

    def _score_sample(self, pred: str, gt: str) -> float:
        return max(0.0, 1.0 - compute_metrics_for_sample(pred, gt)["raoe"])


class RATE3DReward(_Base3DReward):
    """Relative Translation Error reward: max(0, 1 - rate)."""

    def _score_sample(self, pred: str, gt: str) -> float:
        return max(0.0, 1.0 - compute_metrics_for_sample(pred, gt)["rate"])


class Acc25_3DReward(_Base3DReward):
    """Accuracy@0.25 reward: fraction of objects with IoU >= 0.25."""

    def _score_sample(self, pred: str, gt: str) -> float:
        return compute_metrics_for_sample(pred, gt)["acc25"]


class Acc50_3DReward(_Base3DReward):
    """Accuracy@0.50 reward: fraction of objects with IoU >= 0.50."""

    def _score_sample(self, pred: str, gt: str) -> float:
        return compute_metrics_for_sample(pred, gt)["acc50"]


class Format3DReward(ORM):
    """Format reward: fraction of create() lines that execute successfully."""

    def __call__(self, completions: List[str], **kwargs) -> List[float]:
        return [compute_executable_format_reward(completion) for completion in completions]


class Combined3DReward(_Base3DReward):
    """Optional combined reward: weighted mean of IoU, RSE, RAOE, RATE and
    format rewards (relative errors).
    """

    def __init__(self, iou_weight=1.0, rse_weight=1.0, raoe_weight=1.0, rate_weight=1.0, format_weight=0.1):
        self.iou_weight = iou_weight
        self.rse_weight = rse_weight
        self.raoe_weight = raoe_weight
        self.rate_weight = rate_weight
        self.format_weight = format_weight

    def _score_sample(self, pred: str, gt: str) -> float:
        m = compute_metrics_for_sample(pred, gt)

        iou_r = m["iou"]
        rse_r = max(0.0, 1.0 - m["rse"])
        raoe_r = max(0.0, 1.0 - m["raoe"])
        rate_r = max(0.0, 1.0 - m["rate"])
        format_r = compute_executable_format_reward(pred)

        total = (
            self.iou_weight * iou_r
            + self.rse_weight * rse_r
            + self.raoe_weight * raoe_r
            + self.rate_weight * rate_r
            + self.format_weight * format_r
        )
        total_weight = self.iou_weight + self.rse_weight + self.raoe_weight + self.rate_weight + self.format_weight
        return total / total_weight


REWARD_REGISTRY = {
    "iou_3d": IoU3DReward,
    "rse_3d": RSE3DReward,
    "aoe_3d": AOE3DReward,
    "raoe_3d": RAOE3DReward,
    "rate_3d": RATE3DReward,
    "acc25_3d": Acc25_3DReward,
    "acc50_3d": Acc50_3DReward,
    "format_3d": Format3DReward,
    "combined_3d": Combined3DReward,
}


def register_rewards(registry=None):
    """Register all 3D layout GRPO rewards into ms-swift's ORM registry."""
    target = orms if registry is None else registry
    target.update(REWARD_REGISTRY)
    return target
