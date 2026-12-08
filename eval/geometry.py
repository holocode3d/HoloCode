"""3D oriented bounding box geometry and PyTorch3D IoU computation."""
import math

import torch


def _import_pytorch3d():
    from pytorch3d.ops import box3d_overlap
    from pytorch3d.transforms import quaternion_to_matrix

    return box3d_overlap, quaternion_to_matrix


def get_bbox_corners(loc, rot, scale):
    """Convert ``(loc, rot, scale)`` to a ``(1, 8, 3)`` tensor of box corners.

    PyTorch3D ``box3d_overlap`` requires a specific corner order to define faces.
    """
    _, quaternion_to_matrix = _import_pytorch3d()

    loc = torch.tensor(loc, dtype=torch.float32)

    if scale is None:
        scale = torch.ones(3)
    else:
        scale = torch.tensor(scale, dtype=torch.float32)

    # Clamp every scale component to >= 1e-4 so flat objects (rugs, paintings)
    # do not trigger "Planes have zero areas" in box3d_overlap.
    scale = torch.clamp(scale, min=1e-4)

    rot = torch.tensor(rot, dtype=torch.float32)  # (w, x, y, z)

    # 1. Unit cube corners (PyTorch3D order)
    unit_corners = torch.tensor([
        [-0.5, -0.5, -0.5], [ 0.5, -0.5, -0.5], [ 0.5,  0.5, -0.5], [-0.5,  0.5, -0.5],
        [-0.5, -0.5,  0.5], [ 0.5, -0.5,  0.5], [ 0.5,  0.5,  0.5], [-0.5,  0.5,  0.5],
    ], dtype=torch.float32)  # (8, 3)

    # 2. Scale
    if scale.numel() == 1:
        corners = unit_corners * scale
    else:
        corners = unit_corners * scale.view(1, 3)

    # 3. Rotate
    R = quaternion_to_matrix(rot)  # (3, 3)
    corners = corners @ R.T  # (8, 3)

    # 4. Translate
    corners = corners + loc.view(1, 3)

    return corners.unsqueeze(0)  # (1, 8, 3)


def compute_iou_pytorch3d(gt_tuple, pred_tuple):
    """Compute exact oriented-box 3D IoU using PyTorch3D."""
    box3d_overlap, _ = _import_pytorch3d()
    try:
        _, gloc, grot, gscale, _ = gt_tuple
        _, ploc, prot, pscale, _ = pred_tuple

        box_gt = get_bbox_corners(gloc, grot, gscale)
        box_pred = get_bbox_corners(ploc, prot, pscale)

        _, iou = box3d_overlap(box_gt, box_pred)
        iou = iou.item()
        # Huge coordinates overflow float32 and can yield NaN; one NaN would
        # turn the dataset mIoU into NaN, so score such boxes as 0.
        return iou if math.isfinite(iou) else 0.0
    except Exception:
        # Degenerate geometry etc.: return 0.0 instead of aborting
        return 0.0
