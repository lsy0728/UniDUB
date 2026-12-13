"""Geometry utilities for normalized cxcywh decision units."""


import torch


def cxcywh_to_xyxy(box: torch.Tensor) -> torch.Tensor:
    """Convert normalized cxcywh boxes to xyxy.

    Supports [..., 4]. Width/height are clamped only in area-related functions,
    not here, so gradients remain simple.
    """
    cx, cy, w, h = box.unbind(-1)
    x1 = cx - 0.5 * w
    y1 = cy - 0.5 * h
    x2 = cx + 0.5 * w
    y2 = cy + 0.5 * h
    return torch.stack([x1, y1, x2, y2], dim=-1)


def box_area_xyxy(box: torch.Tensor) -> torch.Tensor:
    wh = (box[..., 2:] - box[..., :2]).clamp_min(0.0)
    return wh[..., 0] * wh[..., 1]


def aligned_iou_cxcywh(unit_geom: torch.Tensor, gt_geom: torch.Tensor) -> torch.Tensor:
    """IoU between [B,K,4] unit boxes and [B,4] gt boxes.

    Returns [B,K].
    """
    if unit_geom.ndim != 3 or unit_geom.size(-1) != 4:
        raise ValueError(f"unit_geom must be [B,K,4], got {tuple(unit_geom.shape)}")
    if gt_geom.ndim != 2 or gt_geom.size(-1) != 4:
        raise ValueError(f"gt_geom must be [B,4], got {tuple(gt_geom.shape)}")

    u = cxcywh_to_xyxy(unit_geom)
    g = cxcywh_to_xyxy(gt_geom).unsqueeze(1)  # [B,1,4]

    lt = torch.maximum(u[..., :2], g[..., :2])
    rb = torch.minimum(u[..., 2:], g[..., 2:])
    wh = (rb - lt).clamp_min(0.0)
    inter = wh[..., 0] * wh[..., 1]  # [B,K]

    area_u = box_area_xyxy(u)  # [B,K]
    area_g = box_area_xyxy(g)  # [B,1]
    union = (area_u + area_g - inter).clamp_min(1e-8)
    return inter / union
