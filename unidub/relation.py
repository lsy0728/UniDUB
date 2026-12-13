"""Residual grounding scorers with and without cross-candidate relations."""
import math

import torch
from torch import nn
from torch.nn import functional as F


class Pointwise(nn.Module):
    def __init__(self, dim, width):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(4 * dim + 5, width),
            nn.GELU(),
            nn.Linear(width, 224),
            nn.GELU(),
            nn.Linear(224, 1),
        )

    def encode(self, unit_feat, text_feat, unit_geom, unit_score):
        u = F.layer_norm(unit_feat, (unit_feat.shape[-1],))
        t = F.layer_norm(text_feat, (text_feat.shape[-1],))[:, None].expand_as(u)
        x = torch.cat((u, t, u * t, (u - t).abs(), unit_geom, unit_score.unsqueeze(-1)), dim=-1)
        return self.net[:4](x)

    def forward(self, unit_feat, text_feat, unit_geom, unit_score, unit_valid):
        h = self.encode(unit_feat, text_feat, unit_geom, unit_score)
        return (unit_score + self.net[4](h).squeeze(-1)).masked_fill(~unit_valid.bool(), -1e9)


def pair_geometry(box):
    center = box[..., :2]
    size = box[..., 2:].clamp_min(1e-6)
    logsize = size.log()
    # Row i is the proposed target, column j is its possible reference object.
    offset = center[:, :, None] - center[:, None, :]
    ratio = (logsize[:, :, None] - logsize[:, None, :]).clamp(-6, 6)
    low, high = center - size / 2, center + size / 2
    inter_wh = (
        torch.minimum(high[:, :, None], high[:, None, :])
        - torch.maximum(low[:, :, None], low[:, None, :])
    ).clamp_min(0)
    inter = inter_wh.prod(-1)
    area = size.prod(-1)
    overlap = inter / (area[:, :, None] + area[:, None, :] - inter).clamp_min(1e-12)
    return torch.cat((offset, ratio, overlap[..., None]), dim=-1)


class Relational(Pointwise):
    def __init__(self, dim, width):
        super().__init__(dim, width)
        d = 32
        self.qkv = nn.Linear(224, 3 * d)
        self.geometry = nn.Sequential(nn.Linear(5, d), nn.GELU(), nn.Linear(d, d))
        self.readout = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, 1))
        nn.init.zeros_(self.readout[-1].weight)
        nn.init.zeros_(self.readout[-1].bias)

    def forward(self, unit_feat, text_feat, unit_geom, unit_score, unit_valid, use_relations=True):
        hidden = self.encode(unit_feat, text_feat, unit_geom, unit_score)
        score = unit_score + self.net[4](hidden).squeeze(-1)
        valid = unit_valid.bool()
        if use_relations:
            q, k, v = self.qkv(hidden).chunk(3, dim=-1)
            geom = self.geometry(pair_geometry(unit_geom))
            logits = ((k[:, None, :, :] + geom) * q[:, :, None, :]).sum(-1) / math.sqrt(q.shape[-1])
            diagonal = torch.eye(score.shape[1], device=score.device, dtype=torch.bool)
            rivals = valid[:, :, None] & valid[:, None, :] & ~diagonal[None]
            weights = torch.softmax(logits.masked_fill(~rivals, -1e9), dim=-1)
            weights = weights.masked_fill(~rivals, 0)
            context = (weights[..., None] * (v[:, None, :, :] + geom)).sum(2)
            correction = self.readout(torch.cat((q, context), dim=-1)).squeeze(-1)
            score = score + correction.masked_fill(~rivals.any(2), 0)
        return score.masked_fill(~valid, -1e9)


def parameter_count(net):
    return sum(p.numel() for p in net.parameters())


class GenericRelational(Relational):
    def __init__(self, dim, width):
        super().__init__(dim, width)
        # Consume identical initialization RNG and retain identical shared layers.
        del self.geometry

    def forward(self, unit_feat, text_feat, unit_geom, unit_score, unit_valid):
        hidden = self.encode(unit_feat, text_feat, unit_geom, unit_score)
        score = unit_score + self.net[4](hidden).squeeze(-1)
        q, k, v = self.qkv(hidden).chunk(3, dim=-1)
        valid = unit_valid.bool()
        rivals = valid[:, :, None] & valid[:, None, :]
        rivals &= ~torch.eye(score.shape[1], device=score.device, dtype=torch.bool)[None]
        logits = (q[:, :, None] * k[:, None]).sum(-1) / math.sqrt(q.shape[-1])
        weights = torch.softmax(logits.masked_fill(~rivals, -1e9), dim=-1).masked_fill(~rivals, 0)
        context = (weights[..., None] * v[:, None]).sum(2)
        residual = self.readout(torch.cat((q, context), dim=-1)).squeeze(-1)
        score = score + residual.masked_fill(~rivals.any(2), 0)
        return score.masked_fill(~valid, -1e9)
