"""Candidate scoring with an auxiliary expression–box match trained alongside the relational scorer."""
import torch
from torch import nn
from torch.nn import functional as F
from .relation import GenericRelational, Relational, Pointwise, parameter_count

KINDS = ("semantic_relation", "semantic_pointwise", "aux_mlp", "generic", "score_only")


class SemanticMatch(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.unit = nn.Sequential(nn.Linear(dim, 64), nn.GELU(), nn.Linear(64, 64))
        self.text = nn.Sequential(nn.Linear(dim, 64), nn.GELU(), nn.Linear(64, 64))
        self.box = nn.Linear(4, 64)

    def forward(self, features, text, boxes):
        cand = F.normalize(self.unit(features) + self.box(boxes), dim=-1)
        expr = F.normalize(self.text(text), dim=-1)
        return 10 * (cand * expr[:, None]).sum(-1)


class CandidateScorer(nn.Module):
    def __init__(self, kind, dim, width):
        super().__init__()
        self.kind = kind
        self.base = (
            GenericRelational(dim, width)
            if kind == "generic"
            else Relational(dim, width)
            if kind == "semantic_relation"
            else Pointwise(dim, width)
        )
        self.aux = (
            nn.Sequential(nn.Linear(224, 64), nn.GELU(), nn.Linear(64, 1))
            if kind == "aux_mlp"
            else SemanticMatch(dim)
        )
        self.alpha = nn.Parameter(torch.zeros(()))

    def forward(
        self, unit_feat, text_feat, unit_geom, unit_score, unit_valid, training_outputs=False
    ):
        if self.kind == "aux_mlp":
            hidden = self.base.encode(unit_feat, text_feat, unit_geom, unit_score)
            native = unit_score + self.base.net[4](hidden).squeeze(-1)
            aux = 10 * torch.tanh(self.aux(hidden).squeeze(-1))
        else:
            native = self.base(unit_feat, text_feat, unit_geom, unit_score, unit_valid)
            aux = self.aux(unit_feat, text_feat, unit_geom)
        mask = ~unit_valid.bool()
        scores = (native + self.alpha * aux).masked_fill(mask, -1e9)
        if training_outputs:
            return scores, aux.masked_fill(mask, -1e9)
        return scores


def build(kind, dim, width):
    if kind not in KINDS:
        raise ValueError(kind)
    if kind == "score_only":
        with torch.random.fork_rng(devices=[]):
            target = parameter_count(CandidateScorer("semantic_relation", dim, width))
        return ScoreOnly(round((target - 14915) / 261))
    if kind not in ("semantic_relation", "generic"):
        target = parameter_count(CandidateScorer("semantic_relation", dim, width))
        size = parameter_count(CandidateScorer(kind, dim, width))
        width += round((target - size) / (4 * dim + 230))
    return CandidateScorer(kind, dim, width)


def objective(score, aux, iou, valid):
    q = iou.masked_fill(~valid.bool(), -1e9)
    distribution = F.softmax(20 * q, dim=1)
    return (
        F.cross_entropy(score, q.argmax(1))
        - (distribution * F.log_softmax(aux, dim=1)).sum(1).mean()
    )


FEATURES = (
    "native_score",
    "within_pool_z",
    "fraction_strictly_higher",
    "gap_from_max",
    "gap_from_min",
    "valid_fraction",
    "sorted_scores[10]",
    "sorted_z[10]",
    "sorted_valid[10]",
)


def score_features(score, valid):
    valid = valid.bool()
    count = valid.sum(1, keepdim=True)
    safe = score.masked_fill(~valid, 0)
    mean = safe.double().sum(1, keepdim=True) / count
    centered = (score.double() - mean).masked_fill(~valid, 0)
    sd = (centered.square().sum(1, keepdim=True) / count).sqrt().clamp_min(1e-6)
    z = centered / sd
    ordered = score.masked_fill(~valid, -float("inf")).sort(dim=1, descending=True).values
    ordered_valid = torch.arange(score.shape[1], device=score.device)[None] < count
    ordered = ordered.masked_fill(~ordered_valid, 0)
    ordered_z = ((ordered.double() - mean) / sd).masked_fill(~ordered_valid, 0)
    higher = ((score[:, None, :] > score[:, :, None]) & valid[:, None, :]).sum(-1)
    rank = higher / (count - 1).clamp_min(1)
    high = score.masked_fill(~valid, -float("inf")).max(1, keepdim=True).values
    low = score.masked_fill(~valid, float("inf")).min(1, keepdim=True).values
    own = torch.stack(
        (safe, z, rank, score - high, score - low, (count / score.shape[1]).expand_as(score)),
        dim=-1,
    )
    context = torch.cat((ordered, ordered_z, ordered_valid.float()), 1)
    x = torch.cat((own, context[:, None].expand(-1, score.shape[1], -1)), dim=-1)
    return x.masked_fill(~valid[..., None], 0).float()


class ScoreOnly(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(36, width), nn.GELU(), nn.Linear(width, 224), nn.GELU()
        )
        self.readout = nn.Linear(224, 1)
        self.aux = nn.Sequential(nn.Linear(224, 64), nn.GELU(), nn.Linear(64, 1))
        self.alpha = nn.Parameter(torch.zeros(()))

    def forward(self, unit_score, unit_valid, training_outputs=False, **unused):
        score, valid = unit_score, unit_valid
        if score.shape[1] != 10:
            raise ValueError("Score-only requires K=10")
        x = score_features(score, valid)
        hidden = self.encoder(x)
        aux = 10 * torch.tanh(self.aux(hidden).squeeze(-1))
        full = score + self.readout(hidden).squeeze(-1) + self.alpha * aux
        if not training_outputs:
            return full.masked_fill(~valid, -1e9)
        return full.masked_fill(~valid, -1e9), aux.masked_fill(~valid, -1e9)
