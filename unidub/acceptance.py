"""OOF outcome fitting, paired decision features and validation-only calibration."""
import hashlib
import numpy as np
import torch
from torch.nn import functional as F


def npy(x):
    return x.detach().cpu().numpy()


def image_fold(value):
    return int.from_bytes(hashlib.sha256(value.encode()).digest()[:8], "big") % 3


def fit_linear(x, y, classes):
    # No event reweighting. Fit and store OOF-only standardization and ridge coefficients.
    mean, sd = x.mean(0, dtype=np.float64), x.std(0, dtype=np.float64).clip(0.0001)
    z = torch.from_numpy(((x - mean) / sd).clip(-8, 8))
    target = torch.from_numpy(y).long()
    w = torch.zeros(z.shape[1], classes, dtype=z.dtype, requires_grad=True)
    bias = torch.zeros(classes, dtype=z.dtype, requires_grad=True)
    opt = torch.optim.LBFGS([w, bias], max_iter=150, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        obj = F.cross_entropy(z @ w + bias, target) + 0.003 * w.square().sum()
        obj.backward()
        return obj

    opt.step(closure)
    return dict(mean=mean, sd=sd, w=npy(w), bias=npy(bias))


def predict(linear, x):
    z = ((x - linear["mean"]) / linear["sd"]).clip(-8, 8)
    logits = z @ linear["w"] + linear["bias"]
    return logits[:, 1] - logits[:, 2 if logits.shape[1] == 3 else 0]


def curve(s, h, b, y):
    active = np.flatnonzero(h != b)
    order = active[np.argsort(-s[active], kind="stable")]
    end = np.flatnonzero(np.r_[s[order][:-1] != s[order][1:], True]) if len(order) else []
    return s[order][end], np.cumsum(y[order] == 1)[end], np.cumsum(y[order] == 2)[end]


def cutoff(s, h, b, y, budget):
    levels, rescue, damage = curve(s, h, b, y)
    ok = np.flatnonzero((damage <= budget * len(h)) & (rescue > damage))
    if not len(ok):
        return float("inf")
    best = ok[np.argmax((rescue - damage)[ok])]
    return float(levels[best])


def outcome(q, h, p):
    idx = np.arange(len(h))
    yh, yp = q[idx, h] >= 0.5, q[idx, p] >= 0.5
    return np.select([~yh & yp, yh & ~yp], [1, 2], default=0)


def fit_utility(x, labels):
    mean = x.mean(0, dtype=np.float64)
    sd = x.std(0, dtype=np.float64).clip(0.0001)
    z = ((x - mean) / sd).clip(-8, 8)
    target = (labels == 1).astype(float) - (labels == 2)
    design = np.c_[z, np.ones(len(z))]
    penalty = np.diag(np.r_[np.full(z.shape[1], 0.003), 0])
    weight = np.linalg.solve(design.T @ design / len(z) + penalty, design.T @ target / len(z))
    gradient = design.T @ (design @ weight - target) / len(z) + penalty @ weight
    assert np.abs(gradient).max() < 1e-8
    return dict(mean=mean, sd=sd, w=weight[:-1], bias=weight[-1])


def select(s, h, p, cut):
    return np.where((h != p) & (s >= cut), p, h)


@torch.no_grad()
def pair_features(d, model):
    """Columns 0:10 describe the decision pair. Columns 10:16 describe the two branches."""
    s = d["unit_score"].masked_fill(~d["unit_valid"], -1e9)
    v = d["unit_valid"]
    geom = d["unit_geom"]
    h = s.argmax(1)
    i = torch.arange(len(s), device=s.device)
    f, a = model(**d, training_outputs=True)
    b = (f - model.alpha * a).masked_fill(~v, -1e9)
    p = f.argmax(1)
    b0, b1 = geom[i, h], geom[i, p]
    w0, w1 = b0[:, 2:].clamp_min(1e-7), b1[:, 2:].clamp_min(1e-7)
    area0, area1 = w0.prod(1), w1.prod(1)
    lo = torch.maximum(b0[:, :2] - w0 / 2, b1[:, :2] - w1 / 2)
    hi = torch.minimum(b0[:, :2] + w0 / 2, b1[:, :2] + w1 / 2)
    inter = (hi - lo).clamp_min(0).prod(1)
    count = v.sum(1)

    def margin(t):
        if t.shape[1] == 1:
            return torch.zeros_like(t[:, 0])
        top = t.topk(2, dim=1).values
        return torch.where(count > 1, top[:, 0] - top[:, 1], torch.zeros_like(top[:, 0]))

    prob = a.softmax(1)
    x = (
        torch.stack(
            [
                f[i, p] - f[i, h],
                margin(f),
                s[i, h] - s[i, p],
                margin(s),
                s[i, h],
                s[i, p],
                ((s > s[i, p, None]) & v).sum(1),
                inter / (area0 + area1 - inter).clamp_min(1e-12),
                (b0[:, :2] - b1[:, :2]).norm(dim=1),
                (area1 / area0).log(),
                a[i, p] - a[i, h],
                margin(a),
                b[i, p] - b[i, h],
                margin(b),
                -(prob * prob.clamp_min(1e-12).log()).sum(1) / count.clamp_min(2).float().log(),
                (a.argmax(1) == b.argmax(1)).float(),
            ],
            1,
        )
        .cpu()
        .numpy()
    )
    return x, npy(h), npy(p)
