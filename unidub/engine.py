"""Scorer training, cross-fitted acceptance and GT-free deployment."""
import json
from pathlib import Path
import numpy as np
import torch
from .data import WIDTHS
from .training import fit, KEYS
from .model import build
from .acceptance import (
    npy,
    image_fold,
    pair_features,
    fit_linear,
    fit_utility,
    predict,
    cutoff,
    select,
    outcome,
)

POLICIES = ("pair16", "pair10", "utility", "margin", "direct")


def pairs(net, data, idx=None):
    net.eval()
    device = data["unit_score"].device
    if idx is None:
        idx = torch.arange(len(data["unit_score"]))
    batches = []
    for batch in idx.split(512):
        batch = batch.to(device)
        batches.append(pair_features({k: data[k][batch] for k in KEYS}, net))
    return tuple(np.concatenate(chunks) for chunks in zip(*batches))


def cross_fit(train, images, kind, width, epochs):
    folds = np.array([image_fold(i) for i in images])
    if len(np.unique(folds)) != 3:
        raise ValueError("Training requires three populated image folds")
    xs, ys = [], []
    for f in range(3):
        held = torch.from_numpy(np.flatnonzero(folds == f))
        rest = torch.from_numpy(np.flatnonzero(folds != f))
        net, _ = fit(kind, train, rest, 113 + f, width, epochs=epochs)
        x, h, p = pairs(net, train, held)
        y = outcome(npy(train["iou"])[held.numpy()], h, p)
        xs.append(x[h != p])
        ys.append(y[h != p])
        print(f"OOF fold {f}: {len(ys[-1])} disagreements", flush=True)
    return np.concatenate(xs), np.concatenate(ys)


def fit_head(policy, x, y):
    if policy in ("direct", "margin") or not len(y):
        return {}
    if policy == "utility":
        return fit_utility(x, y)
    return fit_linear(x[:, :10] if policy == "pair10" else x, y, 3)


def evidence(policy, head, x):
    if policy == "direct":
        return np.ones(len(x))
    if policy == "margin":
        return x[:, 0]
    if not head:
        return np.zeros(len(x))
    if policy == "utility":
        return ((x - head["mean"]) / head["sd"]).clip(-8, 8) @ head["w"] + head["bias"]
    return predict(head, x[:, :10] if policy == "pair10" else x)


def calibrate(policy, head, x, h, p, q, budget):
    if policy == "direct":
        return 0.0
    if not head and policy != "margin":
        return float("inf")
    return cutoff(evidence(policy, head, x), h, p, outcome(q, h, p), budget)


def train_run(tr, va, images, folder, host, kind, policy, depth, seeds, epochs, budget):
    folder = Path(folder)
    folder.mkdir(exist_ok=False, parents=True)
    dim = tr["unit_feat"].shape[-1]
    width = WIDTHS[dim]
    config = dict(
        host=host,
        kind=kind,
        dim=dim,
        width=width,
        depth=depth,
        epochs=epochs,
        policy=policy,
        budget=budget,
        runs={},
    )
    head = {}
    if policy not in ("direct", "margin"):
        x, y = cross_fit(tr, images, kind, width, epochs)
        head = fit_head(policy, x, y)
        config["oof_disagreements"] = len(y)
    np.savez(folder / "head.npz", **head)
    for seed in seeds:
        net, hist = fit(kind, tr, torch.arange(len(images)), seed, width, va, epochs)
        x, h, p = pairs(net, va)
        cut = calibrate(policy, head, x, h, p, npy(va["iou"]), budget)
        config["runs"][str(seed)] = dict(
            threshold=cut if np.isfinite(cut) else None,
            best_epoch=1 + hist.index(max(hist)),
            val_history=hist,
        )
        torch.save({k: v.cpu() for k, v in net.state_dict().items()}, folder / f"{seed}.pt")
        print(
            f"seed {seed} | selected epoch {1+hist.index(max(hist))} | threshold {cut}", flush=True
        )
    (folder / "run.json").write_text(
        json.dumps(config, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )
    return config


def restore(folder, cfg, seed, device):
    net = build(cfg["kind"], cfg["dim"], cfg["width"])
    net.load_state_dict(
        torch.load(Path(folder) / f"{int(seed)}.pt", map_location="cpu", weights_only=True)
    )
    with np.load(Path(folder) / "head.npz", allow_pickle=False) as z:
        head = dict(z)
    cut = cfg["runs"][str(seed)]["threshold"]
    return net.to(device).eval(), head, float("inf") if cut is None else cut


def decide(net, data, policy, head, cut):
    x, h, p = pairs(net, data)
    d = evidence(policy, head, x)
    o = select(d, h, p, cut)
    box = npy(data["unit_geom"])[np.arange(len(h)), o]
    return dict(native=h, challenger=p, selected=o, box=box, evidence=x, acceptance_score=d)
