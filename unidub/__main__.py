"""Command-line entry point. See README.md for cache preparation."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from .data import load, HOSTS
from .model import KINDS
from .engine import POLICIES, train_run, restore, decide
from .metrics import metrics
from .acceptance import npy


def main():
    parser = argparse.ArgumentParser(prog="python -m unidub")
    modes = parser.add_subparsers(dest="mode", required=True)
    tr = modes.add_parser("train")
    tr.add_argument("--host", choices=HOSTS, required=True)
    tr.add_argument("--train", required=True)
    tr.add_argument("--val", required=True)
    tr.add_argument("--kind", choices=KINDS, default="semantic_relation")
    tr.add_argument("--policy", choices=POLICIES, default=None)
    tr.add_argument("--seeds", nargs="+", type=int, default=[13, 23, 37])
    tr.add_argument("--depth", type=int, default=10)
    tr.add_argument("--epochs", type=int, default=15)
    tr.add_argument("--budget", type=float, default=0.01)
    for mode in ("train", "evaluate", "predict"):
        sub = tr if mode == "train" else modes.add_parser(mode)
        sub.add_argument("--run", type=Path, required=True)
        sub.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
        if mode != "train":
            sub.add_argument("--data", required=True)
            sub.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    torch.set_num_threads(4)
    if a.mode == "train":
        if not 0 <= a.budget <= 1 or a.epochs < 1:
            parser.error("Invalid damage budget or epoch count")
        if Path(a.train).resolve() == Path(a.val).resolve():
            parser.error("Use separate splits")
        policy = a.policy or ("direct" if a.kind == "score_only" else "pair16")
        if a.kind == "score_only" and (a.depth != 10 or policy != "direct"):
            parser.error("Score-only is a direct K=10 nomination control")
        tr, images = load(a.train, a.host, a.device, a.depth, groups=True)
        va, _ = load(a.val, a.host, a.device, a.depth)
        train_run(
            tr, va, images, a.run, a.host, a.kind, policy, a.depth, a.seeds, a.epochs, a.budget
        )
        return
    cfg = json.loads((a.run / "run.json").read_text(encoding="utf8"))
    evaluate = a.mode == "evaluate"
    data, ids = load(a.data, cfg["host"], a.device, cfg["depth"], labeled=evaluate)
    a.out.mkdir(parents=True, exist_ok=False)
    results = {}
    for seed in cfg["runs"]:
        net, head, cut = restore(a.run, cfg, seed, a.device)
        pred = decide(net, data, cfg["policy"], head, cut)
        if ids is not None:
            pred["image_ids"] = ids
        if evaluate:
            q, v = npy(data["iou"]), npy(data["unit_valid"])
            row = metrics(q, pred["native"], pred["challenger"], pred["selected"], v)
            results[seed] = {k: value if np.isfinite(value) else None for k, value in row.items()}
            pred.update(iou=q, valid=v)
            print(f"seed {seed} | Acc@0.5 {row['final_acc']:.4%} | mIoU {row['final_miou']:.4%}")
        np.savez_compressed(a.out / f"{seed}.npz", **pred)
    if evaluate:
        summary = {}
        for key in next(iter(results.values())):
            values = [r[key] for r in results.values()]
            if None not in values:
                summary[key] = dict(
                    mean=float(np.mean(values)),
                    sd=float(np.std(values, ddof=1)) if len(values) > 1 else None,
                )
        (a.out / "metrics.json").write_text(
            json.dumps(dict(seeds=results, summary=summary), indent=2, allow_nan=False) + "\n",
            encoding="utf8",
        )


if __name__ == "__main__":
    main()
