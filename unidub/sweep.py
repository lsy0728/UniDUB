"""Re-evaluate a trained run at different depths or validation budgets."""
import argparse, csv, json, sys
from pathlib import Path
import torch
from .engine import restore, pairs, evidence, calibrate
from .acceptance import npy, select
from .metrics import metrics
from .data import load


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--val", required=True)
    p.add_argument("--test", required=True)
    p.add_argument("--depths", type=int, nargs="+")
    p.add_argument("--budgets", type=float, nargs="+", default=[0.001, 0.01, 0.05])
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    if Path(a.val).resolve() == Path(a.test).resolve():
        p.error("Provide separate validation and test sets")
    if any(not 0 <= b <= 1 for b in a.budgets):
        p.error("Expected budgets in [0,1]")
    cfg = json.loads((a.run / "run.json").read_text())
    policy = cfg["policy"]
    writer = None
    for k in a.depths or [cfg["depth"]]:
        val, _ = load(a.val, cfg["host"], a.device, k)
        test, _ = load(a.test, cfg["host"], a.device, k)
        for seed in cfg["runs"]:
            net, head, _ = restore(a.run, cfg, seed, a.device)
            x, h, b = pairs(net, val)
            cuts = [calibrate(policy, head, x, h, b, npy(val["iou"]), beta) for beta in a.budgets]
            xt, ht, bt = pairs(net, test)
            d = evidence(policy, head, xt)
            for beta, cut in zip(a.budgets, cuts):
                final = select(d, ht, bt, cut)
                r = metrics(npy(test["iou"]), ht, bt, final, npy(test["unit_valid"]))
                row = dict(seed=seed, depth=k, beta=beta, threshold=cut, **r)
                if writer is None:
                    writer = csv.DictWriter(sys.stdout, fieldnames=row)
                    writer.writeheader()
                writer.writerow(row)


if __name__ == "__main__":
    main()
