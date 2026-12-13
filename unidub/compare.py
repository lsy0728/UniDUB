"""Paired image-cluster bootstrap over seed-averaged per-expression changes."""
from pathlib import Path
import argparse
import numpy as np
from .metrics import obs


def boot(values, images):
    v = np.asarray(values, dtype=float)
    inv = np.unique(images, return_inverse=True)[1]
    n = inv.max() + 1
    counts = np.bincount(inv)
    totals = np.stack([np.bincount(inv, weights=c, minlength=n) for c in v.T], 1)
    rng = np.random.default_rng(20261209)
    draw = []
    for _ in range(40):
        ix = rng.integers(0, n, (125, n))
        weights = np.bincount(
            (ix + n * np.arange(125)[:, None]).ravel(), minlength=125 * n
        ).reshape(125, n)
        draw.append((weights @ totals) / (weights @ counts)[:, None])
    return np.vstack([v.mean(0), np.percentile(np.vstack(draw), [2.5, 97.5], axis=0)]).T


def compare(left, right=None):
    files = sorted(left.glob("*.npz"))
    if not files or (right and {f.name for f in files} != {f.name for f in right.glob("*.npz")}):
        raise ValueError("Provide evaluation folders with matching seeds")
    changes = []
    reference = None
    for file in files:
        with np.load(file) as z:
            q, h, p, o, ids, v = (
                z[k] for k in ("iou", "native", "challenger", "selected", "image_ids", "valid")
            )
        if reference is None:
            reference = (q, h, ids, v)
        for a, b in zip((q, h, ids, v), reference):
            np.testing.assert_array_equal(a, b)
        current = obs(q, h, p, o)
        if right:
            with np.load(right / file.name) as z:
                for key, b in zip(("iou", "native", "image_ids", "valid"), reference):
                    np.testing.assert_array_equal(z[key], b)
                other = obs(q, h, z["challenger"], z["selected"])
        else:
            other = obs(q, h, h, h)
        changes.append(np.stack([current[k].astype(float) - other[k] for k in current], axis=1))
    return dict(zip(current, 100 * boot(np.mean(changes, 0), ids)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("left", type=Path)
    ap.add_argument("right", type=Path, nargs="?")
    args = ap.parse_args()
    print("metric,delta_pp,ci_low,ci_high")
    for k, vals in compare(args.left, args.right).items():
        print(k, *vals, sep=",")
