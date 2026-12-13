"""Make synthetic caches for an offline smoke test."""
import argparse
from pathlib import Path
import numpy as np


def make(n, seed):
    rng = np.random.default_rng(seed)
    shape = (n, 10)
    boxes = rng.uniform(0.15, 0.85, (*shape, 4))
    boxes[:, :, 2:] = 0.11
    feat = rng.normal(size=(*shape, 27))
    valid = rng.random(shape) > 0.15
    valid[:, :2] = True
    score = rng.random(shape) * 0.1
    target = rng.integers(0, 2, size=n)
    rows = np.arange(n)
    return dict(
        unit_score=score.astype("f"),
        unit_geom=boxes.astype("f"),
        unit_feat=feat.astype("f"),
        text_feat=feat[rows, target].astype("f"),
        gt_geom=boxes[rows, target].astype("f"),
        unit_valid=valid,
        image_ids=np.array([f"{seed}-{i//2}" for i in rows]),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    folder = parser.parse_args().output
    folder.mkdir(parents=True, exist_ok=False)
    for seed, (split, n) in enumerate([("train", 96), ("val", 32), ("test", 32)]):
        row = make(n, seed)
        np.savez(folder / (split + ".npz"), **row)
    row.pop("gt_geom")
    np.savez(folder / "unlabeled.npz", **row)
