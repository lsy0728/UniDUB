import argparse
import json
from pathlib import Path

import numpy as np


def score_norm_per_sample(unit_score, unit_valid):
    s = unit_score.astype(np.float32)
    out = np.zeros_like(s, dtype=np.float32)
    for i in range(s.shape[0]):
        valid = unit_valid[i].astype(bool)
        if valid.any():
            vals = s[i, valid]
            out[i, valid] = (vals - vals.mean()) / (vals.std() + 1e-6)
    return out


def take_topk(arr, idx):
    if arr.ndim == 2:
        return np.take_along_axis(arr, idx, axis=1)
    ex = idx
    while ex.ndim < arr.ndim:
        ex = ex[..., None]
    ex = np.broadcast_to(ex, (arr.shape[0], idx.shape[1]) + arr.shape[2:])
    return np.take_along_axis(arr, ex, axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-npz", required=True)
    ap.add_argument("--out-npz", required=True)
    ap.add_argument("--topk", type=int, default=10)
    ap.add_argument("--score-mode", choices=["raw", "zscore"], default="raw")
    args = ap.parse_args()

    d = np.load(args.in_npz, allow_pickle=False)

    unit_score_raw = d["unit_score"].astype(np.float32)
    unit_valid = d["unit_valid"].astype(bool)
    unit_geom = d["unit_geom"].astype(np.float32)
    gt_geom = d["gt_geom"].astype(np.float32)
    unit_feat = d["unit_feat"].astype(np.float32)
    text_feat = d["text_feat"].astype(np.float32)

    if args.score_mode == "raw":
        unit_score = unit_score_raw
    else:
        unit_score = score_norm_per_sample(unit_score_raw, unit_valid)

    masked = np.where(unit_valid, unit_score, -1e9)
    topk = min(args.topk, masked.shape[1])
    top_idx = np.argsort(-masked, axis=1)[:, :topk]

    out = {
        "image_ids": np.asarray(
            [Path(json.loads(str(m))["file_name"]).stem for m in d["meta_json"]]
        ),
        "unit_score": take_topk(unit_score, top_idx).astype(np.float32),
        "unit_geom": take_topk(unit_geom, top_idx).astype(np.float32),
        "unit_valid": take_topk(unit_valid.astype(np.float32), top_idx).astype(bool),
        "unit_feat": take_topk(unit_feat, top_idx).astype(np.float32),
        "text_feat": text_feat.astype(np.float32),
        "gt_geom": gt_geom.astype(np.float32),
        "idx": np.arange(unit_score.shape[0], dtype=np.int64),
    }

    Path(args.out_npz).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out_npz, **out)

    # Diagnostics: top-1 should match host-score top-1 under this adapter.
    print("[saved]", args.out_npz)
    print(
        json.dumps(
            {
                "input": args.in_npz,
                "output": args.out_npz,
                "score_mode": args.score_mode,
                "N": int(out["unit_score"].shape[0]),
                "K": int(out["unit_score"].shape[1]),
                "mean_valid_units": float(out["unit_valid"].sum(axis=1).mean()),
                "arrays": {k: list(v.shape) for k, v in out.items()},
                "unit_score_min": float(np.min(out["unit_score"])),
                "unit_score_max": float(np.max(out["unit_score"])),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
