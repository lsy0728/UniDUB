"""Encode a GAgent candidate stream. Only target construction reads the annotated box."""
import argparse, json
from pathlib import Path
from typing import Dict
import numpy as np
import detect as exporter


def text_flags(text: str) -> Dict[str, float]:
    t = (text or "").lower().replace("-", " ")

    def has_any(words):
        return float(any(w in t for w in words))

    return {
        "left": has_any(["left", "western", "west"]),
        "right": has_any(["right", "eastern", "east"]),
        "top": has_any(["top", "upper", "above", "north", "northern"]),
        "bottom": has_any(["bottom", "lower", "below", "south", "southern"]),
        "center": has_any(["center", "centre", "middle", "central"]),
        "far": has_any(["far", "farthest", "edge", "corner"]),
        "near": has_any(["near", "next to", "beside", "adjacent", "close"]),
        "small": has_any(["small", "smaller", "smallest", "tiny"]),
        "large": has_any(["large", "larger", "largest", "big", "bigger", "biggest"]),
    }


CATS = tuple(sorted(set(exporter.ALIASES.values())))
WORDS = ("left", "right", "top", "bottom", "center", "small", "large")
assert len(CATS) == 20


def descriptors(raw):
    row = {"text": raw["text"], "image_size": raw["image_size"], "candidates": raw["candidates"]}

    names = exporter.target_names_from_text(row["text"])
    flags = text_flags(row["text"])
    text = np.array([float(c in names) for c in CATS] + [flags[k] for k in WORDS], np.float32)
    n = 10
    f = np.zeros((n, 27), np.float32)
    g = np.zeros((n, 4), np.float32)
    s = np.full(n, -1e4, np.float32)
    valid = np.zeros(n, bool)
    scale = np.array(row["image_size"] * 2, np.float32)
    for j, c in enumerate(row["candidates"][:n]):
        p = np.array(c["box_xyxy"], np.float32) / scale
        g[j] = np.r_[(p[:2] + p[2:]) / 2, p[2:] - p[:2]]
        cx, cy, w, h = g[j]
        large = np.clip(4 * w * h, 0, 1)
        center = (1 - min(abs(cx - 0.5) * 2, 1)) * (1 - min(abs(cy - 0.5) * 2, 1))
        category = exporter.canon(c["extra"]["name"])
        f[j] = [float(k == category) for k in CATS] + [
            1 - cx,
            cx,
            1 - cy,
            cy,
            center,
            1 - large,
            large,
        ]
        s[j] = c["score"]
        valid[j] = True
    if not valid.any():
        valid[0] = True
        s[0] = 0

    return dict(unit_feat=f, text_feat=text, unit_score=s, unit_valid=valid, unit_geom=g)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--unlabeled", action="store_true")
    args = ap.parse_args()
    rows = []
    for line in args.input.open(encoding="utf8"):
        raw = json.loads(line)
        row = descriptors(raw)
        row["image_ids"] = str(raw["image_id"])
        row["sample_ids"] = str(raw["sample_id"])
        if not args.unlabeled:
            b = np.asarray(raw["gt_box_xyxy"], np.float32) / np.array(
                raw["image_size"] * 2, np.float32
            )
            row["gt_geom"] = np.r_[(b[:2] + b[2:]) / 2, b[2:] - b[:2]]
        rows.append(row)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(args.output, **{k: np.stack([r[k] for r in rows]) for k in rows[0]})


if __name__ == "__main__":
    main()
