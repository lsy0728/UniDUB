"""Diagnostic grouping and deterministic same-image expression pair selection."""
import argparse, hashlib, itertools, json, re
from pathlib import Path
from collections import defaultdict
from functools import lru_cache
import xml.etree.ElementTree as ET
import torch
import numpy as np
from .geometry import aligned_iou_cxcywh

NOUNS = r"\b(?:airplanes?|airports?|baseball fields?|basketball courts?|bridges?|chimneys?|dams?|expressway service areas?|expressway toll stations?|golf fields?|ground track fields?|harbors?|harbours?|overpasses?|ships?|stadiums?|storage tanks?|tennis courts?|train stations?|vehicles?|wind mills?|windmills?)\b"
POSITION = r"\b(?:left|right|top|bottom|upper|lower|middle|center|centre|above|below|beside|behind|between|near|adjacent)\b"
RELATIVE = r"\b(?:(?:left|right|top|bottom|middle|center|centre)\s+of|above|below|beside|behind|between|near|next\s+to|adjacent\s+to|in\s+front\s+of)\s+(.+)"


def group(expression):
    relation = any(
        re.search(NOUNS, m.group(1), re.I) for m in re.finditer(RELATIVE, expression, re.I)
    )
    spatial = bool(re.search(POSITION, expression, re.I))
    return "explicit_relation" if relation else ("absolute_position" if spatial else "other")


WORDS = "airplane|airport|baseball field|basketball court|bridge|chimney|dam|expressway service area|expressway toll station|golf field|ground track field|harbor|overpass|ship|stadium|storage tank|tennis court|train station|vehicle|wind mill".split(
    "|"
)


def canon(s):
    return re.sub("[^a-z0-9]", "", s.lower())


def refbox(b, w, h):
    a, b0, c, d = b
    return np.array([(a + c) / (2 * w), (b0 + d) / (2 * h), (c - a) / w, (d - b0) / h])


@lru_cache(maxsize=3000)
def objects(DIOR, im):
    root = ET.parse(DIOR / "Annotations" / (im + ".xml"))
    w, h = [float(root.findtext("size/" + k)) for k in ("width", "height")]
    result = []
    for o in root.findall("object"):
        bb = [float(o.findtext("bndbox/" + k)) for k in ("xmin", "ymin", "xmax", "ymax")]
        result.append(
            (o.findtext("name"), canon(o.findtext("description") or ""), refbox(bb, w, h))
        )
    return result


def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()


def choose(DIOR, rows, gt):
    assert len(rows) == len(gt)
    groups = defaultdict(list)
    skipped = 0
    for i, row in enumerate(rows):
        im = str(row["image_id"])
        sent = canon(row.get("sent", row.get("caption", "")))
        objects_here = objects(DIOR, im)
        eligible = [
            (np.abs(box - gt[i]).max(), cls) for cls, desc, box in objects_here if desc == sent
        ]
        if not eligible or min(eligible)[0] > 0.006:
            skipped += 1
            continue
        cls = canon(min(eligible)[1])
        word = next((w for w in WORDS if canon(w) == cls and canon(w) in sent), None)
        if word is not None:
            groups[(im, word)].append((i, sent))
    pool = defaultdict(list)
    for (im, word), vals in groups.items():
        for (i, si), (j, sj) in itertools.combinations(vals, 2):
            if si == sj:
                continue
            ov = aligned_iou_cxcywh(
                torch.tensor(gt[i]).view(1, 1, 4), torch.tensor(gt[j]).view(1, 4)
            )
            if ov.item() >= 0.3:
                continue
            key = digest("|".join([im, word] + sorted([si, sj])))
            pool[im].append((key, i, j, word))
    chosen = []
    for im in sorted(pool, key=digest)[:512]:
        _, i, j, word = min(pool[im])
        chosen.append(dict(image=im, i=i, j=j, word=word))

    return chosen, skipped


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dior", type=Path)
    ap.add_argument("manifest", type=Path)
    ap.add_argument("cache", type=Path)
    args = ap.parse_args()
    rows = [json.loads(line) for line in args.manifest.read_text(encoding="utf8").splitlines()]
    with np.load(args.cache) as z:
        np.testing.assert_equal(z["image_ids"].astype(str), [str(r["image_id"]) for r in rows])
        pairs, skipped = choose(args.dior, rows, z["gt_geom"])
    print(
        json.dumps(
            dict(
                pairs=pairs,
                unmatched=skipped,
                groups=[group(r.get("sent", r.get("caption", ""))) for r in rows],
            )
        )
    )
