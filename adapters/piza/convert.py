import argparse
import glob
import json
from pathlib import Path
import numpy as np


def clip(v, lo, hi):
    return max(lo, min(float(v), hi))


def xyxy_to_norm_cxcywh(box, img_w, img_h):
    x1, y1, x2, y2 = [float(x) for x in box]
    x1 = clip(x1, 0.0, img_w)
    y1 = clip(y1, 0.0, img_h)
    x2 = clip(x2, 0.0, img_w)
    y2 = clip(y2, 0.0, img_h)

    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1

    return [
        ((x1 + x2) * 0.5) / max(float(img_w), 1.0),
        ((y1 + y2) * 0.5) / max(float(img_h), 1.0),
        max(0.0, x2 - x1) / max(float(img_w), 1.0),
        max(0.0, y2 - y1) / max(float(img_h), 1.0),
    ]


def norm_cxcywh_to_xyxy(box):
    cx, cy, w, h = [float(x) for x in box]
    return [cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h]


def iou_xyxy(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    aa = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    bb = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    u = aa + bb - inter
    return 0.0 if u <= 0 else inter / u


def shape_to_wh(x):
    if isinstance(x, (list, tuple)) and len(x) >= 2:
        return int(x[1]), int(x[0])
    return None


def infer_wh(record):
    meta = record.get("metainfo", {}) or {}
    for key in ["ori_shape", "img_shape", "batch_input_shape"]:
        wh = shape_to_wh(meta.get(key, None))
        if wh is not None:
            return wh[0], wh[1], key
    return int(record.get("img_w", 1)), int(record.get("img_h", 1)), "record_img_wh"


def iter_jsonl(paths):
    for p in paths:
        p = Path(p)
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    yield str(p), line


def first_pass(paths, require_feat):
    sample_uids = []
    seen = set()
    unit_dim = None
    text_dim = None
    total = 0
    missing_unit = 0
    missing_text = 0

    print("[first pass start]", flush=True)
    for path, line in iter_jsonl(paths):
        r = json.loads(line)
        total += 1

        uid = str(r["sample_uid"])
        if uid not in seen:
            seen.add(uid)
            sample_uids.append(uid)

        uf = r.get("unit_feat", None)
        tf = r.get("text_feat", None)

        if isinstance(uf, list) and len(uf) > 0:
            if unit_dim is None:
                unit_dim = len(uf)
                print("[unit_dim]", unit_dim, flush=True)
        else:
            missing_unit += 1

        if isinstance(tf, list) and len(tf) > 0:
            if text_dim is None:
                text_dim = len(tf)
                print("[text_dim]", text_dim, flush=True)
        else:
            missing_text += 1

        if total % 10000 == 0:
            print(
                f"[first pass] records={total} samples={len(sample_uids)} "
                f"missing_unit={missing_unit} missing_text={missing_text}",
                flush=True,
            )

    if require_feat and unit_dim is None:
        raise RuntimeError("No unit_feat found.")
    if require_feat and text_dim is None:
        raise RuntimeError("No text_feat found.")

    if unit_dim is None:
        unit_dim = 1
    if text_dim is None:
        text_dim = 1

    print("[first pass done]", flush=True)
    print("records:", total, flush=True)
    print("samples:", len(sample_uids), flush=True)
    print("unit_dim:", unit_dim, flush=True)
    print("text_dim:", text_dim, flush=True)
    print("missing_unit_feat_records:", missing_unit, flush=True)
    print("missing_text_feat_records:", missing_text, flush=True)

    if require_feat:
        assert missing_unit == 0, f"missing_unit_feat_records={missing_unit}"
        assert missing_text == 0, f"missing_text_feat_records={missing_text}"

    return sample_uids, unit_dim, text_dim, total


def summarize(unit_geom, unit_valid, gt_geom, gt_valid, meta_json):
    top1_ious, final_ious, oracle_ious = [], [], []

    for i in range(len(gt_valid)):
        if not gt_valid[i] or not unit_valid[i].any():
            continue

        meta = json.loads(str(meta_json[i]))
        unit_meta = meta.get("unit_meta", [])
        valid_idx = np.where(unit_valid[i])[0].tolist()
        gt_xyxy = norm_cxcywh_to_xyxy(gt_geom[i])

        ious = []
        for j in valid_idx:
            ious.append(iou_xyxy(norm_cxcywh_to_xyxy(unit_geom[i, j]), gt_xyxy))
        ious = np.asarray(ious, dtype=np.float32)

        path_locs = []
        for local_j, m in enumerate(unit_meta[: len(valid_idx)]):
            if bool(m.get("is_path_top1", False)) or int(m.get("rank", 999999)) == 0:
                path_locs.append(local_j)

        top1_local = path_locs[0] if path_locs else 0
        final_local = path_locs[-1] if path_locs else len(valid_idx) - 1

        top1_ious.append(float(ious[top1_local]))
        final_ious.append(float(ious[final_local]))
        oracle_ious.append(float(ious.max()))

    top1 = np.asarray(top1_ious, dtype=np.float32)
    final = np.asarray(final_ious, dtype=np.float32)
    oracle = np.asarray(oracle_ious, dtype=np.float32)

    print("\n[overall]", flush=True)
    print("n:", len(final), flush=True)
    print("top1_acc50:", float((top1 >= 0.5).mean()), flush=True)
    print("path_final_acc50:", float((final >= 0.5).mean()), flush=True)
    print("oracle_acc50:", float((oracle >= 0.5).mean()), flush=True)
    print("top1_miou:", float(top1.mean()), flush=True)
    print("path_final_miou:", float(final.mean()), flush=True)
    print("oracle_miou:", float(oracle.mean()), flush=True)
    print("rescued_potential_rate:", float(((final < 0.5) & (oracle >= 0.5)).mean()), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunk-glob", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=250)
    ap.add_argument("--require-feat", action="store_true")
    ap.add_argument("--compressed", action="store_true")
    args = ap.parse_args()

    paths = sorted(glob.glob(args.chunk_glob))
    if not paths:
        raise RuntimeError(f"No chunk files matched: {args.chunk_glob}")

    print("[chunks]", len(paths), flush=True)
    print("[first chunk]", paths[0], flush=True)
    print("[last chunk]", paths[-1], flush=True)

    sample_uids, unit_dim, text_dim, total_records = first_pass(paths, args.require_feat)

    n = len(sample_uids)
    k = args.k
    uid_to_i = {uid: i for i, uid in enumerate(sample_uids)}

    print("\n[alloc arrays]", flush=True)
    print("N:", n, "K:", k, "unit_dim:", unit_dim, "text_dim:", text_dim, flush=True)

    unit_geom = np.zeros((n, k, 4), dtype=np.float32)
    unit_score = np.zeros((n, k), dtype=np.float32)
    unit_valid = np.zeros((n, k), dtype=np.bool_)
    valid_mask = np.zeros((n, k), dtype=np.bool_)
    unit_feat = np.zeros((n, k, unit_dim), dtype=np.float32)
    text_feat = np.zeros((n, text_dim), dtype=np.float32)
    gt_geom = np.zeros((n, 4), dtype=np.float32)
    gt_valid = np.zeros((n,), dtype=np.bool_)
    idx = np.arange(n, dtype=np.int64)

    counts_raw = np.zeros((n,), dtype=np.int32)
    counts_saved = np.zeros((n,), dtype=np.int32)
    text_set = np.zeros((n,), dtype=np.bool_)
    meta_base = [None for _ in range(n)]
    unit_meta = [[] for _ in range(n)]

    missing_unit_saved = 0
    skipped_over_k = 0
    total = 0

    print("[second pass start]", flush=True)
    for path, line in iter_jsonl(paths):
        r = json.loads(line)
        total += 1

        uid = str(r["sample_uid"])
        i = uid_to_i[uid]
        raw_j = int(counts_raw[i])
        counts_raw[i] += 1

        if raw_j >= k:
            skipped_over_k += 1
            continue

        j = int(counts_saved[i])
        counts_saved[i] += 1

        w, h, wh_source = infer_wh(r)

        unit_geom[i, j] = xyxy_to_norm_cxcywh(r["bbox_xyxy"], w, h)
        unit_score[i, j] = float(r.get("score", 0.0))
        unit_valid[i, j] = True
        valid_mask[i, j] = True

        uf = r.get("unit_feat", None)
        if isinstance(uf, list) and len(uf) == unit_dim:
            unit_feat[i, j] = np.asarray(uf, dtype=np.float32)
        else:
            missing_unit_saved += 1

        if not text_set[i]:
            tf = r.get("text_feat", None)
            if isinstance(tf, list) and len(tf) == text_dim:
                text_feat[i] = np.asarray(tf, dtype=np.float32)
                text_set[i] = True

        if not gt_valid[i] and r.get("gt_xyxy", None) is not None:
            gt_geom[i] = xyxy_to_norm_cxcywh(r["gt_xyxy"], w, h)
            gt_valid[i] = True

        unit_meta[i].append(
            {
                "step": int(r.get("step", 0)),
                "rank": int(r.get("rank", 0)),
                "score": float(r.get("score", 0.0)),
                "is_path_top1": bool(r.get("is_path_top1", int(r.get("rank", 0)) == 0)),
                "unit_kind": r.get("unit_kind", None),
            }
        )

        if meta_base[i] is None:
            m = r.get("metainfo", {}) or {}
            meta_base[i] = {
                "sample_uid": uid,
                "caption": m.get("caption", None),
                "file_name": m.get("file_name", None),
                "dior_ann_id": m.get("dior_ann_id", None),
                "dior_img_id": m.get("dior_img_id", None),
                "source_xml": m.get("source_xml", None),
                "source_split_id": m.get("source_split_id", None),
                "source_obj_idx": m.get("source_obj_idx", None),
                "unit_feat_source": m.get("unit_feat_source", None),
                "text_feat_source": m.get("text_feat_source", None),
                "wh_source": wh_source,
            }

        if total % 10000 == 0:
            print(
                f"[second pass] records={total}/{total_records} "
                f"samples_filled={(counts_saved > 0).sum()} skipped={skipped_over_k}",
                flush=True,
            )

    missing_text_samples = int((~text_set).sum())

    meta_json = []
    for i in range(n):
        base = meta_base[i] or {"sample_uid": sample_uids[i]}
        base["num_units_raw"] = int(counts_raw[i])
        base["num_units_saved"] = int(counts_saved[i])
        base["unit_meta"] = unit_meta[i]
        meta_json.append(json.dumps(base, ensure_ascii=False))
    meta_json = np.asarray(meta_json, dtype=np.str_)

    print("\n[array summary]", flush=True)
    print("N =", n, flush=True)
    print("K =", k, flush=True)
    print("unit_geom:", unit_geom.shape, unit_geom.dtype, flush=True)
    print("unit_score:", unit_score.shape, unit_score.dtype, flush=True)
    print("unit_valid:", unit_valid.shape, unit_valid.dtype, flush=True)
    print("unit_feat:", unit_feat.shape, unit_feat.dtype, flush=True)
    print("text_feat:", text_feat.shape, text_feat.dtype, flush=True)
    print("gt_valid:", int(gt_valid.sum()), "/", len(gt_valid), flush=True)
    print("mean_units_saved:", float(unit_valid.sum(axis=1).mean()), flush=True)
    print("raw mean records:", float(counts_raw.mean()), flush=True)
    print("skipped_over_k:", int(skipped_over_k), flush=True)
    print("missing_unit_feat_saved_records:", int(missing_unit_saved), flush=True)
    print("missing_text_feat_samples:", int(missing_text_samples), flush=True)
    print("unit_feat_abs_mean:", float(np.abs(unit_feat).mean()), flush=True)
    print("text_feat_abs_mean:", float(np.abs(text_feat).mean()), flush=True)

    if args.require_feat:
        assert missing_unit_saved == 0, f"missing_unit_feat_saved_records={missing_unit_saved}"
        assert missing_text_samples == 0, f"missing_text_feat_samples={missing_text_samples}"

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    print("\n[saving]", out, flush=True)
    if args.compressed:
        np.savez_compressed(
            out,
            unit_geom=unit_geom,
            unit_score=unit_score,
            unit_valid=unit_valid,
            valid_mask=valid_mask,
            unit_feat=unit_feat,
            text_feat=text_feat,
            gt_geom=gt_geom,
            gt_valid=gt_valid,
            idx=idx,
            meta_json=meta_json,
        )
    else:
        np.savez(
            out,
            unit_geom=unit_geom,
            unit_score=unit_score,
            unit_valid=unit_valid,
            valid_mask=valid_mask,
            unit_feat=unit_feat,
            text_feat=text_feat,
            gt_geom=gt_geom,
            gt_valid=gt_valid,
            idx=idx,
            meta_json=meta_json,
        )

    print("[saved]", out, flush=True)
    summarize(unit_geom, unit_valid, gt_geom, gt_valid, meta_json)


if __name__ == "__main__":
    main()
