import argparse
import json
from pathlib import Path

import numpy as np
import torch

from groundingdino.util.inference import load_model, load_image


def norm_caption(text):
    text = str(text).strip().lower()
    if not text.endswith("."):
        text += "."
    return text


def xyxy_abs_to_cxcywh_norm(box, width, height):
    x1, y1, x2, y2 = [float(v) for v in box]
    cx = ((x1 + x2) * 0.5) / width
    cy = ((y1 + y2) * 0.5) / height
    w = (x2 - x1) / width
    h = (y2 - y1) / height
    return [cx, cy, w, h]


def find_tensor_tree(obj, cond):
    if torch.is_tensor(obj):
        return obj if cond(obj) else None
    if isinstance(obj, dict):
        for v in obj.values():
            r = find_tensor_tree(v, cond)
            if r is not None:
                return r
    if isinstance(obj, (list, tuple)):
        for v in obj:
            r = find_tensor_tree(v, cond)
            if r is not None:
                return r
    return None


def find_text_dict(args, kwargs):
    # GroundingDINO usually passes text_dict into transformer.forward.
    for v in list(kwargs.values()) + list(args):
        if isinstance(v, dict):
            keys = set(v.keys())
            if any(
                k in keys
                for k in ["encoded_text", "text_feat", "text_feats", "memory_text", "text_memory"]
            ):
                return v
    return None


def extract_text_feat(text_dict):
    if text_dict is None:
        raise RuntimeError("No text_dict captured from transformer.forward.")

    candidate_keys = [
        "encoded_text",
        "text_feat",
        "text_feats",
        "memory_text",
        "text_memory",
        "hidden_states",
    ]

    for k in candidate_keys:
        if k not in text_dict:
            continue
        x = text_dict[k]
        if not torch.is_tensor(x):
            continue

        x = x.detach().float().cpu()

        # Expected [B,L,C] or [L,C]
        if x.ndim == 3:
            x = x[0]
        elif x.ndim == 2:
            pass
        else:
            continue

        if x.shape[-1] >= 64:
            return x.numpy().astype("float32")

    raise RuntimeError(f"Cannot extract text_feat from text_dict keys={list(text_dict.keys())}")


def normalize_hs_to_qfeat(hs, batch_size=1):
    """
    Return final-layer query features as [Q,C].

    Possible hs shapes:
    - [num_layers, B, Q, C]
    - [B, Q, C]
    - [Q, B, C]
    - [num_layers, Q, B, C]
    """
    if not torch.is_tensor(hs):
        raise TypeError("hs must be tensor")

    hs = hs.detach().float().cpu()

    if hs.ndim == 4:
        # Prefer [L,B,Q,C]
        if hs.shape[1] == batch_size:
            qfeat = hs[-1, 0]  # [Q,C]
        # Fallback [L,Q,B,C]
        elif hs.shape[2] == batch_size:
            qfeat = hs[-1, :, 0]  # [Q,C]
        # Fallback [B,L,Q,C]
        elif hs.shape[0] == batch_size:
            qfeat = hs[0, -1]  # [Q,C]
        else:
            # Most common GroundingDINO case is [L,B,Q,C]
            qfeat = hs[-1, 0]
    elif hs.ndim == 3:
        if hs.shape[0] == batch_size:
            qfeat = hs[0]  # [Q,C]
        elif hs.shape[1] == batch_size:
            qfeat = hs[:, 0]  # [Q,C]
        else:
            qfeat = hs  # assume [Q,C]
    else:
        raise RuntimeError(f"Unsupported hs shape: {tuple(hs.shape)}")

    if qfeat.ndim != 2:
        raise RuntimeError(f"Failed to normalize hs to [Q,C], got {tuple(qfeat.shape)}")

    return qfeat.numpy().astype("float32")


def patch_transformer_capture(model):
    """
    Monkey-patch model.transformer.forward to capture:
    - hs: decoder hidden states
    - text_dict: encoded text features
    """
    cache = {}
    orig_forward = model.transformer.forward

    def wrapped_forward(*args, **kwargs):
        text_dict = find_text_dict(args, kwargs)
        out = orig_forward(*args, **kwargs)

        # GroundingDINO transformer usually returns hs as the first tensor:
        # hs shape often [num_layers, B, num_queries, hidden_dim].
        hs = None

        if isinstance(out, (list, tuple)) and len(out) > 0 and torch.is_tensor(out[0]):
            if out[0].ndim in (3, 4):
                hs = out[0]

        if hs is None:
            hs = find_tensor_tree(
                out,
                lambda t: (t.ndim == 4 and t.shape[-1] >= 128 and t.shape[-2] >= 50)
                or (t.ndim == 3 and t.shape[-1] >= 128 and t.shape[-2] >= 50),
            )

        cache["hs"] = hs
        cache["text_dict"] = text_dict
        cache["transformer_out_type"] = str(type(out))
        if torch.is_tensor(hs):
            cache["hs_shape"] = tuple(hs.shape)
        else:
            cache["hs_shape"] = None

        return out

    model.transformer.forward = wrapped_forward
    return cache


def read_jsonl(path, limit=-1):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
                if limit > 0 and len(rows) >= limit:
                    break
    return rows


def resolve_image_path(row, dior_root=None):
    if row.get("image_path") and Path(row["image_path"]).exists():
        return row["image_path"]

    if dior_root is not None:
        p = Path(dior_root) / "JPEGImages" / row["image_file"]
        if p.exists():
            return str(p)

    if row.get("image_file"):
        p = Path(row["image_file"])
        if p.exists():
            return str(p)

    raise FileNotFoundError(f"Cannot resolve image path for row keys={list(row.keys())}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dior_root", required=True)
    ap.add_argument("--config", default="groundingdino/config/GroundingDINO_SwinT_OGC_localbert.py")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--topk", type=int, default=10)
    ap.add_argument("--limit", type=int, default=-1)
    ap.add_argument("--max_text_len", type=int, default=64)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--print_every", type=int, default=100)
    args = ap.parse_args()

    rows = read_jsonl(args.jsonl, args.limit)
    print("num rows:", len(rows))

    model = load_model(args.config, args.checkpoint, device=args.device)
    model.to(args.device)
    model.eval()

    cache = patch_transformer_capture(model)

    idxs = []
    unit_scores = []
    unit_geoms = []
    unit_feats = []
    text_feats = []
    text_masks = []
    unit_valids = []
    gt_geoms = []

    debug_printed = False

    with torch.no_grad():
        for i, row in enumerate(rows):
            img_path = resolve_image_path(row, args.dior_root)
            _, image = load_image(img_path)
            image = image.to(args.device)

            caption = norm_caption(row.get("sent", row.get("caption_used", row.get("caption", ""))))

            outputs = model(image[None], captions=[caption])

            if "pred_logits" not in outputs or "pred_boxes" not in outputs:
                raise RuntimeError(f"Unexpected model outputs keys: {outputs.keys()}")

            pred_logits = outputs["pred_logits"][0].sigmoid()  # [Q,T]
            pred_boxes = outputs["pred_boxes"][0]  # [Q,4], normalized cxcywh

            scores = pred_logits.max(dim=-1).values  # [Q]
            k = min(args.topk, scores.shape[0])
            top_scores, top_idx = torch.topk(scores, k=k, largest=True, sorted=True)

            qfeat_all = normalize_hs_to_qfeat(cache["hs"], batch_size=1)  # [Q,C]
            if qfeat_all.shape[0] != pred_boxes.shape[0]:
                raise RuntimeError(
                    f"Query feature Q mismatch: qfeat={qfeat_all.shape}, pred_boxes={tuple(pred_boxes.shape)}, hs_shape={cache.get('hs_shape')}"
                )

            top_idx_np = top_idx.detach().cpu().numpy()

            u_score = top_scores.detach().cpu().numpy().astype("float32")
            u_geom = pred_boxes[top_idx].detach().cpu().numpy().astype("float32")
            u_feat = qfeat_all[top_idx_np].astype("float32")

            # Pad if needed, though GroundingDINO Q >> topk.
            valid = np.ones((args.topk,), dtype=bool)
            if k < args.topk:
                pad_n = args.topk - k
                u_score = np.pad(u_score, (0, pad_n), constant_values=-1e9)
                u_geom = np.pad(u_geom, ((0, pad_n), (0, 0)), constant_values=0.0)
                u_feat = np.pad(u_feat, ((0, pad_n), (0, 0)), constant_values=0.0)
                valid[k:] = False

            tf = extract_text_feat(cache["text_dict"])
            tm = np.zeros((tf.shape[0],), dtype=bool)  # False=valid, True=pad

            width = int(row["width"])
            height = int(row["height"])
            gt = xyxy_abs_to_cxcywh_norm(row["gt_xyxy"], width, height)

            idxs.append(i)
            unit_scores.append(u_score)
            unit_geoms.append(u_geom)
            unit_feats.append(u_feat)
            text_feats.append(tf)
            text_masks.append(tm)
            unit_valids.append(valid)
            gt_geoms.append(np.asarray(gt, dtype="float32"))

            if not debug_printed:
                print("[debug] hs_shape:", cache.get("hs_shape"))
                print("[debug] pred_logits:", tuple(pred_logits.shape))
                print("[debug] pred_boxes:", tuple(pred_boxes.shape))
                print("[debug] qfeat_all:", qfeat_all.shape)
                print("[debug] text_feat:", tf.shape)
                print("[debug] top_scores:", u_score[:5].tolist())
                debug_printed = True

            if (i + 1) % args.print_every == 0:
                print(f"[{i+1}/{len(rows)}]", flush=True)

    # Pad variable-length text features.
    text_dim = int(text_feats[0].shape[-1])
    max_len_seen = max(int(x.shape[0]) for x in text_feats)
    max_len = min(int(args.max_text_len), max_len_seen)
    if max_len < max_len_seen:
        print(f"[WARN] truncate text length: seen={max_len_seen}, max_text_len={args.max_text_len}")

    text_feat_pad = np.zeros((len(text_feats), max_len, text_dim), dtype="float32")
    text_mask_pad = np.ones((len(text_feats), max_len), dtype=bool)  # True=pad

    for i, tf in enumerate(text_feats):
        L = min(tf.shape[0], max_len)
        text_feat_pad[i, :L] = tf[:L].astype("float32")
        text_mask_pad[i, :L] = False

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        out,
        image_ids=np.asarray([str(row["image_id"]) for row in rows]),
        idx=np.asarray(idxs, dtype="int64"),
        unit_score=np.stack(unit_scores).astype("float32"),
        unit_geom=np.stack(unit_geoms).astype("float32"),
        unit_feat=np.stack(unit_feats).astype("float32"),
        text_feat=text_feat_pad,
        text_mask=text_mask_pad,
        unit_valid=np.stack(unit_valids).astype(bool),
        gt_geom=np.stack(gt_geoms).astype("float32"),
    )

    print("[SAVED]", out)
    print("unit_score", np.stack(unit_scores).shape)
    print("unit_geom", np.stack(unit_geoms).shape)
    print("unit_feat", np.stack(unit_feats).shape)
    print("text_feat", text_feat_pad.shape)
    print("text_mask", text_mask_pad.shape, "pad_ratio", float(text_mask_pad.mean()))
    print("unit_valid", np.stack(unit_valids).shape)
    print("gt_geom", np.stack(gt_geoms).shape)


if __name__ == "__main__":
    main()
