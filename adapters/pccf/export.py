import argparse
import copy
import json
import os
import random
from pathlib import Path

# Some legacy PC2F environments provide a PyTorch 1.8 compatibility layer.
import importlib.util

if importlib.util.find_spec("torch_patch") is not None:
    importlib.import_module("torch_patch")
import torch
import numpy as np

from PIL import Image
from torch.utils.data import DataLoader

from models import build_model
from datasets.rsvg import RSVGDataset, make_coco_transforms

# Reuse the coordinate transformations already checked against
# PCCF's native inference, rather than implementing them again.
def scalar(x):
    if torch.is_tensor(x):
        return float(x.reshape(-1)[0].item())
    return float(np.asarray(x).reshape(-1)[0])


def to_xyxy_original(boxes, w, h, dw, dh, ratio):
    """
    Normalized cxcywh in letterboxed model input
    -> absolute xyxy in original image.

    Matches the coordinate inversion of inference_rsvg_val.py.
    No clipping.
    """
    b = np.asarray(boxes, dtype=np.float64)

    cx = b[..., 0]
    cy = b[..., 1]
    bw = b[..., 2]
    bh = b[..., 3]

    result = np.stack(
        [(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h,], axis=-1
    )

    result[..., [0, 2]] = (result[..., [0, 2]] - dw) / ratio

    result[..., [1, 3]] = (result[..., [1, 3]] - dh) / ratio

    return result


def xyxy_to_normalized_cxcywh(boxes, orig_w, orig_h):
    b = np.asarray(boxes, dtype=np.float64)

    x1, y1, x2, y2 = [b[..., j] for j in range(4)]

    return np.stack(
        [
            (x1 + x2) / (2 * orig_w),
            (y1 + y2) / (2 * orig_h),
            (x2 - x1) / orig_w,
            (y2 - y1) / orig_h,
        ],
        axis=-1,
    )


def iou_one_to_many(boxes, gt):
    a = np.asarray(boxes, dtype=np.float64)
    b = np.asarray(gt, dtype=np.float64)

    lt = np.maximum(a[..., :2], b[:2])
    rb = np.minimum(a[..., 2:], b[2:])

    wh = np.maximum(rb - lt, 0)
    inter = wh[..., 0] * wh[..., 1]

    area_a = np.prod(np.maximum(a[..., 2:] - a[..., :2], 0), axis=-1)
    area_b = np.prod(np.maximum(b[2:] - b[:2], 0))

    return inter / np.maximum(area_a + area_b - inter, 1e-12)


def make_dataset(args, split):
    root = Path(args.rsvg_path)

    # Train export is inference-only and deterministic.
    # Validation uses the previously verified transform.
    # Test uses its native test transform.
    transform_split = "test" if split == "test" else "val"

    return RSVGDataset(
        root / "JPEGImages",
        root / "Annotations",
        transform=make_coco_transforms(transform_split, False),
        split=split,
        testmode=True,
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--split", required=True, choices=["train", "val", "test"])
    parser.add_argument("--limit", type=int, default=16, help="0 means the entire split")
    parser.add_argument("--out", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--check-reference", action="store_true")
    parser.add_argument("--reference-npz", default=None)

    cli = parser.parse_args()

    ckpt = torch.load(os.environ["CKPT"], map_location="cpu")

    args = copy.deepcopy(ckpt["args"])

    args.device = "cuda"
    args.rsvg_path = os.environ["DIOR_ROOT"]
    args.tokenizer_path = os.environ["ROBERTA_ROOT"]
    args.text_encoder_path = args.tokenizer_path

    args.visualize = False
    args.visualize_all_boxes = False

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    print("========== CONFIG ==========", flush=True)
    print("split:", cli.split)
    print("epoch:", ckpt["epoch"])
    print("host seed:", args.seed)
    print("K:", args.num_queries)

    assert args.num_queries == 10
    if ckpt.get("epoch") != 69:
        print("Note: the reference checkpoint used epoch index 69")

    model, _, _ = build_model(args)

    status = model.load_state_dict(ckpt["model"], strict=True)

    assert len(status.missing_keys) == 0
    assert len(status.unexpected_keys) == 0

    model = model.cuda().eval()

    print("strict load: PASS", flush=True)

    # Capture actual host representations.
    capture = {}

    def transformer_hook(module, inputs, outputs):
        hs = outputs[0]
        capture["hs"] = hs[-1].detach()

    def resizer_hook(module, inputs, outputs):
        capture["text_feat"] = outputs.detach()

    h1 = model.transformer.register_forward_hook(transformer_hook)

    h2 = model.resizer.register_forward_hook(resizer_hook)

    ds = make_dataset(args, cli.split)

    expected_n = {"train": 26991, "val": 3829, "test": 7500,}[cli.split]

    assert len(ds) == expected_n, (cli.split, len(ds), expected_n)

    n = len(ds) if cli.limit == 0 else min(cli.limit, len(ds))

    loader = DataLoader(
        ds, batch_size=1, shuffle=False, drop_last=False, num_workers=4, pin_memory=True,
    )

    print("dataset N:", len(ds))
    print("export N:", n)

    records = {
        "idx": [],
        "unit_feat": [],
        "unit_geom": [],
        "unit_score": [],
        "unit_valid": [],
        "text_feat": [],
        "text_mask": [],
        "gt_geom": [],
    }

    metadata = []
    native_ious = []
    oracle_ious = []
    max_head_error = 0.0

    with torch.no_grad():
        for i, (img, targets, dw, dh, img_path, ratio) in enumerate(loader):

            if i >= n:
                break

            H, W = map(int, img.shape[-2:])
            captions = targets["caption"]

            # IMPORTANT: Only image dimensions are sent as target.
            # No GT box is passed into the frozen PCCF forward.
            forward_target = {"size": torch.tensor([H, W], device="cuda")}

            capture.clear()

            outputs = model(img.cuda(), captions, [forward_target])

            assert "hs" in capture
            assert "text_feat" in capture

            assert outputs["pred_logits"].shape == (1, 1, 10, 1)
            assert outputs["pred_boxes"].shape == (1, 1, 10, 4)

            feat = capture["hs"]

            assert feat.shape == (1, 10, 256), tuple(feat.shape)

            # Verify that each captured query corresponds
            # exactly to the original classification output.
            logits_head = model.class_embed[-1](feat)

            logits_native = outputs["pred_logits"][0]

            head_error = float((logits_head - logits_native).abs().max().item())

            assert head_error < 1e-5, (i, head_error)

            max_head_error = max(max_head_error, head_error)

            logits = outputs["pred_logits"][0, 0, :, 0]
            scores = logits.sigmoid()

            native_idx = int(scores.argmax().item())

            box_input = outputs["pred_boxes"][0, 0].detach().cpu().numpy()

            scores_np = scores.cpu().numpy().astype(np.float32)

            text = capture["text_feat"]

            assert text.ndim == 3
            assert text.shape[0] == 1
            assert text.shape[-1] == 256

            # Recreate the exact tokenizer validity information.
            # This matches PCCF's forward_text tokenizer settings.
            tokenized = model.tokenizer.batch_encode_plus(
                captions, padding="longest", return_tensors="pt"
            )

            text_valid = tokenized.attention_mask[0].bool().cpu().numpy()

            text_np = text[0].detach().cpu().numpy().astype(np.float32)

            assert text_np.shape[0] == len(text_valid)
            assert np.isfinite(text_np).all()

            # The one-sample inference call has no padding.
            assert text_valid.all()

            image_path = str(img_path[0])

            with Image.open(image_path) as im:
                orig_w, orig_h = im.size

            dw0 = scalar(dw)
            dh0 = scalar(dh)
            ratio0 = scalar(ratio)

            box_xyxy = to_xyxy_original(box_input, W, H, dw0, dh0, ratio0)

            gt_input = targets["boxes"].squeeze().cpu().numpy()

            assert gt_input.shape == (4,)

            gt_xyxy = to_xyxy_original(gt_input, W, H, dw0, dh0, ratio0)

            unit_geom = xyxy_to_normalized_cxcywh(box_xyxy, orig_w, orig_h).astype(np.float32)

            gt_geom = xyxy_to_normalized_cxcywh(gt_xyxy, orig_w, orig_h).astype(np.float32)

            assert unit_geom.shape == (10, 4)
            assert gt_geom.shape == (4,)
            assert np.isfinite(unit_geom).all()
            assert np.isfinite(gt_geom).all()
            assert np.isfinite(scores_np).all()

            # Audit rather than silently clipping/changing boxes.
            assert np.all(
                (unit_geom >= 0) & (unit_geom <= 1)
            ), f"Out-of-range unit geometry: {cli.split}:{i}"

            assert np.all(
                (gt_geom >= 0) & (gt_geom <= 1)
            ), f"Out-of-range GT geometry: {cli.split}:{i}"

            ious = iou_one_to_many(box_xyxy, gt_xyxy)

            records["idx"].append(i)
            records["unit_feat"].append(feat[0].cpu().numpy().astype(np.float32))
            records["unit_geom"].append(unit_geom)
            records["unit_score"].append(scores_np)
            records["unit_valid"].append(np.ones(10, dtype=np.bool_))
            records["text_feat"].append(text_np)
            records["text_mask"].append(text_valid)
            records["gt_geom"].append(gt_geom)

            native_ious.append(float(ious[native_idx]))
            oracle_ious.append(float(ious.max()))

            metadata.append(
                {
                    "idx": i,
                    "split": cli.split,
                    "sample_id": f"{cli.split}:{i:06d}",
                    "image_id": Path(image_path).stem,
                    "image_path": image_path,
                    "caption": str(captions[0]),
                    "native_idx": native_idx,
                }
            )

            if i < 3 or (i + 1) % 1000 == 0:
                print(
                    "[EXPORT]",
                    cli.split,
                    i + 1,
                    "native_idx=",
                    native_idx,
                    "native_iou=",
                    round(float(ious[native_idx]), 6),
                    "text_len=",
                    len(text_valid),
                    flush=True,
                )

    h1.remove()
    h2.remove()

    # Dynamic padding, with NO token truncation.
    # Each split can have a different L; UniDUB supports this.
    max_text_len = max(x.shape[0] for x in records["text_feat"])

    text_feat = np.zeros((n, max_text_len, 256), dtype=np.float32)
    text_mask = np.zeros((n, max_text_len), dtype=np.bool_)

    for i, (feat, valid) in enumerate(zip(records["text_feat"], records["text_mask"])):
        L = feat.shape[0]

        text_feat[i, :L] = feat
        text_mask[i, :L] = valid

    arrays = {
        "idx": np.asarray(records["idx"], dtype=np.int64),
        "unit_feat": np.stack(records["unit_feat"]).astype(np.float32),
        "unit_geom": np.stack(records["unit_geom"]).astype(np.float32),
        "unit_score": np.stack(records["unit_score"]).astype(np.float32),
        "unit_valid": np.stack(records["unit_valid"]).astype(np.bool_),
        "text_feat": text_feat,
        "text_mask": text_mask,
        "gt_geom": np.stack(records["gt_geom"]).astype(np.float32),
    }

    # Compare against the previously verified native Val export.
    if cli.reference_npz:
        with np.load(cli.reference_npz, allow_pickle=False) as ref:

            for key in [
                "idx",
                "unit_geom",
                "unit_score",
                "unit_valid",
                "gt_geom",
            ]:
                old = ref[key][:n]
                new = arrays[key]

                if key in ("idx", "unit_valid"):
                    assert np.array_equal(old, new), key
                    diff = 0.0
                else:
                    diff = float(np.max(np.abs(old - new)))
                    assert diff < 1e-5, (key, diff)

                print("[REFERENCE MATCH]", key, "max_diff=", diff, flush=True)

    base = np.asarray(native_ious)
    oracle = np.asarray(oracle_ious)

    base_correct = base >= 0.5
    oracle_correct = oracle >= 0.5

    summary = {
        "split": cli.split,
        "N": n,
        "K": 10,
        "epoch": int(ckpt["epoch"]),
        "host_seed": int(args.seed),
        "max_text_len": int(max_text_len),
        "unit_dim": 256,
        "text_dim": 256,
        "text_mask_semantics": "true_is_valid",
        "native_acc50": float(base_correct.mean()),
        "native_miou": float(base.mean()),
        "oracle_acc50": float(oracle_correct.mean()),
        "oracle_miou": float(oracle.mean()),
        "recoverable_errors": int(((~base_correct) & oracle_correct).sum()),
        "max_class_head_error": max_head_error,
        "shapes": {k: list(v.shape) for k, v in arrays.items()},
    }

    if cli.limit == 0 and cli.check_reference:
        reference_metrics = {
            "val": (0.8219, 0.7319),
            "test": (0.8189, 0.7294),
        }

        if cli.split in reference_metrics:
            expected_acc, expected_miou = reference_metrics[cli.split]

            assert abs(summary["native_acc50"] - expected_acc) < 5e-4, "Native Acc mismatch"

            assert abs(summary["native_miou"] - expected_miou) < 5e-4, "Native mIoU mismatch"

    out = Path(cli.out)
    manifest = Path(cli.manifest)

    out.parent.mkdir(parents=True, exist_ok=True)
    manifest.parent.mkdir(parents=True, exist_ok=True)

    arrays["image_ids"] = np.asarray([m["image_id"] for m in metadata])
    np.savez_compressed(out, **arrays)

    with manifest.open("w", encoding="utf-8") as f:
        for item in metadata:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    out.with_suffix(".json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n========== FINAL SUMMARY ==========")
    print(json.dumps(summary, indent=2))
    print("NPZ:", out)
    print("MANIFEST:", manifest)
    print("EXPORT PASS", flush=True)


if __name__ == "__main__":
    main()
