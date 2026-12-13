import argparse
import json
import sys
from functools import partial
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, SequentialSampler

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))

import util.misc as utils
from datasets import build_dataset
from models import build_model
from util import box_ops


def load_mdetr_args(dataset_config_path, device, batch_size, num_workers, split):
    import main as mdetr_main

    parser = argparse.ArgumentParser("MDETR inner args", parents=[mdetr_main.get_args_parser()])
    args = parser.parse_args(["--dataset_config", dataset_config_path])

    with open(dataset_config_path, "r") as f:
        cfg = json.load(f)
    vars(args).update(cfg)

    args.dataset_config = dataset_config_path
    args.device = device
    args.batch_size = batch_size
    args.num_workers = num_workers
    args.eval = True
    args.test = split == "test"

    # Export V5 units from the host baseline, not from V4-DSE attention-bias host.
    # If the config has DSE fields from previous experiments, force-disable them.
    if hasattr(args, "dse_bridge"):
        args.dse_bridge = False

    return args


def box_iou_aligned_many(unit_geom, gt_geom):
    """
    unit_geom: [B,K,4] normalized cxcywh
    gt_geom:   [B,4] normalized cxcywh
    return:    [B,K]
    """
    pred_xyxy = box_ops.box_cxcywh_to_xyxy(unit_geom)
    gt_xyxy = box_ops.box_cxcywh_to_xyxy(gt_geom).unsqueeze(1)

    lt = torch.maximum(pred_xyxy[..., :2], gt_xyxy[..., :2])
    rb = torch.minimum(pred_xyxy[..., 2:], gt_xyxy[..., 2:])
    wh = (rb - lt).clamp(min=0)
    inter = wh[..., 0] * wh[..., 1]

    area_p = (pred_xyxy[..., 2] - pred_xyxy[..., 0]).clamp(min=0) * (
        pred_xyxy[..., 3] - pred_xyxy[..., 1]
    ).clamp(min=0)

    area_g = (gt_xyxy[..., 2] - gt_xyxy[..., 0]).clamp(min=0) * (
        gt_xyxy[..., 3] - gt_xyxy[..., 1]
    ).clamp(min=0)

    union = (area_p + area_g - inter).clamp(min=1e-8)
    return inter / union


def pad_text_feat(text_feat, text_valid, max_text_len):
    """
    text_feat:  [B,T,C]
    text_valid: [B,T], True means valid token
    return:
      out_feat: [B,L,C]
      out_mask: [B,L]
      truncated_count: int
    """
    b, t, c = text_feat.shape
    l = max_text_len

    out_feat = text_feat.new_zeros((b, l, c))
    out_mask = torch.zeros((b, l), dtype=torch.bool, device=text_feat.device)

    keep = min(t, l)
    out_feat[:, :keep] = text_feat[:, :keep]
    out_mask[:, :keep] = text_valid[:, :keep]

    truncated = int(max(t - l, 0) * b)
    return out_feat, out_mask, truncated


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_config", required=True)
    parser.add_argument(
        "--annotations", required=True, help="COCO-style split with id and file_name"
    )
    parser.add_argument("--resume", required=True)
    parser.add_argument("--split", required=True, choices=["train", "val", "test"])
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--topk", type=int, default=100)
    parser.add_argument("--max_text_len", type=int, default=64)
    parser.add_argument("--save_fp16", action="store_true")
    parser.add_argument("--allow_no_feat", action="store_true")
    args_cli = parser.parse_args()

    args = load_mdetr_args(
        dataset_config_path=args_cli.dataset_config,
        device=args_cli.device,
        batch_size=args_cli.batch_size,
        num_workers=args_cli.num_workers,
        split=args_cli.split,
    )

    device = torch.device(args_cli.device)

    print("========== Export MDETR decision units for UniDUB-V5 ==========")
    print("split:", args_cli.split)
    print("checkpoint:", args_cli.resume)
    print("dataset_config:", args_cli.dataset_config)
    print("topk:", args_cli.topk)
    print("max_text_len:", args_cli.max_text_len)

    print("\n========== Build model ==========")
    model, criterion, contrastive_criterion, qa_criterion, weight_dict = build_model(args)

    ckpt = torch.load(args_cli.resume, map_location="cpu")
    if "model_ema" in ckpt and ckpt["model_ema"] is not None:
        state = ckpt["model_ema"]
        print("[info] loading model_ema")
    elif "model" in ckpt:
        state = ckpt["model"]
        print("[info] loading model")
    else:
        state = ckpt
        print("[info] loading raw state_dict")

    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f"[load] missing={len(missing)} unexpected={len(unexpected)}")
    if missing:
        print("[load] first missing:", missing[:10])
    if unexpected:
        print("[load] first unexpected:", unexpected[:10])

    model.to(device)
    model.eval()

    print("\n========== Build dataset ==========")
    image_set = "train" if args_cli.split == "train" else "val"
    dataset = build_dataset("dior_rsvg", image_set=image_set, args=args)
    print("[dataset] samples:", len(dataset))

    loader = DataLoader(
        dataset,
        batch_size=args_cli.batch_size,
        sampler=SequentialSampler(dataset),
        drop_last=False,
        collate_fn=partial(utils.collate_fn, False),
        num_workers=args_cli.num_workers,
    )

    all_idx = []
    all_unit_score = []
    all_unit_geom = []
    all_gt_geom = []
    all_unit_valid = []
    all_unit_feat = []
    all_text_feat = []
    all_text_mask = []

    n_text_truncated = 0
    raw_top1_iou_sum = 0.0
    raw_top1_hit = 0
    oracle_iou_sum = 0.0
    oracle_hit = 0
    total = 0

    for step, batch_dict in enumerate(loader):
        samples = batch_dict["samples"].to(device)
        targets = batch_dict["targets"]
        captions = [t["caption"] for t in targets]

        memory_cache = model(samples, captions, encode_and_save=True)
        outputs = model(samples, captions, encode_and_save=False, memory_cache=memory_cache)

        logits = outputs["pred_logits"]  # [B,Q,C+1]
        boxes = outputs["pred_boxes"].clamp(0, 1)  # [B,Q,4], normalized cxcywh

        prob = F.softmax(logits, dim=-1)
        score = 1.0 - prob[:, :, -1]  # [B,Q], non-background score

        bsz, q = score.shape
        k = min(args_cli.topk, q)

        top = torch.topk(score, k=k, dim=1)
        top_idx = top.indices
        top_score = top.values

        gather_box_idx = top_idx[:, :, None].expand(bsz, k, 4)
        top_boxes = boxes.gather(1, gather_box_idx)

        gt_geom = torch.stack([t["boxes"][0].to(device) for t in targets], dim=0).clamp(0, 1)

        if "proj_queries" in outputs and "proj_tokens" in outputs:
            query_feat = outputs["proj_queries"]  # [B,Q,C]
            gather_feat_idx = top_idx[:, :, None].expand(bsz, k, query_feat.shape[-1])
            top_query_feat = query_feat.gather(1, gather_feat_idx)

            text_feat = outputs["proj_tokens"]  # [B,T,C]
            text_valid = ~memory_cache["text_attention_mask"].bool()
            text_feat_pad, text_mask_pad, n_trunc = pad_text_feat(
                text_feat=text_feat, text_valid=text_valid, max_text_len=args_cli.max_text_len,
            )
            n_text_truncated += n_trunc
        else:
            if not args_cli.allow_no_feat:
                raise RuntimeError(
                    "MDETR outputs do not contain proj_queries/proj_tokens. "
                    "Please make sure contrastive_align_loss=True in config, "
                    "or rerun with --allow_no_feat for geometry-only diagnostic."
                )
            top_query_feat = None
            text_feat_pad = None
            text_mask_pad = None

        unit_valid = torch.ones_like(top_score, dtype=torch.bool)

        iou = box_iou_aligned_many(top_boxes, gt_geom)
        raw_iou = iou[:, 0]
        best_iou = iou.max(dim=1).values

        raw_top1_iou_sum += float(raw_iou.sum().cpu())
        raw_top1_hit += int((raw_iou >= 0.5).sum().cpu())
        oracle_iou_sum += float(best_iou.sum().cpu())
        oracle_hit += int((best_iou >= 0.5).sum().cpu())
        total += bsz

        idx = []
        for t in targets:
            image_id = t["image_id"]
            if torch.is_tensor(image_id):
                idx.append(int(image_id.item()))
            else:
                idx.append(int(image_id))
        idx = torch.tensor(idx, dtype=torch.long, device=device)

        all_idx.append(idx.cpu().numpy().astype("int64"))
        all_unit_score.append(top_score.cpu().numpy().astype("float32"))
        all_unit_geom.append(top_boxes.cpu().numpy().astype("float32"))
        all_gt_geom.append(gt_geom.cpu().numpy().astype("float32"))
        all_unit_valid.append(unit_valid.cpu().numpy().astype("bool"))

        if top_query_feat is not None:
            if args_cli.save_fp16:
                all_unit_feat.append(top_query_feat.cpu().numpy().astype("float16"))
                all_text_feat.append(text_feat_pad.cpu().numpy().astype("float16"))
            else:
                all_unit_feat.append(top_query_feat.cpu().numpy().astype("float32"))
                all_text_feat.append(text_feat_pad.cpu().numpy().astype("float32"))
            all_text_mask.append(text_mask_pad.cpu().numpy().astype("bool"))

        if (step + 1) % 200 == 0:
            print(
                f"[export] step={step+1}/{len(loader)} samples={total} "
                f"raw_acc50={raw_top1_hit/max(total,1):.4f} "
                f"raw_miou={raw_top1_iou_sum/max(total,1):.4f} "
                f"oracle_acc50={oracle_hit/max(total,1):.4f}"
            )

    idx = np.concatenate(all_idx, axis=0)
    unit_score = np.concatenate(all_unit_score, axis=0)
    unit_geom = np.concatenate(all_unit_geom, axis=0)
    gt_geom = np.concatenate(all_gt_geom, axis=0)
    unit_valid = np.concatenate(all_unit_valid, axis=0)

    save_dict = {
        "idx": idx,
        "unit_score": unit_score,
        "unit_geom": unit_geom,
        "gt_geom": gt_geom,
        "unit_valid": unit_valid,
    }

    if all_unit_feat:
        save_dict["unit_feat"] = np.concatenate(all_unit_feat, axis=0)
        save_dict["text_feat"] = np.concatenate(all_text_feat, axis=0)
        save_dict["text_mask"] = np.concatenate(all_text_mask, axis=0)

    out_path = Path(args_cli.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    annotations = json.loads(Path(args_cli.annotations).read_text(encoding="utf8"))
    names = {int(i["id"]): Path(i["file_name"]).stem for i in annotations["images"]}
    save_dict["image_ids"] = np.asarray([names[int(i)] for i in idx])
    np.savez_compressed(out_path, **save_dict)

    report = {
        "split": args_cli.split,
        "checkpoint": args_cli.resume,
        "dataset_config": args_cli.dataset_config,
        "n": int(unit_score.shape[0]),
        "topk": int(unit_score.shape[1]),
        "raw_top1_acc50": raw_top1_hit / max(total, 1),
        "raw_top1_miou": raw_top1_iou_sum / max(total, 1),
        "oracle_acc50": oracle_hit / max(total, 1),
        "oracle_miou": oracle_iou_sum / max(total, 1),
        "has_unit_feat": "unit_feat" in save_dict,
        "has_text_feat": "text_feat" in save_dict,
        "unit_feat_shape": list(save_dict["unit_feat"].shape) if "unit_feat" in save_dict else None,
        "text_feat_shape": list(save_dict["text_feat"].shape) if "text_feat" in save_dict else None,
        "text_truncated_token_count_upper_bound": n_text_truncated,
    }
    report_path = out_path.with_suffix(".report.json")
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n========== SAVED ==========")
    print(out_path)
    print(report_path)
    for k2, v in save_dict.items():
        print(k2, v.shape, v.dtype)
    print("\n========== EXPORT REPORT ==========")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
