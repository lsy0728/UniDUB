#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Export PropVG decision units for UniDUB.

This is a host adapter/exporter, not a PropVG-specific selector.

It exports a unified npz format:
    unit_score: [N, K]
    unit_geom:  [N, K, 4] normalized cx,cy,w,h
    unit_feat:  [N, K, C]
    text_feat:  [N, C] by default, pooled text feature
    gt_geom:    [N, 4] normalized cx,cy,w,h
    unit_valid: [N, K]
    idx:        [N]
    filename/expression/split as metadata

Important:
- By default it uses raw PropVG scores/boxes.
- Use --use-filtered only if you intentionally want official filtered path.
- First run with --probe-only to inspect which internal tensors are available.
"""

import argparse
import os
import os.path as osp
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch
from torch import nn
from tqdm import tqdm
from mmcv import Config

from propvg.datasets import build_dataset, build_dataloader, extract_data
from propvg.models import build_model
from propvg.utils import load_checkpoint
from propvg.apis import set_random_seed


# -------------------------
# Basic tensor utilities
# -------------------------


def is_float_tensor(x: Any) -> bool:
    return torch.is_tensor(x) and torch.is_floating_point(x)


def is_int_tensor(x: Any) -> bool:
    return torch.is_tensor(x) and x.dtype in (
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
        torch.uint8,
    )


def as_tensor(x: Any) -> torch.Tensor:
    if torch.is_tensor(x):
        return x
    return torch.as_tensor(x)


def to_cpu_float(x: Any) -> torch.Tensor:
    return as_tensor(x).detach().float().cpu()


def to_list4(x: torch.Tensor) -> List[float]:
    return [float(v) for v in x.view(4).tolist()]


def xyxy_to_cxcywh_norm(
    boxes_xyxy: torch.Tensor, image_width: float, image_height: float
) -> torch.Tensor:
    """boxes_xyxy: [...,4], absolute xyxy in model input coordinates."""
    boxes = boxes_xyxy.float()
    x1, y1, x2, y2 = boxes.unbind(-1)
    cx = (x1 + x2) * 0.5 / image_width
    cy = (y1 + y2) * 0.5 / image_height
    w = (x2 - x1).clamp_min(0.0) / image_width
    h = (y2 - y1).clamp_min(0.0) / image_height
    out = torch.stack([cx, cy, w, h], dim=-1)
    return out.clamp(0.0, 1.0)


def flatten_named(obj: Any, prefix: str = "") -> Iterable[Tuple[str, Any]]:
    """Flatten nested dict/list/tuple to named leaves."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            name = f"{prefix}.{k}" if prefix else str(k)
            yield from flatten_named(v, name)
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            name = f"{prefix}.{i}" if prefix else str(i)
            yield from flatten_named(v, name)
    else:
        yield prefix, obj


def tensor_summary(x: torch.Tensor) -> str:
    return f"shape={tuple(x.shape)} dtype={x.dtype} device={x.device}"


# -------------------------
# Candidate extraction
# -------------------------


def get_candidates_with_order(ppred_bbox: Dict[str, Any], use_filtered: bool = False):
    """Return scores/boxes sorted by score desc, plus the sorting order.

    scores_raw/boxes_raw are in the original PropVG output order.
    order maps sorted rank -> original output index.
    """
    if use_filtered and "filtered_scores" in ppred_bbox and "filtered_boxes" in ppred_bbox:
        scores = ppred_bbox["filtered_scores"]
        boxes = ppred_bbox["filtered_boxes"]
        score_key = "filtered"
    else:
        scores = ppred_bbox["scores"]
        boxes = ppred_bbox["boxes"]
        score_key = "raw"

    scores = to_cpu_float(scores).view(-1)
    boxes = to_cpu_float(boxes).view(-1, 4)
    order = torch.argsort(scores, descending=True)
    return scores[order], boxes[order], order.cpu(), scores, boxes, score_key


# -------------------------
# Feature tensor tap
# -------------------------


class TensorTap:
    """Forward hook collector.

    It is deliberately generic because PropVG internals may differ slightly
    across local code versions.
    """

    def __init__(
        self,
        model: nn.Module,
        keywords: List[str],
        max_records: int = 256,
        max_elements: int = 30_000_000,
    ):
        self.keywords = [k.lower() for k in keywords if k]
        self.max_records = max_records
        self.max_elements = max_elements
        self.records: List[Tuple[str, torch.Tensor]] = []
        self.handles = []

        for name, module in model.named_modules():
            lname = name.lower()
            if not name:
                continue
            if any(k in lname for k in self.keywords):
                self.handles.append(module.register_forward_hook(self._make_hook(name)))

    def _make_hook(self, name: str):
        def hook(module, inputs, output):
            if len(self.records) >= self.max_records:
                return
            self._collect(output, name)

        return hook

    def _collect(self, obj: Any, name: str):
        if len(self.records) >= self.max_records:
            return

        if is_float_tensor(obj):
            if 2 <= obj.ndim <= 5 and obj.numel() <= self.max_elements:
                self.records.append((name, obj.detach()))
            return

        if isinstance(obj, dict):
            for k, v in obj.items():
                self._collect(v, f"{name}.{k}")
        elif isinstance(obj, (list, tuple)):
            for i, v in enumerate(obj):
                self._collect(v, f"{name}.{i}")

    def clear(self):
        self.records.clear()

    def close(self):
        for h in self.handles:
            h.remove()
        self.handles.clear()


def tensor_to_bnc(x: torch.Tensor, batch_size: int) -> Optional[torch.Tensor]:
    """Convert common decoder/query tensor layouts to [B,N,C]."""
    t = x.detach()

    # [num_layers, B, N, C] -> last layer
    if t.ndim == 4 and t.shape[1] == batch_size:
        t = t[-1]

    # [B, num_layers, N, C] -> last layer
    elif t.ndim == 4 and t.shape[0] == batch_size:
        t = t[:, -1]

    # [num_layers, N, B, C] -> last layer -> [N,B,C]
    elif t.ndim == 4 and t.shape[2] == batch_size:
        t = t[-1].transpose(0, 1)

    # [B, N, C]
    if t.ndim == 3 and t.shape[0] == batch_size:
        return t

    # [N, B, C] -> [B,N,C]
    if t.ndim == 3 and t.shape[1] == batch_size:
        return t.transpose(0, 1)

    return None


def choose_unit_feature_tensor(
    records: List[Tuple[str, torch.Tensor]],
    batch_size: int,
    min_units: int,
    prefer_name: str = "",
    verbose: bool = False,
) -> Tuple[Optional[str], Optional[torch.Tensor]]:
    """Choose a candidate/query feature tensor and convert to [B,N,C]."""
    candidates = []
    prefer_name = prefer_name.lower().strip()

    for name, tensor in records:
        bnc = tensor_to_bnc(tensor, batch_size)
        if bnc is None:
            continue

        b, n, c = bnc.shape
        if b != batch_size:
            continue
        if n < min_units:
            continue
        if c < 16:
            continue

        lname = name.lower()
        score = 0
        if prefer_name and prefer_name in lname:
            score += 1000
        for kw, val in [
            ("decoder", 120),
            ("query", 100),
            ("transformer", 80),
            ("head", 60),
            ("refer", 50),
            ("proposal", 50),
            ("bbox", 30),
            ("class", -40),
            ("mask", -60),
            ("loss", -80),
        ]:
            if kw in lname:
                score += val
        if n <= 512:
            score += 50
        if 64 <= c <= 1024:
            score += 20

        candidates.append((score, name, bnc))

    candidates.sort(key=lambda x: x[0], reverse=True)

    if verbose:
        print("[Unit feature candidates]")
        for score, name, bnc in candidates[:30]:
            print(f"  score={score:5d} name={name} shape={tuple(bnc.shape)}")

    if not candidates:
        return None, None

    return candidates[0][1], candidates[0][2]


def choose_text_feature_tensor(
    records: List[Tuple[str, torch.Tensor]],
    batch_size: int,
    prefer_name: str = "",
    verbose: bool = False,
) -> Tuple[Optional[str], Optional[torch.Tensor]]:
    """Choose text/lang/word feature tensor, return [B,C] pooled or [B,L,C]."""
    candidates = []
    prefer_name = prefer_name.lower().strip()

    for name, tensor in records:
        t = tensor.detach()
        lname = name.lower()

        if prefer_name and prefer_name not in lname:
            # If user specifies a text tensor name, only consider matched tensors.
            continue

        if not any(k in lname for k in ["text", "word", "lang", "sent", "sentence", "caption"]):
            if not prefer_name:
                continue

        # [B,L,C]
        if t.ndim == 3 and t.shape[0] == batch_size and t.shape[-1] >= 16:
            b_l_c = t
        # [L,B,C] -> [B,L,C]
        elif t.ndim == 3 and t.shape[1] == batch_size and t.shape[-1] >= 16:
            b_l_c = t.transpose(0, 1)
        # [B,C]
        elif t.ndim == 2 and t.shape[0] == batch_size and t.shape[-1] >= 16:
            b_l_c = t.unsqueeze(1)
        else:
            continue

        score = 0
        if prefer_name and prefer_name in lname:
            score += 1000
        for kw, val in [
            ("text", 120),
            ("word", 100),
            ("lang", 100),
            ("sentence", 80),
            ("sent", 60),
            ("caption", 60),
            ("encoder", 20),
            ("decoder", -60),
            ("mask", -80),
        ]:
            if kw in lname:
                score += val

        candidates.append((score, name, b_l_c))

    candidates.sort(key=lambda x: x[0], reverse=True)

    if verbose:
        print("[Text feature candidates from hooks]")
        for score, name, b_l_c in candidates[:30]:
            print(f"  score={score:5d} name={name} shape={tuple(b_l_c.shape)}")

    if not candidates:
        return None, None

    return candidates[0][1], candidates[0][2]


def find_embedding_module(model: nn.Module) -> Optional[Tuple[str, nn.Embedding]]:
    embs = []
    for name, module in model.named_modules():
        if isinstance(module, nn.Embedding):
            embs.append((name, module))
    if not embs:
        return None

    # Prefer a real word embedding over tiny embeddings.
    embs.sort(key=lambda x: (x[1].num_embeddings, x[1].embedding_dim), reverse=True)
    return embs[0]


def text_feature_from_model_inputs(
    model_inputs: Dict[str, Any], model: nn.Module, batch_size: int, verbose: bool = False
):
    """Try to build text features from model input token ids and an embedding layer."""
    embed_info = find_embedding_module(model)
    if embed_info is None:
        return None, None, None

    emb_name, emb = embed_info
    device = next(model.parameters()).device

    token_candidates = []
    for name, x in flatten_named(model_inputs):
        if not is_int_tensor(x):
            continue
        if x.ndim != 2:
            continue
        if x.shape[0] != batch_size:
            continue

        lname = name.lower()

        # Never treat masks as token ids.
        if "mask" in lname or "attention_mask" in lname:
            continue

        if not any(
            k in lname
            for k in ["word", "text", "sent", "caption", "token", "input", "ref_expr", "expr_inds"]
        ):
            continue

        x_cpu = x.detach().cpu()
        max_id = int(x_cpu.max().item()) if x_cpu.numel() else 0
        min_id = int(x_cpu.min().item()) if x_cpu.numel() else 0
        if min_id < 0 or max_id >= emb.num_embeddings:
            continue

        score = 0
        for kw, val in [
            ("word", 100),
            ("text", 80),
            ("token", 70),
            ("sent", 50),
            ("caption", 50),
            ("input", 20),
        ]:
            if kw in lname:
                score += val

        token_candidates.append((score, name, x))

    token_candidates.sort(key=lambda x: x[0], reverse=True)

    if verbose:
        print(
            f"[Embedding] chosen={emb_name} num_embeddings={emb.num_embeddings} dim={emb.embedding_dim}"
        )
        print("[Token id candidates]")
        for score, name, ids in token_candidates[:20]:
            print(f"  score={score:5d} name={name} shape={tuple(ids.shape)} dtype={ids.dtype}")

    if not token_candidates:
        return None, None, None

    _, token_name, token_ids = token_candidates[0]
    token_ids = token_ids.to(device)
    with torch.no_grad():
        text_tokens = emb(token_ids)

    # Save pooled text feature by default to keep npz small.
    mask = token_ids.ne(0).float()
    denom = mask.sum(dim=1, keepdim=True).clamp_min(1.0)
    pooled = (text_tokens * mask.unsqueeze(-1)).sum(dim=1) / denom

    return f"{emb_name}({token_name})", pooled.detach(), mask.detach().bool()


def pool_text_feature(
    text_tokens: torch.Tensor, text_mask: Optional[torch.Tensor] = None
) -> torch.Tensor:
    """Return [B,C]."""
    if text_tokens.ndim == 2:
        return text_tokens
    if text_tokens.ndim != 3:
        raise ValueError(f"text_tokens must be [B,C] or [B,L,C], got {tuple(text_tokens.shape)}")

    if text_mask is None:
        return text_tokens.mean(dim=1)

    mask = text_mask.float()
    denom = mask.sum(dim=1, keepdim=True).clamp_min(1.0)
    return (text_tokens * mask.unsqueeze(-1)).sum(dim=1) / denom


# -------------------------
# Direct feature from prediction dict
# -------------------------

DIRECT_UNIT_FEAT_KEYS = [
    "unit_feat",
    "unit_feats",
    "query_feat",
    "query_feats",
    "proposal_feat",
    "proposal_feats",
    "candidate_feat",
    "candidate_feats",
    "refer_feat",
    "refer_feats",
    "roi_feat",
    "roi_feats",
    "features",
    "feats",
]


def direct_unit_features_from_ppred(ppred: Dict[str, Any]) -> Optional[torch.Tensor]:
    for key in DIRECT_UNIT_FEAT_KEYS:
        if key not in ppred:
            continue
        x = ppred[key]
        if not is_float_tensor(x):
            x = torch.as_tensor(x)
        x = x.detach().float().cpu()
        if x.ndim == 2 and x.shape[-1] >= 16:
            return x
        if x.ndim == 3 and x.shape[0] == 1 and x.shape[-1] >= 16:
            return x[0]
    return None


# -------------------------
# Main export
# -------------------------


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    parser.add_argument("--load-from", required=True)
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--out", required=True)
    parser.add_argument("--topk", type=int, default=20)
    parser.add_argument("--max-samples", type=int, default=-1)
    parser.add_argument("--use-filtered", action="store_true")

    parser.add_argument("--image-width", type=float, default=384.0)
    parser.add_argument("--image-height", type=float, default=384.0)
    parser.add_argument("--score-threshold", type=float, default=None)
    parser.add_argument("--mask-threshold", type=float, default=None)
    parser.add_argument("--MTD_K", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)

    parser.add_argument(
        "--hook-keywords",
        default="head,transformer,decoder,query,refer,proposal,text,word,lang,sent",
    )
    parser.add_argument(
        "--unit-tensor-name",
        default="",
        help="Optional substring to force unit feature tensor from hooks.",
    )
    parser.add_argument(
        "--text-tensor-name",
        default="",
        help="Optional substring to force text feature tensor from hooks.",
    )
    parser.add_argument("--probe-only", action="store_true")
    parser.add_argument("--verbose-first", action="store_true")
    parser.add_argument(
        "--allow-dummy-feature",
        action="store_true",
        help="Allow geometry-only fallback feature. Do NOT use for formal feature-aware results.",
    )

    parser.add_argument(
        "--save-token-text",
        action="store_true",
        help="Save [N,L,C] token text features if available. Default saves pooled [N,C].",
    )
    parser.add_argument("--feat-dtype", default="float16", choices=["float16", "float32"])
    parser.add_argument("--compressed", action="store_true")

    args = parser.parse_args()

    cfg = Config.fromfile(args.config)
    cfg.distributed = False
    cfg.rank = 0
    cfg.world_size = 1
    cfg.launcher = "none"
    cfg.load_from = args.load_from
    cfg.model.visual_mode = "test"

    if args.batch_size is not None:
        cfg.data.samples_per_gpu = args.batch_size

    if args.score_threshold is not None:
        cfg.model.post_params["score_threshold"] = args.score_threshold
    if args.mask_threshold is not None:
        cfg.model.post_params["mask_threshold"] = args.mask_threshold
    if args.MTD_K is not None:
        cfg.model.head["MTD"]["K"] = args.MTD_K

    if getattr(cfg, "seed", None) is not None:
        set_random_seed(cfg.seed, deterministic=getattr(cfg, "deterministic", False))

    data_cfg = getattr(cfg.data, args.split)
    dataset = build_dataset(data_cfg)
    dataloader = build_dataloader(cfg, dataset)

    model = build_model(cfg.model, word_emb=dataset.word_emb, num_token=dataset.num_token)
    model = model.cuda()
    load_checkpoint(model, load_from=args.load_from)
    model.eval()

    keywords = [x.strip() for x in args.hook_keywords.split(",") if x.strip()]
    tap = TensorTap(model, keywords=keywords)

    feat_np_dtype = np.float16 if args.feat_dtype == "float16" else np.float32

    rows_unit_score = []
    rows_unit_geom = []
    rows_unit_valid = []
    rows_unit_feat = []
    rows_text_feat = []
    rows_text_mask = []
    rows_gt_geom = []
    rows_idx = []
    rows_filename = []
    rows_expression = []
    rows_score_key = []

    selected_unit_tensor_name = None
    selected_text_tensor_name = None
    n_seen = 0

    with torch.no_grad():
        pbar = tqdm(dataloader, desc=f"export PropVG V5 units [{args.split}]")
        for batch_idx, inputs in enumerate(pbar):
            gt_bbox = []

            if "gt_bbox" in inputs:
                if isinstance(inputs["gt_bbox"], torch.Tensor):
                    inputs["gt_bbox"] = [
                        inputs["gt_bbox"][ind] for ind in range(inputs["gt_bbox"].shape[0])
                    ]
                    gt_bbox = [x.clone() for x in inputs["gt_bbox"]]
                else:
                    gt_bbox = [x.clone() for x in inputs["gt_bbox"].data[0]]

            if "gt_mask_rle" in inputs:
                inputs.pop("gt_mask_rle")

            img_metas = inputs["img_metas"].data[0]
            refer_box = [
                gt_bbox_[img_meta["refer_target_index"]].view(-1, 4)[0]
                for img_meta, gt_bbox_ in zip(img_metas, gt_bbox)
            ]

            model_inputs = extract_data(inputs)
            batch_size = len(img_metas)

            tap.clear()
            # Keep the transformed reference box outside the forward boundary.
            for name in list(model_inputs):
                if name.startswith("gt_") or name in (
                    "is_crowd",
                    "mass_center",
                    "refer_target_index",
                ):
                    model_inputs.pop(name)
            for meta in img_metas:
                for name in list(meta):
                    if name.startswith("gt_") or name in ("target", "refer_target_index"):
                        meta.pop(name)
                meta["empty"] = False
            predictions = model(
                **model_inputs,
                return_loss=False,
                gt_mask=None,
                rescale=False,
                with_bbox=True,
                with_mask=True,
            )

            pred_bboxes = predictions["pred_bboxes"]

            # Text features.
            # If --text-tensor-name is specified, prefer hooked text/lang tensor.
            # This avoids the common pitfall of embedding text_attention_mask as token ids.
            if args.text_tensor_name:
                text_hook_name, text_hook_tensor = choose_text_feature_tensor(
                    tap.records,
                    batch_size=batch_size,
                    prefer_name=args.text_tensor_name,
                    verbose=(args.verbose_first and batch_idx == 0),
                )
                if text_hook_tensor is not None:
                    text_name = text_hook_name
                    text_feat_batch = text_hook_tensor
                    text_mask_batch = None
                else:
                    text_name, text_feat_batch, text_mask_batch = text_feature_from_model_inputs(
                        model_inputs,
                        model,
                        batch_size=batch_size,
                        verbose=(args.verbose_first and batch_idx == 0),
                    )
            else:
                # Default: first try model input tokens + embedding; then hooks.
                # The helper below should avoid attention_mask-like tensors.
                text_name, text_feat_batch, text_mask_batch = text_feature_from_model_inputs(
                    model_inputs,
                    model,
                    batch_size=batch_size,
                    verbose=(args.verbose_first and batch_idx == 0),
                )

                if text_feat_batch is None:
                    text_hook_name, text_hook_tensor = choose_text_feature_tensor(
                        tap.records,
                        batch_size=batch_size,
                        prefer_name=args.text_tensor_name,
                        verbose=(args.verbose_first and batch_idx == 0),
                    )
                    if text_hook_tensor is not None:
                        text_name = text_hook_name
                        text_feat_batch = text_hook_tensor
                        text_mask_batch = None

            if text_feat_batch is None:
                msg = (
                    "Could not find text_feat. Run with --probe-only --verbose-first "
                    "and then set --text-tensor-name or check PropVG text input keys."
                )
                if not args.allow_dummy_feature:
                    raise RuntimeError(msg)
                text_feat_batch = torch.zeros(batch_size, 256, device="cuda")
                text_mask_batch = None
                text_name = "DUMMY_TEXT"

            if not args.save_token_text:
                text_feat_save_batch = pool_text_feature(text_feat_batch, text_mask_batch)
                text_mask_save_batch = None
            else:
                if text_feat_batch.ndim == 2:
                    text_feat_save_batch = text_feat_batch.unsqueeze(1)
                    text_mask_save_batch = torch.ones(
                        batch_size, 1, dtype=torch.bool, device=text_feat_batch.device
                    )
                else:
                    text_feat_save_batch = text_feat_batch
                    text_mask_save_batch = text_mask_batch

            # Unit feature: direct ppred features have highest priority.
            # Otherwise select a query/candidate tensor from hooks.
            max_num_cands = 0
            for ppred in pred_bboxes:
                (
                    scores_sorted,
                    boxes_sorted,
                    order,
                    scores_raw,
                    boxes_raw,
                    score_key,
                ) = get_candidates_with_order(ppred, use_filtered=args.use_filtered)
                max_num_cands = max(max_num_cands, int(scores_raw.numel()))

            unit_hook_name, unit_feat_bnc = choose_unit_feature_tensor(
                tap.records,
                batch_size=batch_size,
                min_units=min(args.topk, max_num_cands if max_num_cands > 0 else args.topk),
                prefer_name=args.unit_tensor_name,
                verbose=(args.verbose_first and batch_idx == 0),
            )

            if batch_idx == 0:
                selected_unit_tensor_name = unit_hook_name
                selected_text_tensor_name = text_name
                print("[SELECTED] unit tensor:", selected_unit_tensor_name)
                print("[SELECTED] text tensor:", selected_text_tensor_name)

                print("[Prediction keys sample]")
                if len(pred_bboxes) > 0:
                    print(list(pred_bboxes[0].keys()))

                print("[Model input tensor keys]")
                for name, x in flatten_named(model_inputs):
                    if torch.is_tensor(x):
                        print(f"  {name}: {tensor_summary(x)}")

            if args.probe_only:
                print("\n[Probe-only] First batch collected hook tensors:")
                for name, tensor in tap.records[:120]:
                    print(f"  {name}: {tensor_summary(tensor)}")
                print(
                    "\nProbe finished. Use --unit-tensor-name / --text-tensor-name if auto selection is wrong."
                )
                tap.close()
                return

            if unit_feat_bnc is None:
                if not args.allow_dummy_feature:
                    raise RuntimeError(
                        "Could not find unit_feat from predictions or hooks. "
                        "Run with --probe-only --verbose-first and then set --unit-tensor-name."
                    )
                # Dummy fallback: geometry/score only. Not formal feature-aware.
                unit_feat_bnc = None
                unit_hook_name = "DUMMY_UNIT"

            for i, (ppred, gt, meta) in enumerate(zip(pred_bboxes, refer_box, img_metas)):
                (
                    scores_sorted,
                    boxes_sorted,
                    order,
                    scores_raw,
                    boxes_raw,
                    score_key,
                ) = get_candidates_with_order(ppred, use_filtered=args.use_filtered)

                K = min(args.topk, int(scores_sorted.numel()))
                valid = torch.zeros(args.topk, dtype=torch.bool)
                score_pad = torch.full((args.topk,), -1e4, dtype=torch.float32)
                geom_pad = torch.zeros(args.topk, 4, dtype=torch.float32)

                if K > 0:
                    valid[:K] = True
                    score_pad[:K] = scores_sorted[:K]
                    geom_pad[:K] = xyxy_to_cxcywh_norm(
                        boxes_sorted[:K],
                        image_width=args.image_width,
                        image_height=args.image_height,
                    )

                # Unit feature aligned with sorted candidate order.
                direct_feat = direct_unit_features_from_ppred(ppred)
                if direct_feat is not None:
                    feat_source = direct_feat
                elif unit_feat_bnc is not None:
                    feat_source = unit_feat_bnc[i].detach().float().cpu()
                else:
                    feat_source = None

                if feat_source is None:
                    # Dummy fallback feature: [score, cx,cy,w,h] projected by V5 fallback is better,
                    # but to satisfy feature-aware shape only when explicitly allowed.
                    feat_dim = 5
                    feat_pad = torch.zeros(args.topk, feat_dim, dtype=torch.float32)
                    feat_pad[:, 0] = score_pad
                    feat_pad[:, 1:5] = geom_pad
                else:
                    # If feature count matches raw candidates, sort features using the same score order.
                    if feat_source.ndim != 2:
                        raise RuntimeError(
                            f"unit feature must be [N,C], got {tuple(feat_source.shape)}"
                        )

                    n_feat = int(feat_source.shape[0])
                    if n_feat >= int(scores_raw.numel()):
                        chosen_feat = feat_source[order[:K]]
                    elif n_feat >= K:
                        # Already top-K or not fully aligned. This is acceptable only after probe verification.
                        chosen_feat = feat_source[:K]
                    else:
                        raise RuntimeError(
                            f"unit feature has too few units: feat={tuple(feat_source.shape)}, K={K}, scores={int(scores_raw.numel())}"
                        )

                    feat_dim = int(feat_source.shape[-1])
                    feat_pad = torch.zeros(args.topk, feat_dim, dtype=torch.float32)
                    if K > 0:
                        feat_pad[:K] = chosen_feat[:K].float()

                gt_norm = xyxy_to_cxcywh_norm(
                    gt.view(1, 4).cpu(),
                    image_width=args.image_width,
                    image_height=args.image_height,
                )[0]

                text_i = text_feat_save_batch[i].detach().float().cpu()
                if text_mask_save_batch is not None:
                    text_mask_i = text_mask_save_batch[i].detach().bool().cpu()
                else:
                    text_mask_i = None

                rows_unit_score.append(score_pad.numpy().astype(np.float32))
                rows_unit_geom.append(geom_pad.numpy().astype(np.float32))
                rows_unit_valid.append(valid.numpy().astype(bool))
                rows_unit_feat.append(feat_pad.numpy().astype(feat_np_dtype))
                rows_text_feat.append(text_i.numpy().astype(feat_np_dtype))
                if text_mask_i is not None:
                    rows_text_mask.append(text_mask_i.numpy().astype(bool))
                rows_gt_geom.append(gt_norm.numpy().astype(np.float32))
                rows_idx.append(n_seen)
                rows_filename.append(str(meta.get("filename", "")))
                rows_expression.append(str(meta.get("expression", "")))
                rows_score_key.append(score_key)

                n_seen += 1
                if args.max_samples > 0 and n_seen >= args.max_samples:
                    break

            if args.max_samples > 0 and n_seen >= args.max_samples:
                break

    tap.close()

    os.makedirs(osp.dirname(args.out) or ".", exist_ok=True)

    save_dict = {
        "unit_score": np.stack(rows_unit_score, axis=0),
        "unit_geom": np.stack(rows_unit_geom, axis=0),
        "unit_valid": np.stack(rows_unit_valid, axis=0),
        "unit_feat": np.stack(rows_unit_feat, axis=0),
        "text_feat": np.stack(rows_text_feat, axis=0),
        "gt_geom": np.stack(rows_gt_geom, axis=0),
        "idx": np.asarray(rows_idx, dtype=np.int64),
        "filename": np.asarray(rows_filename, dtype=str),
        "expression": np.asarray(rows_expression, dtype=str),
        "score_key": np.asarray(rows_score_key, dtype=str),
        "split": np.asarray([args.split] * len(rows_idx), dtype=str),
        "unit_tensor_name": np.asarray([str(selected_unit_tensor_name)], dtype=str),
        "text_tensor_name": np.asarray([str(selected_text_tensor_name)], dtype=str),
    }

    if rows_text_mask:
        save_dict["text_mask"] = np.stack(rows_text_mask, axis=0)

    if args.compressed:
        np.savez_compressed(args.out, **save_dict)
    else:
        np.savez(args.out, **save_dict)

    print("[SAVED]", args.out)
    for k, v in save_dict.items():
        if isinstance(v, np.ndarray):
            print(k, v.shape, v.dtype)
    print("[SELECTED] unit tensor:", selected_unit_tensor_name)
    print("[SELECTED] text tensor:", selected_text_tensor_name)


if __name__ == "__main__":
    main()
