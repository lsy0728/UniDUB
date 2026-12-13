import argparse
import json
import os
import traceback
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from mmengine.config import Config
from mmengine.dataset.base_dataset import Compose
from mmengine.registry import init_default_scope


def load_state_dict_smart(adapter_ckpt, base_ckpt=None):
    merged = {}

    if base_ckpt:
        base = torch.load(base_ckpt, map_location="cpu")
        base_sd = base.get("state_dict", base)
        merged.update(base_sd)
        print(f"[loaded base ckpt] {base_ckpt} keys={len(base_sd)}", flush=True)

    if adapter_ckpt:
        adapter = torch.load(adapter_ckpt, map_location="cpu")
        adapter_sd = adapter.get("state_dict", adapter)
        merged.update(adapter_sd)
        print(f"[loaded adapter ckpt] {adapter_ckpt} keys={len(adapter_sd)}", flush=True)

    if not merged:
        raise RuntimeError("No checkpoint weights loaded.")

    return merged


def build_model(config, adapter_ckpt, base_ckpt, device):
    print("[build model]", flush=True)
    init_default_scope("mmdet")

    cfg = Config.fromfile(config)
    model_cfg = cfg._cfg_dict.model

    model_type = model_cfg.get("type", None)
    model_type_str = str(model_type)

    is_train_like = (
        model_type_str == "PizaAdapterGroundingDINO"
        or "PizaAdapterGroundingDINO" in model_type_str
        or "bbox_history_encoder_path" in model_cfg
        or "use_bbox_history_encoder" in model_cfg
        or "use_bbox_history_encoder_embed" in model_cfg
    )

    print(
        "[model_type]",
        model_type,
        "as_str=",
        model_type_str,
        "is_train_like=",
        is_train_like,
        flush=True,
    )

    if is_train_like:
        from mmdet.registry import MODELS

        init_default_scope("mmdet")
        model_cfg["type"] = "PizaAdapterGroundingDINO"
        model = MODELS.build(model_cfg)
        print("[build model via registry] PizaAdapterGroundingDINO", flush=True)
    else:
        # Demo config contains a `type` key, but DemoPizaAdapterGroundingDINO
        # is constructed directly rather than through the registry.
        if "type" in model_cfg:
            try:
                model_cfg.pop("type")
            except Exception:
                del model_cfg.type
        raise ValueError("Use the PizaAdapterGroundingDINO training config")
        print("[build model via demo class]", type(model).__name__, flush=True)

    state_dict = load_state_dict_smart(adapter_ckpt=adapter_ckpt, base_ckpt=base_ckpt)

    # strict=False still errors on shape-mismatched same-name tensors.
    # For the DIOR 5e route, shapes should match; this fallback only protects
    # the demo route from crashing on incompatible adapter-width keys.
    try:
        msg = model.load_state_dict(state_dict, strict=False)
    except RuntimeError as e:
        if "size mismatch" not in str(e):
            raise
        model_sd = model.state_dict()
        filtered = {}
        skipped = []
        for k, v in state_dict.items():
            if k in model_sd and tuple(model_sd[k].shape) != tuple(v.shape):
                skipped.append((k, tuple(v.shape), tuple(model_sd[k].shape)))
                continue
            filtered[k] = v
        print(f"[filtered shape-mismatch keys] {len(skipped)}", flush=True)
        for item in skipped[:30]:
            print("  [skip]", item, flush=True)
        if len(skipped) > 30:
            print("  ...", flush=True)
        msg = model.load_state_dict(filtered, strict=False)

    print("[load_state_dict]", msg, flush=True)

    model.to(device)
    model.eval()

    # Exporter-only API compatibility wrappers. These do not modify PIZA source.
    attach_piza_inference_return_compat(model)
    attach_piza_zero_crop_guard(model)

    print("[model ready]", device, flush=True)
    return model


def attach_piza_inference_return_compat(model):
    """Runtime-only wrapper for exporter.

    Some PIZA code paths return:
        (results_list, entities, is_rec_tasks)
    while predict() expects:
        (results_list, entities, is_rec_tasks, eos)

    We do not modify the model source file. For exporting only, if eos is
    absent, we append a False tensor so the original predict() can continue.
    """
    if not hasattr(model, "inference_with_crop"):
        return model

    if getattr(model, "_v5_ret_compat_attached", False):
        return model

    _orig_inference_with_crop = model.inference_with_crop

    def _wrapped_inference_with_crop(batch_inputs, *args, **kwargs):
        ret = _orig_inference_with_crop(batch_inputs, *args, **kwargs)
        if isinstance(ret, tuple) and len(ret) == 3:
            eos = torch.tensor(False, device=batch_inputs.device)
            return ret[0], ret[1], ret[2], eos
        return ret

    model.inference_with_crop = _wrapped_inference_with_crop
    model._v5_ret_compat_attached = True
    print("[attached exporter-only inference return compat wrapper]", flush=True)
    return model


def attach_piza_zero_crop_guard(model):
    """Exporter-only guard for degenerate progressive crops.

    Some progressive zoom steps can produce a crop whose height or width is 0.
    MMDet resize then crashes with division by zero. This wrapper does not
    change model weights or source files; it only sanitizes invalid crop images
    during V5 export so the collector can continue.
    """
    if not hasattr(model, "pipeline"):
        return model

    if getattr(model, "_v5_zero_crop_guard_attached", False):
        return model

    _orig_pipeline = model.pipeline

    def _guarded_pipeline(results):
        try:
            img = results.get("img", None) if isinstance(results, dict) else None
            if img is not None and hasattr(img, "shape"):
                shape = img.shape
                if len(shape) >= 2:
                    h, w = int(shape[0]), int(shape[1])
                    if h <= 0 or w <= 0:
                        c = int(shape[2]) if len(shape) >= 3 else 3
                        new_h = max(h, 1)
                        new_w = max(w, 1)
                        dtype = getattr(img, "dtype", np.uint8)
                        results = dict(results)
                        results["img"] = np.zeros((new_h, new_w, c), dtype=dtype)
                        results["img_shape"] = (new_h, new_w)
                        results["ori_shape"] = (new_h, new_w)
                        model._v5_zero_crop_fixed_count = (
                            getattr(model, "_v5_zero_crop_fixed_count", 0) + 1
                        )
                        print(
                            f"[zero-crop guard] fixed crop shape={shape} -> {(new_h, new_w, c)} "
                            f"count={model._v5_zero_crop_fixed_count}",
                            flush=True,
                        )
        except Exception as e:
            print("[zero-crop guard warning]", repr(e), flush=True)

        return _orig_pipeline(results)

    model.pipeline = _guarded_pipeline
    model._v5_zero_crop_guard_attached = True
    model._v5_zero_crop_fixed_count = 0
    print("[attached exporter-only zero-crop guard]", flush=True)
    return model


def build_pipeline():
    test_pipeline_custom = [
        dict(type="LoadImageFromFile", backend_args=None, imdecode_backend="pillow"),
        dict(type="LoadAnnotations", with_bbox=True),
        dict(
            type="PackDetInputs",
            meta_keys=(
                "img_id",
                "img_path",
                "ori_shape",
                "img_shape",
                "scale_factor",
                "text",
                "custom_entities",
                "tokens_positive",
            ),
        ),
    ]
    return Compose(test_pipeline_custom)


def load_coco_like_ann(ann_path):
    with open(ann_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    images = data.get("images", [])
    anns = data.get("annotations", [])

    ann_by_image = {}
    for a in anns:
        ann_by_image.setdefault(a["image_id"], []).append(a)

    items = []
    for img in images:
        img_id = img["id"]
        img_anns = ann_by_image.get(img_id, [])
        if not img_anns:
            continue

        # Our converted DIOR-RSVG format is one-expression-one-image.
        ann = img_anns[0]

        text = (
            img.get("caption", None)
            or img.get("expression", None)
            or img.get("phrase", None)
            or ann.get("caption", None)
            or ann.get("expression", None)
            or ann.get("phrase", None)
            or ann.get("text", None)
        )

        if text is None:
            text = ""

        x, y, w, h = [float(v) for v in ann["bbox"]]
        gt_xyxy = [x, y, x + w, y + h]

        item = {
            "img_id": img_id,
            "ann_id": ann.get("id", img_id),
            "file_name": img["file_name"],
            "width": img.get("width", None),
            "height": img.get("height", None),
            "text": text,
            "tokens_positive": img.get("tokens_positive", ann.get("tokens_positive", None)),
            "gt_xyxy": gt_xyxy,
            "raw_img": img,
            "raw_ann": ann,
        }
        items.append(item)

    print(
        f"[loaded annotations] images={len(images)} anns={len(anns)} usable_items={len(items)}",
        flush=True,
    )
    return items


def run_one_sample(model, pipeline, item, img_root, tmp_jsonl, device):
    img_path = Path(img_root) / item["file_name"]

    if tmp_jsonl.exists():
        tmp_jsonl.unlink()

    os.environ["V5_PIZA_ZOOM_JSONL"] = str(tmp_jsonl)

    image_org = Image.open(img_path).convert("RGB")
    image = np.array(image_org)

    text = item.get("text", "") or ""
    raw_tokens_positive = [[[0, len(text)]]]

    # MMDetection GroundingDINO/PIZA create_positive_map expects:
    #   tokens_positive = [ [[beg, end], ...], ... ]
    # For one referring object, this is:
    #   [[[beg, end]]]
    # DIOR COCO json usually stores:
    #   [[beg, end]]
    # so normalize to triple-list here.
    def _normalize_tokens_positive(tp, text_len):
        if tp is None:
            return [[[0, text_len]]]

        # If someone accidentally used dict form {0: [[beg,end]]}, convert values.
        if isinstance(tp, dict):
            vals = []
            for k in sorted(tp.keys(), key=lambda x: int(x)):
                v = tp[k]
                if (
                    isinstance(v, (list, tuple))
                    and len(v) == 2
                    and all(isinstance(x, (int, float)) for x in v)
                ):
                    vals.append([[int(v[0]), int(v[1])]])
                else:
                    vals.append([[int(a), int(b)] for a, b in v])
            return vals if vals else [[[0, text_len]]]

        # One span: [beg, end] -> [[[beg, end]]]
        if (
            isinstance(tp, (list, tuple))
            and len(tp) == 2
            and all(isinstance(x, (int, float)) for x in tp)
        ):
            return [[[int(tp[0]), int(tp[1])]]]

        # List of spans for one object: [[beg, end], ...] -> [[[beg,end], ...]]
        if isinstance(tp, (list, tuple)) and len(tp) > 0:
            if all(
                isinstance(x, (list, tuple))
                and len(x) == 2
                and all(isinstance(y, (int, float)) for y in x)
                for x in tp
            ):
                return [[[int(a), int(b)] for a, b in tp]]

            # Already object-wise: [[[beg,end], ...], ...]
            if all(isinstance(obj, (list, tuple)) for obj in tp):
                ok = True
                out = []
                for obj in tp:
                    if len(obj) == 0:
                        out.append([[0, text_len]])
                        continue
                    if all(isinstance(span, (list, tuple)) and len(span) == 2 for span in obj):
                        out.append([[int(a), int(b)] for a, b in obj])
                    else:
                        ok = False
                        break
                if ok and out:
                    return out

        return [[[0, text_len]]]

    tokens_positive = _normalize_tokens_positive(raw_tokens_positive, len(text))

    gt_xyxy = [
        0.0,
        0.0,
        1.0,
        1.0,
    ]  # Placeholder for the MMDetection container. Labels are attached in enrich_row.
    x1, y1, x2, y2 = gt_xyxy

    # Feed annotation into the MMDet pipeline. This avoids creating an empty
    # gt_instances object in the first place.
    pipeline_input = dict(
        img_path=str(img_path),
        dataset_mode="VG",
        text=text,
        custom_entities=False,
        tokens_positive=tokens_positive,
        sample_idx=item.get("ann_id", 0),
        img=image,
        instances=[dict(bbox=[x1, y1, x2, y2], bbox_label=0, ignore_flag=0,)],
    )

    data = pipeline(pipeline_input)
    batch_data_samples = [data["data_samples"]]
    ds = batch_data_samples[0]

    # Training-version PIZA accesses these fields both as metainfo and sometimes
    # as direct DetDataSample attributes.
    meta = dict(
        img_id=item.get("img_id", item.get("ann_id", 0)),
        sample_idx=item.get("ann_id", 0),
        dataset_mode="VG",
        text=text,
        custom_entities=False,
        tokens_positive=tokens_positive,
        ori_shape=(item.get("height", image.shape[0]), item.get("width", image.shape[1])),
    )
    try:
        ds.set_metainfo(meta)
    except Exception:
        pass

    for k, v in meta.items():
        try:
            setattr(ds, k, v)
        except Exception:
            pass

    # Force overwrite gt_instances. This is the key fix: the old function never
    # directly used item["gt_xyxy"], so gt_instances stayed empty.
    from mmengine.structures import InstanceData

    inst = InstanceData()

    # PizaAdapterGroundingDINO.inference_with_crop() calls:
    #   data_samples.gt_instances.bboxes[i].tolist()
    # Therefore bboxes must be a plain Tensor, not HorizontalBoxes.
    inst.bboxes = torch.tensor([[x1, y1, x2, y2]], dtype=torch.float32)

    inst.labels = torch.tensor([0], dtype=torch.long)
    ds.gt_instances = inst

    if os.environ.get("V5_PIZA_DEBUG_SAMPLE", "0") == "1":
        print("[sample]", item["file_name"], text, "gt_xyxy=", gt_xyxy, flush=True)
        try:
            print("[gt_instances]", ds.gt_instances.bboxes, flush=True)
        except Exception as e:
            print("[gt_instances print failed]", repr(e), flush=True)

    batch_inputs = torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0).to(device)

    with torch.no_grad():
        _ = model.predict(batch_inputs, batch_data_samples)

    if not tmp_jsonl.exists():
        return []

    rows = []
    with open(tmp_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))

    return rows


def enrich_row(row, item, global_idx):
    sample_uid = f"dior_ann={item['ann_id']}|img={item['file_name']}|idx={global_idx}"

    row["sample_uid"] = sample_uid
    row["gt_xyxy"] = item["gt_xyxy"]

    meta = row.get("metainfo", {}) or {}
    raw_img = item.get("raw_img", {}) or {}
    raw_ann = item.get("raw_ann", {}) or {}

    meta.update(
        {
            "sample_uid": sample_uid,
            "caption": item["text"],
            "file_name": item["file_name"],
            "dior_img_id": item["img_id"],
            "dior_ann_id": item["ann_id"],
            "source_xml": raw_img.get("source_xml", None),
            "source_split_id": raw_img.get("source_split_id", None),
            "source_obj_idx": raw_img.get("source_obj_idx", None),
            "width": item.get("width", raw_img.get("width", None)),
            "height": item.get("height", raw_img.get("height", None)),
            "category_id": raw_ann.get("category_id", None),
        }
    )

    row["metainfo"] = meta
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ann", required=True)
    ap.add_argument("--img-root", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--split-name", required=True)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--chunk-size", type=int, default=1000)
    ap.add_argument("--topm", type=int, default=50)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--config", required=True)
    ap.add_argument("--adapter-ckpt", required=True)
    ap.add_argument("--base-ckpt", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--empty-cache-every", type=int, default=200)
    args = ap.parse_args()

    os.environ["V5_PIZA_TOPM"] = str(args.topm)

    out_dir = Path(args.out_dir)
    chunk_dir = out_dir / "chunks"
    log_dir = out_dir / "logs"
    tmp_dir = out_dir / "tmp"
    chunk_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    items_all = load_coco_like_ann(args.ann)

    end = len(items_all) if args.limit is None else min(len(items_all), args.start + args.limit)
    items = list(enumerate(items_all[args.start : end], start=args.start))

    print("[export range]", args.start, "to", end, "num_items", len(items), flush=True)
    print("[topm]", args.topm, flush=True)
    print("[chunk_size]", args.chunk_size, flush=True)

    # Determine chunks first, so rerun can resume without rebuilding if nothing to do.
    chunks = []
    for chunk_start in range(args.start, end, args.chunk_size):
        chunk_end = min(end, chunk_start + args.chunk_size)
        chunk_len = chunk_end - chunk_start
        chunk_path = (
            chunk_dir
            / f"{args.split_name}_s{chunk_start:06d}_l{chunk_len:04d}_topm{args.topm}.jsonl"
        )
        chunks.append((chunk_start, chunk_end, chunk_path))

    todo_chunks = []
    for c in chunks:
        if c[2].exists() and c[2].stat().st_size > 0 and not args.force:
            print("[skip existing chunk]", c[2], flush=True)
        else:
            todo_chunks.append(c)

    if not todo_chunks:
        print("[all chunks already exist]", flush=True)
        return

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = build_model(args.config, args.adapter_ckpt, args.base_ckpt, device)
    pipeline = build_pipeline()

    total_ok = 0
    total_fail = 0
    total_records = 0
    missing_unit_feat = 0
    missing_text_feat = 0

    item_by_global = dict(items)

    for chunk_start, chunk_end, chunk_path in todo_chunks:
        print(f"\n[chunk start] {chunk_path}", flush=True)

        ok = 0
        fail = 0
        records = 0

        with open(chunk_path, "w", encoding="utf-8") as out:
            for global_idx in range(chunk_start, chunk_end):
                if global_idx not in item_by_global:
                    continue

                item = item_by_global[global_idx]
                tmp_jsonl = tmp_dir / f"tmp_{args.split_name}_{global_idx:06d}.jsonl"

                try:
                    rows = run_one_sample(
                        model=model,
                        pipeline=pipeline,
                        item=item,
                        img_root=args.img_root,
                        tmp_jsonl=tmp_jsonl,
                        device=device,
                    )

                    if len(rows) == 0:
                        raise RuntimeError("collector produced zero rows")

                    for row in rows:
                        row = enrich_row(row, item, global_idx)
                        if row.get("unit_feat", None) is None:
                            missing_unit_feat += 1
                        if row.get("text_feat", None) is None:
                            missing_text_feat += 1
                        out.write(json.dumps(row, ensure_ascii=False) + "\n")
                        records += 1

                    ok += 1
                    total_ok += 1
                    total_records += len(rows)

                    if (global_idx - chunk_start + 1) % 20 == 0:
                        print(
                            f"[ok] idx={global_idx} ann={item['ann_id']} units={len(rows)} "
                            f"chunk_ok={ok} chunk_fail={fail}",
                            flush=True,
                        )

                except Exception as e:
                    fail += 1
                    total_fail += 1
                    log_path = log_dir / f"sample_{global_idx:06d}.log"
                    with open(log_path, "w", encoding="utf-8") as lf:
                        lf.write(f"idx={global_idx}\n")
                        lf.write(f"file={item.get('file_name')}\n")
                        lf.write(f"text={item.get('text')}\n")
                        lf.write(str(e) + "\n\n")
                        lf.write(traceback.format_exc())
                    print(
                        f"[fail] idx={global_idx} ann={item['ann_id']} log={log_path}", flush=True
                    )

                finally:
                    if tmp_jsonl.exists():
                        tmp_jsonl.unlink()
                    if (
                        args.empty_cache_every > 0
                        and (global_idx + 1) % args.empty_cache_every == 0
                    ):
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()

        print(f"[chunk done] ok={ok} fail={fail} records={records} out={chunk_path}", flush=True)

    print("\n[done]", flush=True)
    print("samples_ok:", total_ok, flush=True)
    print("samples_fail:", total_fail, flush=True)
    print("zoom_records:", total_records, flush=True)
    print("records_without_unit_feat:", missing_unit_feat, flush=True)
    print("records_without_text_feat:", missing_text_feat, flush=True)
    print("chunks_dir:", chunk_dir, flush=True)
    print("No merged JSONL is created. Convert directly from chunks.", flush=True)


if __name__ == "__main__":
    main()
