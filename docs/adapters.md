# Exporting frozen candidates

Every exporter is an integration script. Use the corresponding host source tree, its dependencies, a compatible DIOR-RSVG dataset loader and a trusted checkpoint. A host may require DIOR-specific modifications absent from a general upstream checkout. This repository supplies the UniDUB integration code. It does not redistribute the host forks or their training configs.

In the following Bash examples set `U` to the absolute path of this repository, `DIOR_ROOT` to the dataset root and `CACHE` to a writable cache directory. Set `CONFIG` and `CKPT` for each host. Run one split at a time, replacing `train` with `val` and `test`. Use the original host environment to load its checkpoints. Some host checkpoints contain serialized training arguments.

```bash
export U="$PWD"
export CACHE="$U/data"
export DIOR_ROOT=/path/to/DIOR-RSVG
export SPLIT=train
mkdir -p "$CACHE"/{gdino,gagent,propvg,piza,mdetr,pccf}
python "$U/tools/dior.py" "$DIOR_ROOT" "$CACHE/manifests"
```

The last command reads `Annotations/*.xml`, `JPEGImages` and the three image ID files in [splits](../splits). Run it once for Grounding DINO or PIZA. It builds a JSONL manifest and one expression per image record in COCO-style JSON. GAgent reads the split lists directly. PropVG requires a host config for the same image split. MDETR and PC²F use the **official expression split** in their host loaders.

Before each export change into the appropriate host repository and run `export PYTHONPATH="$PWD:$PYTHONPATH"`. Check [counts.csv](counts.csv) and [checkpoints.csv](checkpoints.csv). The hashes identify the checkpoints from the experiments. Epoch numbers refer to stored fields, which may start at zero. The GAgent checkpoint was stripped and its stored epoch of −1 gives no best-epoch information.

## Grounding DINO

```bash
python "$U/adapters/gdino/export.py" --config "$CONFIG" --checkpoint "$CKPT" \
  --dior_root "$DIOR_ROOT" --jsonl "$CACHE/manifests/$SPLIT.jsonl" \
  --topk 10 --max_text_len 64 --out "$CACHE/gdino/$SPLIT.npz"
```

Use the Swin-T configuration with the appropriate local BERT path. The script takes the maximum sigmoid token score for each query, selects the top ten and gathers the corresponding last-layer decoder states. The transformer input provides projected BERT tokens. True means padding. The frozen forward call takes pixels and the normalized expression.

## GAgent-cand.

```bash
python "$U/adapters/gagent/detect.py" --weights "$CKPT" --dior-root "$DIOR_ROOT" \
  --split "$SPLIT" --topk 20 --conf 0.001 --iou 0.9 --imgsz 800 --max-det 300 \
  --post-nms-iou 0.95 --filter-by-text-class --fallback-all-if-empty \
  --out "$CACHE/gagent/$SPLIT.jsonl"
python "$U/adapters/gagent/export.py" "$CACHE/gagent/$SPLIT.jsonl" "$CACHE/gagent/$SPLIT.npz"
```

Use the DIOR-adapted YOLO-World detector and its Ultralytics environment. Class aliases in [detect.py](../adapters/gagent/detect.py) filter detections from the text. If no class is recognized or filtering empties the pool, all detections remain eligible. The adapter takes the first ten and pads invalid positions. Empty detections use one zero-box sentinel. The released XML reader requires a description and never substitutes a target class for missing text.

The first 20 descriptor channels use the sorted canonical class vocabulary. Text uses multi-hot class mentions and seven flags for left, right, top, bottom, center, small and large. Candidates use the **detected** class and seven analogous continuous geometry values. Target boxes enter only when constructing labels. The candidate interface excludes downstream agent reasoning.

## PropVG

```bash
python "$U/adapters/propvg/export.py" "$CONFIG" --load-from "$CKPT" --split "$SPLIT" \
  --unit-tensor-name head.decoder_transformer.decoder.layers.2.norms.2 \
  --text-tensor-name head.lan_embedding --batch-size 4 --topk 10 \
  --out "$CACHE/propvg/$SPLIT.npz"
```

Use the original 384 × 384 preprocessing, raw refer scores and the evaluation pipeline for each split. Check the printed feature taps against the two names above. Candidates follow the score permutation. The 256-dimensional projected language sequence is averaged across the saved sequence, including padding in this hook path. The transformed target is retained outside the model call. The reference training stream included three additional sampler rows. Compare actual counts before reproducing a run.

For RefCOCOg UMD, use the corresponding domain checkpoint, input pipeline and training/validation splits. Remove any sampler padding after checking row alignment against the original manifest. Use the **same transformed target** for every PropVG method. The archived test split had 9,602 expressions. This repository does not provide the RefCOCOg dataset conversion pipeline.

## PIZA candidate pool

Use a separate working copy of the PIZA host. The supplied instrumentation inserts the four UniDUB feature taps around existing model operations. It checks for unique anchors and creates a new file. It leaves the source untouched. Inspect the generated file and use it as the detector implementation in the working copy before exporting. An anchor error indicates an incompatible host revision.

```bash
python "$U/adapters/piza/instrument.py" mmdet/models/detectors/piza_adapter_grounding_dino.py \
  "$CACHE/piza/instrumented_detector.py"
# After installing the instrumented detector in the host working copy
P="$CACHE/piza/$SPLIT"
python "$U/adapters/piza/export.py" --config "$CONFIG" --adapter-ckpt "$CKPT" \
  --base-ckpt "$BASE_CKPT" --ann "$CACHE/manifests/$SPLIT.json" \
  --img-root "$DIOR_ROOT/JPEGImages" --out-dir "$P" --split-name "$SPLIT" --topm 50
python "$U/adapters/piza/convert.py" --chunk-glob "$P/chunks/*.jsonl" --k 250 \
  --require-feat --out "$P/pool.npz"
python "$U/adapters/piza/topk.py" --in-npz "$P/pool.npz" --topk 10 \
  --score-mode raw --out-npz "$P.npz"
```

Use the five-step DIOR-finetuned PizaAdapterGroundingDINO configuration. A dummy box and label satisfy the host container during inference. The real target is attached to the resulting records. A zero-height or zero-width crop becomes a zero image with both dimensions at least one before resizing. Each step contributes up to 50 boxes. Candidate features average the corresponding ROI on the crop feature map. The expression uses the first available pooled text descriptor. The native ranking is across the accumulated pool, which differs from taking the last progressive path prediction.

Inspect the failure logs and missing-feature counters. The archived training set retained 26,954 expressions. Regenerating a manifest from all supported annotations can yield a different training count. Do not discard arbitrary rows to force a match.

## MDETR

```bash
python "$U/adapters/mdetr/export.py" --dataset_config "$CONFIG" --resume "$CKPT" \
  --annotations "$ANNOTATIONS" --split "$SPLIT" --batch_size 2 --topk 100 \
  --max_text_len 64 --save_fp16 --out "$CACHE/mdetr/$SPLIT.npz"
```

Run from the MDETR repository with the DIOR-RSVG dataset extension. Set `ANNOTATIONS` to the matching host split JSON. The exporter maps annotation IDs back to image filename stems. Keep the original batch order. The ResNet-101 checkpoint scores queries by one minus background probability. Both 64-dimensional descriptors come from the frozen contrastive projections of the final decoder state and jointly encoded text memory. The loader takes the first ten ranked queries and averages valid text tokens. True means valid.

## PC²F

```bash
export CKPT=/path/to/checkpoint.pth
export ROBERTA_ROOT=/path/to/roberta-base
python "$U/adapters/pccf/export.py" --split "$SPLIT" --limit 0 \
  --manifest "$CACHE/pccf/$SPLIT.jsonl" --out "$CACHE/pccf/$SPLIT.npz"
```

Use the DIOR-RSVG host repo, its tokenizer and any compatibility layer required by its PyTorch version. The original checkpoint stores model arguments. The exporter restores the host seed and all ten filtered queries, captures the decoder and text features, and preserves the sigmoid scores. The forward call receives image dimensions in its target container. Keep the original evaluation order and RNG state for stochastic filtering. True marks valid tokens. Use `--limit 0` for all rows. The optional `--check-reference` verifies the archived validation or test native metrics.
