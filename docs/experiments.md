# Experiment guide

## Input contract

Use one NumPy archive per split. Each row corresponds to an expression. Store boxes in the same coordinate frame for candidates and targets. Keep the same native ordering for all candidate fields. The loader takes the first K columns, so prepare the correct pool before slicing. For depth sweeps, use descending native score order. A mask identifies padding.

| Key | Shape | Meaning |
| --- | --- | --- |
| `unit_score` | N × K | Raw scores, higher is better |
| `unit_valid` | N × K | Boolean mask with at least one valid entry per row |
| `unit_geom` | N × K × 4 | Normalized center x, center y, width, height |
| `unit_feat` | N × K × D | Frozen per-box descriptors |
| `text_feat` | N × D or N × T × D | Expression descriptor or tokens |
| `text_mask` | N × T | Required for tokens. True marks padding in Grounding DINO and valid tokens in MDETR and PC²F |
| `gt_geom` | N × 4 | Target in the same box convention. Used by train and evaluate only |
| `image_ids` | N | Stable image identifiers, repeated for expressions sharing an image. Preserve leading zeros |

Use numeric arrays, Booleans and Unicode strings. All numeric inputs including padding must be finite. A sibling `train.images.txt` containing one image ID per line takes precedence over embedded IDs in `train.npz`. The same convention applies to other splits. Filename stems can also provide IDs. Image IDs are required for grouped fitting and paired intervals. The loader places a split on the selected device.

## Training

The host remains frozen. Widths are 320 for D=256, 620 for D=64 and 835 for D=27. Width adjustment for the two pointwise controls is in [model.py](../unidub/model.py). Full scorers have 468,227, 343,691 and 319,865 parameters respectively, plus 51 parameters for the affine outcome head.

- AdamW uses a learning rate of 0.0003, weight decay of 0.0001, batch size 256 and 15 epochs. The fused branch predicts the best-IoU index and the auxiliary branch predicts a soft target proportional to exp(20 IoU). Both terms have unit weight.
- The first eight SHA-256 bytes of the UTF-8 image ID, interpreted as an unsigned big-endian integer modulo three, determine the fold. Each scorer trained on two folds predicts the held-out fold after its last epoch. Fold seeds are 113, 114 and 115.
- Only held-out disagreements train the outcome head. Neutral, rescue and damage are labels 0, 1 and 2. The label compares the native and nominated boxes at IoU ≥ 0.5. Features are standardized using held-out training predictions, with a standard deviation floor of 0.0001 and clipping to ±8. An affine classifier is fitted with L-BFGS and a weight penalty of 0.003. Its decision statistic is the rescue logit minus the damage logit.
- For each final seed, validation correct count selects the epoch, breaking ties by mean IoU and then the earliest epoch. The head is shared across final seeds within the same host and scorer. A separate validation threshold maximizes rescue count minus damage count within the budget. Tied scores are kept together. No positive feasible gain means retain all, recorded as a null threshold.
- The damage denominator is **all expressions**. A validation budget imposes no guarantee on the realized test damage rate. Never tune the threshold on test data.

## Controls

Pass the flags below to `python -m unidub train` and use separate run directories. All learned scorers use the same candidate cache and supervision. Native accuracy, pool oracle, direct accuracy, pair oracle and nomination errors are recorded during evaluation. Native uses the highest valid host score. The first maximum wins ties.

| Question | Setting |
| --- | --- |
| How far do native scores alone go? | `--kind score_only` uses 36 score-derived features at K=10 and direct nomination |
| What does an auxiliary MLP learn? | `--kind aux_mlp` |
| What does independent box–text matching contribute? | `--kind semantic_pointwise` |
| How much does geometric attention add? | `--kind generic` retains attention without pair geometry |
| What is the full model? | `--kind semantic_relation --policy pair16` |

Use `direct_acc` and `pair_oracle` to compare nominations independently of acceptance. The metric `nrr` divides potential rescues by covered native errors. An undefined denominator is recorded as null. Final mIoU averages all accepted or retained boxes, including failures.

To compare acceptance policies, keep the kind and seeds fixed. Options are `direct`, `margin`, `utility`, `pair10` and `pair16`. The first ten features describe fused and native margins, scores, challenger rank and box change. The extra six describe branch gaps and margins, semantic entropy and branch agreement. Rerunning training with the same seed can differ across platforms. Verify identical challenger indices before attributing a change to acceptance.

## Statistical analysis

```bash
python -m unidub.compare outputs/gdino outputs/gdino_mlp
python -m unidub.sweep --run runs/gdino --val data/gdino/val.npz --test data/gdino/test.npz --depths 1 3 5 10 --budgets 0.001 0.01 0.05 > sweep.csv
python -m unidub.expressions /path/to/DIOR-RSVG data/manifests/test.jsonl data/gdino/test.npz > groups.json
```

Comparison subtracts the second result directory from the first, defaulting to native. It checks aligned seeds, image IDs, IoUs, native indices and masks. It averages changes over seeds per expression, then resamples whole images 5,000 times with seed 20261209. Values and percentile intervals are in percentage points. Keep exactly the same row order.

The sweep keeps learned parameters fixed and recalibrates each operating point on validation. K=1 is a coverage reference. Larger depths require caches with that many candidates. For an independent image subset, restrict the **test rows only** using previously audited image IDs, and retain the full-validation threshold. For the archived MDETR and PC²F runs this subset had 1,921 expressions on 1,656 images. Its distribution differs from the full test set.

The expression utility returns groups in input order and a deterministic same-image pair manifest. Relative expressions take precedence over absolute position words. Pair construction matches descriptions and boxes to XML annotations, requires the same named category and different normalized expressions, and excludes target pairs with IoU ≥ 0.3. Hash order selects one pair per image and at most 512 images. This command prepares the analysis. Intervention requires a separate host forward pass with the chosen category prompt.

## Verification scope

The packaged core loaded 54 historical scorer state dictionaries across six interfaces, three scorers and three final seeds. Validation threshold replay and final index replay were checked on archived pair features. All 402,192 row-level decisions matched. This counts repeated evaluations of the same expressions. A second CPU check recomputed scores from cached features for all 7,422 GAgent-cand. test expressions and 256 Grounding DINO inputs across nine runs each. All 69,102 native, challenger and selected index triples matched. These checks use private research artifacts. The public tests use synthetic data and require no research artifacts.

The exporter scripts require their own host environments. They were syntax checked and adapted for portable paths. A complete fresh run from pixels through all six host frameworks has not been performed for this release.
