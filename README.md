# UniDUB

**Bridging the Semantic-Spatial Decision Gap in Remote Sensing Visual Grounding**

Shiya Li, Yong Feng, Wengang Zhang, Qianwen Yu, Baohua Qiang, Mingliang Zhou, and Fulin Luo

[Method](#method) · [Results](#dior-rsvg-results) · [Examples](#qualitative-results) · [Quick start](#quick-start) · [Reproduction](#reproduction) · [Host adapters](docs/adapters.md) · [Citation](#citation)

## Overview

UniDUB (Unified Decision-Unit Bridge) refines the final prediction of a frozen visual grounding model. It chooses among the boxes the model already produced. It can correct a ranking error only if the candidate pool contains a box that covers the intended object.

For *“The storage tank on the right”*, the top-ranked box misses the target entirely. The sixth-ranked box has an IoU of **0.983** with the target, yet its native score trails the winner by just **0.00026**. We call this mismatch between the native ranking and the spatial evidence available in the pool the **semantic-spatial decision gap**.

<p align="center">
  <a href="docs/motivation.png"><img src="docs/motivation.png" width="570" alt="Two DIOR-RSVG examples. The top-ranked boxes miss the requested tank and overpass. The best available boxes rank sixth and seventh, with IoUs of 0.983 and 0.941."></a>
</p>

*Figure 1.* Orange marks the native winner. Purple marks the candidate with the highest IoU against the ground truth (dashed green). This oracle comparison uses annotations for analysis only. UniDUB needs no target annotations at inference.

## Method

1. **Semantic-spatial challenger nomination.** One branch matches each box to the expression. A second branch compares valid candidates using their relative positions, sizes and overlap. The scorer fuses both branches with the native scores and nominates the highest-scoring box.
2. **Reliability-aware pairwise acceptance.** If the winner and challenger agree, UniDUB keeps the native box. Otherwise, an affine head uses 10 decision features and 6 branch features to predict rescue, damage and neutral outcomes. UniDUB switches boxes when the rescue logit minus the damage logit reaches a threshold calibrated on validation data.

[![UniDUB architecture. The two scoring branches nominate a challenger and supply evidence for deciding whether to replace the native prediction.](docs/architecture.png)](docs/architecture.png)

*Figure 2.* The diagram illustrates the acceptance rule with candidate 2 as the native winner and candidate 4 as the challenger. The scores and decision are schematic. For the same scene, the measured Grounding DINO run in [Figure 5(c)](#qualitative-results) retained the native box.

## DIOR-RSVG results

Each row compares **Acc&#64;0.5 / mIoU (%)** on a fixed candidate pool. Test N counts referring expressions. We use up to 10 candidates per expression, a 1% validation damage budget and seeds 13, 23 and 37. The last column gives the paired accuracy difference between UniDUB and Auxiliary MLP in percentage points, with a 95% image-cluster bootstrap confidence interval.

| Frozen interface | Test N | Native | Auxiliary MLP | UniDUB | Δ Acc (pp) [95% CI] |
| --- | ---: | ---: | ---: | ---: | ---: |
| Grounding DINO | 7,422 | 56.58 / 51.56 | 65.22 / 58.92 | 66.18 / 59.80 | +0.96 [+0.55, +1.38] |
| GAgent-cand. | 7,422 | 52.10 / 47.80 | 77.91 / 70.42 | 78.32 / 70.78 | +0.41 [+0.13, +0.71] |
| PropVG | 7,422 | 58.02 / 48.14 | 58.90 / 48.74 | 58.99 / 48.78 | +0.09 [−0.06, +0.26] |
| PIZA | 7,422 | 73.74 / 66.30 | 75.19 / 67.58 | 75.33 / 67.73 | +0.14 [−0.01, +0.29] |
| MDETR | 7,500 | 33.01 / 27.59 | 34.90 / 29.31 | 34.98 / 29.34 | +0.08 [−0.13, +0.28] |
| PC²F | 7,500 | 81.89 / 72.94 | 81.94 / 72.97 | 81.97 / 72.98 | +0.03 [−0.05, +0.11] |

UniDUB improves mean accuracy and mIoU over native selection on all six interfaces. The paired accuracy gains over Auxiliary MLP are clearest on Grounding DINO and GAgent-cand. The intervals for the other four interfaces include zero.

**Compare methods within a row.** The first four interfaces use image-disjoint splits. MDETR and PC²F use the official expression-level split, which permits image overlap. PIZA uses the highest native score across its accumulated progressive pool. GAgent-cand. denotes the detector and text-filtered candidate interface of GroundingAgent.

[Per-seed results](docs/reference.csv) · [Split sizes](docs/counts.csv) · [Evaluation protocol](docs/experiments.md#statistical-analysis)

## Accuracy–damage trade-off

A replacement causes **damage** when it turns a correct native prediction into an incorrect one. The damage rate divides these events by the total number of test expressions. The validation budget controls threshold selection. Realized test damage can exceed that budget.

<p align="center">
  <a href="docs/tradeoff.png"><img src="docs/tradeoff.png" width="575" alt="Accuracy gain over native selection versus test damage on Grounding DINO and GAgent-cand. Circles, squares and triangles indicate 0.1%, 1% and 5% validation budgets."></a>
</p>

*Figure 4.* The green curve shows UniDUB (Pairwise-16). With a 1% validation budget, UniDUB reduces test damage relative to always taking the challenger. Damage falls from 7.73% to 1.15% on Grounding DINO and from 2.38% to 0.98% on GAgent-cand. Accuracy drops by 0.11 and 1.45 percentage points, respectively.

## Qualitative results

[![Four Grounding DINO cases. UniDUB corrects a baseball-field error, protects a correct prediction, rejects a correct tank and fails to nominate the requested tennis court.](docs/qualitative.png)](docs/qualitative.png)

*Figure 5.* Orange denotes the native box and blue the challenger. Bold IoU values identify the final selections. All four Grounding DINO examples use the same threshold, θ = 0.905.

- **(a) Successful rescue.** Switching to the upper-right baseball field raises IoU from 0.000 to 0.994.
- **(b) Damage prevention.** Rejecting the challenger preserves a correct box with IoU 0.993.
- **(c) Missed rescue.** The scorer finds the correct tank, but the acceptance score of 0.597 falls below the threshold.
- **(d) Nomination failure.** The correct tennis court ranks eighth after fusion. Neither box available to the acceptance head is correct.

## Installation

Use Python 3.9 or later with [PyTorch](https://pytorch.org/get-started/locally/) 2.1 or later and NumPy 1.23 or later. The core plugin runs on CPU or CUDA. Exporting candidates requires the corresponding host framework.

```bash
git clone https://github.com/lsy0728/UniDUB.git
cd UniDUB
python -m pip install -e .
```

## Quick start

Run these commands from the repository root. The demo uses synthetic 27-dimensional descriptors and a short CPU training run. It needs no dataset or host checkpoint. Use fresh output directories for each run.

```bash
python -m unittest discover -s tests -v
python tools/synthetic.py data/demo
python -m unidub train --host gagent --train data/demo/train.npz --val data/demo/val.npz --run runs/demo --device cpu --epochs 2 --seeds 13
python -m unidub evaluate --run runs/demo --data data/demo/test.npz --out outputs/demo --device cpu
python -m unidub predict --run runs/demo --data data/demo/unlabeled.npz --out outputs/unlabeled --device cpu
```

The demo checks the pipeline. Its scores have no benchmark interpretation. `runs/demo` contains the scorer, acceptance parameters, validation history and threshold. `outputs/demo/metrics.json` contains per-seed metrics and their summary. Prediction archives retain the input order and include candidate indices, selected boxes, evidence and decision scores.

## Reproduction

1. Obtain [DIOR-RSVG](https://github.com/ZhanYang-nwpu/RSVG-pytorch) and the frozen host implementation and weights. Check the [checkpoint identifiers](docs/checkpoints.csv) and [split sizes](docs/counts.csv).
2. Follow the [host export guide](docs/adapters.md) to generate the candidate archives. Existing caches must satisfy the [input contract](docs/experiments.md#input-contract).
3. Train and evaluate UniDUB. This example compares the final prediction with native selection on Grounding DINO.

```bash
python -m unidub train --host gdino --train data/gdino/train.npz --val data/gdino/val.npz --run runs/gdino
python -m unidub evaluate --run runs/gdino --data data/gdino/test.npz --out outputs/gdino
python -m unidub.compare outputs/gdino
```

To evaluate the three validation budgets in Figure 4 for this run, keep the learned weights fixed and recalibrate the threshold on the validation split.

```bash
python -m unidub.sweep --run runs/gdino --val data/gdino/val.npz --test data/gdino/test.npz --depths 10 --budgets 0.001 0.01 0.05 > sweep.csv
```

The [experiment guide](docs/experiments.md) describes matched scorers, acceptance controls, image-grouped cross-fitting, pool depth and paired intervals. This release includes the plugin, host adapters, split IDs and aggregate measurements. It excludes host pretraining, full datasets, raw annotations, caches and weights. See the [verification scope](docs/experiments.md#verification-scope) for tested configurations and remaining reproduction limits.

## Citation

```bibtex
@misc{li_unidub,
  title  = {{UniDUB}: Bridging the Semantic-Spatial Decision Gap in Remote Sensing Visual Grounding},
  author = {Li, Shiya and Feng, Yong and Zhang, Wengang and Yu, Qianwen and Qiang, Baohua and Zhou, Mingliang and Luo, Fulin},
  note   = {Research manuscript}
}
```

## Acknowledgments

Figures 1, 2 and 5 use imagery and referring expressions from [DIOR-RSVG](https://github.com/ZhanYang-nwpu/RSVG-pytorch) by Yang Zhan, Zhitong Xiong and Yuan Yuan, based on DIOR. We formatted the examples for display and added boxes, scores and annotations. The authors specify research-only use and list [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) in the dataset repository. Please cite the [dataset paper](https://doi.org/10.1109/TGRS.2023.3250471) when using DIOR-RSVG.

We thank the authors of Grounding DINO, GroundingAgent, PropVG, PIZA, MDETR and PC²F. Please follow the terms of each host implementation and checkpoint.
