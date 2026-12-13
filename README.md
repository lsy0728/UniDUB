# UniDUB

**Bridging the Semantic-Spatial Decision Gap in Remote Sensing Visual Grounding**

Shiya Li, Yong Feng, Wengang Zhang, Qianwen Yu, Baohua Qiang, Mingliang Zhou, and Fulin Luo

[Quick start](#quick-start) · [Host adapters](docs/adapters.md) · [Experiments](docs/experiments.md) · [Reference results](docs/reference.csv)

UniDUB refines the last decision of a frozen visual grounding model. Given an image and a referring expression, the host supplies a ranked set of boxes. UniDUB can return only a box in that set.

![UniDUB architecture. A box–text matcher and geometry-aware candidate comparison nominate a challenger. A second decision accepts it or keeps the native prediction.](docs/architecture.png)

1. **Nominate a challenger.** A box–text matching branch scores each candidate individually. A second branch compares it with the other valid candidates using relative geometry. Their fused scores nominate one candidate.
2. **Decide whether to switch.** When the challenger differs from the native prediction, a three-class outcome head uses 10 pair features and 6 branch features to estimate rescue, damage and neutral outcomes. Validation data determine the replacement threshold. Agreement always retains the native box.

## Quick start

The plugin runs on CPU or CUDA with Python 3.9+, NumPy and PyTorch. Host-specific frameworks are needed only for exporting candidates. Run the commands from this directory in a fresh environment. Install the PyTorch build for your platform first if needed.

```bash
python -m pip install -e .
python -m unittest discover -s tests -v
python tools/synthetic.py data/demo
python -m unidub train --host gagent --train data/demo/train.npz --val data/demo/val.npz --run runs/demo --device cpu --epochs 2 --seeds 13
python -m unidub evaluate --run runs/demo --data data/demo/test.npz --out outputs/demo --device cpu
python -m unidub predict --run runs/demo --data data/demo/unlabeled.npz --out outputs/unlabeled --device cpu
```

This smoke test uses generated 27-dimensional features and a short training schedule. It requires no downloads after installation. Its accuracy has no scientific interpretation. Choose fresh output directories for each run.

`runs/demo` holds the scorer, acceptance parameters, validation history and calibrated threshold. `outputs/demo/metrics.json` contains seed-level metrics and their mean and sample standard deviation. Each prediction archive contains candidate indices, selected boxes, evidence and decision scores in input order. `predict` works without target annotations.

## DIOR-RSVG results

Acc@0.5 and mIoU are percentages. Each cell reports **Acc / mIoU**. Learned methods use the mean of seeds 13, 23 and 37. Each row uses one fixed candidate pool of up to ten boxes per expression and a 1% validation damage budget.

| Frozen interface | Test expressions | Native | Auxiliary MLP | UniDUB |
| --- | ---: | ---: | ---: | ---: |
| Grounding DINO | 7,422 | 56.58 / 51.56 | 65.22 / 58.92 | 66.18 / 59.80 |
| GAgent-cand. | 7,422 | 52.10 / 47.80 | 77.91 / 70.42 | 78.32 / 70.78 |
| PropVG | 7,422 | 58.02 / 48.14 | 58.90 / 48.74 | 58.99 / 48.78 |
| PIZA candidate pool | 7,422 | 73.74 / 66.30 | 75.19 / 67.58 | 75.33 / 67.73 |
| MDETR | 7,500 | 33.01 / 27.59 | 34.90 / 29.31 | 34.98 / 29.34 |
| PC²F | 7,500 | 81.89 / 72.94 | 81.94 / 72.97 | 81.97 / 72.98 |

**Compare methods within a row.** The first four interfaces use image-disjoint splits. MDETR and PC²F use the benchmark expression split, where some images recur across splits. PIZA uses the highest native score across its accumulated progressive pool. GAgent-cand. covers the detector and text-filtered candidates. Small differences in means can be within sampling uncertainty.

## Reproduction

1. Obtain DIOR-RSVG and the chosen frozen host implementation and weights separately. Check the [checkpoint identifiers](docs/checkpoints.csv) and [split sizes](docs/counts.csv).
2. Follow the [export guide](docs/adapters.md) in the corresponding host environment. Existing caches can be used directly if they satisfy the [interface contract](docs/experiments.md#input-contract).
3. Train the plugin and evaluate it in the core environment.

```bash
python -m unidub train --host gdino --train data/gdino/train.npz --val data/gdino/val.npz --run runs/gdino
python -m unidub evaluate --run runs/gdino --data data/gdino/test.npz --out outputs/gdino
python -m unidub.compare outputs/gdino
```

The [experiment guide](docs/experiments.md) covers the matched scorers, acceptance controls, cross-fitting, validation budgets, pool depth and paired confidence intervals. The repository contains code, image split IDs and aggregate measurements. External host repositories, training datasets, annotations, feature caches and weights are distributed separately by their respective owners. This release does not include host pretraining or a complete reproduction of every supplementary experiment.

## Citation

```bibtex
@misc{li_unidub,
  title  = {{UniDUB}: Bridging the Semantic-Spatial Decision Gap in Remote Sensing Visual Grounding},
  author = {Li, Shiya and Feng, Yong and Zhang, Wengang and Yu, Qianwen and Qiang, Baohua and Zhou, Mingliang and Luo, Fulin},
  note   = {Research manuscript}
}
```

## Acknowledgments

We thank the authors of DIOR-RSVG, Grounding DINO, GroundingAgent, PropVG, PIZA, MDETR and PC²F. Please cite the dataset and host implementations you use and follow their respective terms.
