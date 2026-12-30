<div align="center">

# 🔬 Convolutional vs. Transformer Backbones for Person Re-Identification

### Cross-Dataset Generalization · Domain Adaptation · Computational Efficiency

ResNet-50 · ResNet-50-IBN · ViT-B/16 (plus a DeiT-B/16 pretraining control and a recipe-matched ResNet control)

</div>

## 🧭 Navigation

[Overview](#-overview) · [Background](#-research-background--inspiration) · [Architectures](#%EF%B8%8F-architectures) · [Datasets](#-datasets) · [Results](#-experimental-results) · [Uncertainty](#-statistical-uncertainty) · [Recipe control](#-recipe-matched-control) · [Computational Analysis](#-computational-analysis) · [Reproduction](#-reproduction-guide) · [Limitations](#%EF%B8%8F-limitations--research-considerations)

---

## 🧠 Overview

Can Vision Transformers generalize better than convolutional neural networks when person identity must be recognized across different camera networks?

This research investigates the performance and computational characteristics of CNN-based and transformer-based architectures for Person Re-Identification (Re-ID).

The study focuses on five dimensions:

- 🌍 **Generalization:** how well do models trained on one dataset perform on another?
- 🔄 **Adaptation:** can unlabeled target-domain data improve cross-dataset performance?
- 🧪 **Pretraining control:** how much of the transformer advantage comes from larger pretraining data?
- 🧮 **Training-recipe control:** is the transfer gap caused by the different optimization settings of the ResNet and ViT configurations?
- ⚡ **Efficiency:** what computational cost accompanies the performance of each architecture?

Rather than introducing a new architecture, this work presents an empirical comparison using the FastReID framework.

### 🔎 Research at a Glance

| Research component | Description |
|---|---|
| 🧩 Architectures | ResNet-50, ResNet-50-IBN, ViT-B/16, and a DeiT-B/16 control (ImageNet-1k weights only) |
| 📸 Datasets | Market-1501, DukeMTMC-reID |
| 🌍 Generalization | Bidirectional cross-dataset evaluation |
| 🔄 Adaptation | Adaptive Batch Normalization (AdaBN), ResNets only |
| 🔁 Repeated runs | Three independent runs of each Market-trained backbone (DeiT control: one) |
| 📏 Uncertainty | 95% percentile bootstrap intervals over query identities (10,000 resamples), including paired differences between models |
| 🧮 Recipe control | ResNet-50 and ResNet-50-IBN retrained with the ViT's optimization settings |
| ⚡ Profiling | Parameters, MACs, latency, throughput, memory |
| 🛠️ Framework | FastReID v1.3 |

> **Paper:** *Convolutional versus Transformer Backbones for Person Re-Identification: Cross-Dataset Generalization, Adaptation, and Computational Cost* (S. W. A. Rizvi). This repository holds the code, configurations, per-run logs and per-query results behind it.

> **Research scope:** this is an empirical comparison study. It does not propose a new model or claim to reproduce previously published numerical results. All reported results correspond to experiments documented in this repository.

---

## 🎓 Research Background & Inspiration

This project is inspired by the author's earlier postgraduate research in Person Re-Identification, conducted as part of the MS Data Science programme at FAST National University of Computer and Emerging Sciences (FAST-NUCES).

The present study is a separate empirical investigation, with its own experimental configurations, evaluations and reported results. The earlier thesis serves as the research motivation rather than a claim that its experiments or findings have been reproduced here.

---

## 🏗️ Architectures

| Architecture | Family | Description |
|---|---|---|
| 🔵 ResNet-50 | CNN | Conventional residual convolutional network |
| 🟣 ResNet-50-IBN | CNN | Residual network incorporating Instance-Batch Normalization |
| 🟢 ViT-B/16 | Transformer | Vision Transformer with 16 × 16 image patches, ImageNet-21k then ImageNet-1k pretraining |
| ⚪ DeiT-B/16 (control) | Transformer | Same ViT pipeline from ImageNet-1k-only DeiT weights |

---

## 📸 Datasets

| Dataset | Role |
|---|---|
| Market-1501 | Training, same-domain and cross-domain evaluation |
| DukeMTMC-reID | Training, same-domain and cross-domain evaluation |

Datasets are not redistributed in this repository. Users must obtain them separately and comply with applicable licensing, ethical and institutional requirements.

---

## ⚙️ Experimental Environment

| Component | Configuration |
|---|---|
| Framework | FastReID v1.3 |
| Deep learning | PyTorch 2.x |
| Programming language | Python 3.13 |
| GPU | NVIDIA Tesla T4, 15 GB |
| Image resolution | 256 × 128 |
| Batch size | 64 |
| Identity sampling | 16 identities × 4 images |
| Distance metric | Cosine distance |
| Re-ranking | Disabled |
| Evaluated weights | Last epoch (no checkpoint selection on test data) |

---

## 📂 Repository Structure

```text
Mywork_Person_Reid/
│
├── scripts/
│   ├── run_queue.py                 # training + evaluation queue with checkpoint resume
│   ├── reid_matched_recipe.py       # ResNets retrained with the ViT recipe (Section "Recipe-matched control")
│   ├── reid_per_query.py            # saves per-query Rank-1 hit and average precision for every run
│   ├── reid_bootstrap_ci.py         # identity-level bootstrap intervals and paired differences
│   ├── fetch_logs.py                # downloads the text logs from the Hugging Face backup
│   ├── measure_cost.py
│   ├── retrieval_figures.py
│   └── earlier_runs/
│       ├── resnet_runs_market_duke.py
│       └── vit_market_run.py
│
├── notebooks/
│   └── Person_ReID_FINAL_queue.ipynb
│
├── results/
│   ├── results_so_far.csv
│   ├── repeat_runs_and_control.csv
│   ├── per_query/                   # one .npz per run and test set, plus per_query_check.csv
│   ├── bootstrap/                   # bootstrap_ci.csv, bootstrap_differences.csv, bootstrap_ci.md
│   └── logs/                        # text logs only (config.yaml, log.txt, metrics.json, DONE.json); no weights
│
├── docs/
│   ├── architectures.png
│   └── pipeline.png
│
├── CITATION.cff
├── LICENSE
└── README.md
```

### 🗃️ Key Components

| Component | Description |
|---|---|
| `run_queue.py` | Experiment queue and checkpoint-resume workflow |
| `measure_cost.py` | Computational profiling |
| `retrieval_figures.py` | Top-5 retrieval visualizations |
| `reid_matched_recipe.py` | Trains ResNet-50 and ResNet-50-IBN with the ViT optimization settings, evaluates on both datasets |
| `reid_per_query.py` | Re-evaluates every stored model and saves per-query Rank-1 and AP (reproduces the logged Rank-1 and mAP to two decimals) |
| `reid_bootstrap_ci.py` | Percentile bootstrap over query identities (default) or queries; paired differences between models |
| `fetch_logs.py` | Downloads text logs (no weights) from the private Hugging Face backup into `results/logs/` |
| `resnet_runs_market_duke.py` | ResNet-50 and ResNet-50-IBN experiments |
| `vit_market_run.py` | ViT-B/16 Market-1501 experiment |
| `Person_ReID_FINAL_queue.ipynb` | Kaggle execution notebook |
| `results_so_far.csv` | First run of each model, including the Duke-trained ViT |
| `repeat_runs_and_control.csv` | DeiT control and the repeated runs |
| `per_query/` | Per-query results behind the intervals |
| `bootstrap/` | Interval and paired-difference tables |

The scripts are organised for Kaggle notebook execution and include compatibility adjustments for the software environment used in this project.

---

## 📊 Experimental Results

All configurations below are completed. The main tables report the **first run** of each model (Rank-1 / Rank-5 / Rank-10 / mAP, in %, no re-ranking). Means over repeated runs follow further down.

### 🏆 Same-Domain Evaluation

#### 📸 Market-1501

| Backbone | Rank-1 ↑ | Rank-5 ↑ | Rank-10 ↑ | mAP ↑ |
|---|---|---|---|---|
| ResNet-50 | 94.24 | 98.28 | 99.02 | 86.18 |
| 🥇 ResNet-50-IBN | 95.22 | 98.57 | 99.05 | 87.78 |
| ViT-B/16 | 93.94 | 98.07 | 98.93 | 85.82 |
| DeiT-B/16 (ImageNet-1k) | 93.14 | 97.92 | 98.60 | 84.03 |

#### 📸 DukeMTMC-reID

| Backbone | Rank-1 ↑ | Rank-5 ↑ | Rank-10 ↑ | mAP ↑ |
|---|---|---|---|---|
| ResNet-50 | 86.22 | 94.12 | 96.14 | 76.35 |
| 🥇 ResNet-50-IBN | 89.41 | 94.97 | 96.27 | 79.04 |
| ViT-B/16 | 88.51 | 94.70 | 96.72 | 78.46 |

### 🌍 Cross-Dataset Generalization

#### Market-1501 → DukeMTMC-reID

| Backbone | Adaptation | Rank-1 ↑ | mAP ↑ |
|---|---|---|---|
| ResNet-50 | None | 29.13 | 16.14 |
| ResNet-50 | AdaBN | 37.03 | 23.42 |
| ResNet-50-IBN | None | 42.32 | 27.20 |
| ResNet-50-IBN | AdaBN | 43.54 | 28.85 |
| DeiT-B/16 (ImageNet-1k) | None | 54.40 | 36.50 |
| 🥇 ViT-B/16 | None | 61.27 | 43.69 |

#### DukeMTMC-reID → Market-1501

| Backbone | Adaptation | Rank-1 ↑ | mAP ↑ |
|---|---|---|---|
| ResNet-50 | None | 48.57 | 22.69 |
| ResNet-50 | AdaBN | 51.96 | 25.75 |
| ResNet-50-IBN | None | 53.89 | 26.90 |
| ResNet-50-IBN | AdaBN | 55.17 | 28.58 |
| 🥇 ViT-B/16 | None | 64.34 | 38.19 |

### 🔁 Repeated Runs (mean ± standard deviation)

Independent runs of the Market-trained models (FastReID draws a new random seed each time). Standard deviations from three runs are rough.

| Backbone | Runs | Market-1501 Rank-1 / mAP | Market → Duke Rank-1 / mAP |
|---|---|---|---|
| ResNet-50 | 3 | 94.37 ± 0.11 / 86.34 ± 0.17 | 28.75 ± 0.61 / 16.11 ± 0.31 |
| ResNet-50-IBN | 3 | 95.09 ± 0.14 / 87.94 ± 0.18 | 41.23 ± 1.01 / 26.32 ± 0.79 |
| ViT-B/16 | 3 | 93.84 ± 0.14 / 85.85 ± 0.07 | 61.45 ± 0.60 / 44.01 ± 0.44 |
| DeiT-B/16 (ImageNet-1k) | 1 | 93.14 / 84.03 | 54.40 / 36.50 |

With AdaBN (Market → Duke, three runs): ResNet-50 38.68 ± 1.43 / 24.32 ± 0.86, ResNet-50-IBN 43.63 ± 0.09 / 28.55 ± 0.31.

### 💡 Observations

- 🏆 ResNet-50-IBN achieves the best same-domain results on both datasets.
- 🌍 ViT-B/16 is far ahead in both transfer directions. Market → Duke Rank-1 is about 61 for the ViT against about 41 for ResNet-50-IBN and about 29 for ResNet-50, and the ordering holds in every run.
- 🧮 Training the ResNets with the ViT's recipe does not close the transfer gap (see below).
- 🔄 AdaBN helps both ResNets (more for ResNet-50 than for ResNet-50-IBN) but does not close the gap to the ViT.
- 🧪 The ImageNet-1k-only DeiT control reaches 54.40 Rank-1 on Market → Duke, above both ResNets but about 7 points below the ImageNet-21k ViT. Larger pretraining explains part of the transformer's advantage and not all of it.
- 📉 Cross-dataset generalization remains considerably harder than same-domain evaluation for every backbone.

These are empirical findings under the documented conditions. Pretraining and optimization configurations differ between backbones and must be considered when interpreting the comparison. On Market-1501 the ViT and ResNet-50 cannot be separated (difference −0.52 Rank-1, interval −1.19 to +0.15), while ResNet-50-IBN is slightly ahead of the ViT.

---

## 📏 Statistical Uncertainty

Run-to-run standard deviations (above) do not include sampling variation of the test queries. 95% percentile bootstrap intervals were therefore computed from 10,000 resamples of **query identities** (all query images of a person stay together, because they are not independent). The per-query results of the final weights are averaged over the runs of each model; paired differences use the same resampled identities for both models. These intervals cover test-set sampling given the trained models, not training randomness.

| Model | Train → Test | Runs | Rank-1 (95% CI) | mAP (95% CI) |
|---|---|---|---|---|
| ResNet-50 | Market → Market | 3 | 94.37 (93.35–95.34) | 86.34 (85.13–87.55) |
| ResNet-50-IBN | Market → Market | 2 | 95.03 (93.99–95.98) | 88.02 (86.86–89.17) |
| ViT-B/16 | Market → Market | 3 | 93.84 (92.73–94.88) | 85.85 (84.60–87.09) |
| ResNet-50 | Market → Duke | 3 | 28.76 (26.70–30.85) | 16.11 (14.84–17.42) |
| ResNet-50-IBN | Market → Duke | 2 | 40.69 (38.32–42.99) | 25.88 (24.21–27.55) |
| ViT-B/16 | Market → Duke | 3 | 61.45 (59.04–63.79) | 44.01 (41.99–45.99) |
| DeiT-B/16 | Market → Duke | 1 | 54.40 (51.87–56.84) | 36.50 (34.54–38.46) |
| ResNet-50 | Duke → Market | 1 | 48.57 (46.43–50.78) | 22.69 (21.42–24.03) |
| ViT-B/16 | Duke → Market | 1 | 64.34 (62.22–66.45) | 38.19 (36.50–39.92) |

Paired Rank-1 differences (points, 95% interval):

| Difference | Setting | Rank-1 |
|---|---|---|
| ViT − ResNet-50 | Market → Duke | +32.69 [30.74, 34.58] |
| ViT − ResNet-50-IBN | Market → Duke | +20.76 [19.00, 22.51] |
| ViT − ResNet-50 | Duke → Market | +15.77 [14.11, 17.37] |
| ViT − ResNet-50 | Market → Market | −0.52 [−1.19, +0.15] (not significant) |
| ViT − ResNet-50-IBN | Market → Market | −1.18 [−1.84, −0.55] |

Notes: the weights of the first ResNet-50-IBN run on Market-1501 and of the Duke-trained ResNet-50-IBN were not retained, so the former contributes two runs to its intervals and the latter has no interval. `market_r50` is an early unfinished run and is excluded (`--exclude market_r50`).

---

## 🧮 Recipe-Matched Control

The ResNets and the ViT use different optimization settings. To test whether the transfer gap comes from the recipe, ResNet-50 and ResNet-50-IBN were trained on Market-1501 with the ViT's settings (SGD at 8e-3, cosine schedule, no mixed precision, no label smoothing, soft-margin triplet, gradient clipping, 60 epochs) and tested on both datasets (`scripts/reid_matched_recipe.py`).

| Model | Recipe | Market R-1 / mAP | Market → Duke R-1 / mAP |
|---|---|---|---|
| ResNet-50 | original (mean of 3) | 94.37 / 86.34 | 28.75 / 16.11 |
| ResNet-50 | ViT recipe (1 run) | 92.96 / 82.06 | 30.16 / 16.56 |
| ResNet-50-IBN | original (mean of 3) | 95.09 / 87.94 | 41.23 / 26.32 |
| ResNet-50-IBN | ViT recipe (1 run) | 93.20 / 82.89 | 39.50 / 23.54 |
| ViT-B/16 | ViT recipe (mean of 3) | 93.84 / 85.85 | 61.45 / 44.01 |

The recipe does not explain the gap: cross-domain Rank-1 changes by +1.4 and −1.7 points for the ResNets and the ViT stays about 31 and 22 points ahead. The ViT recipe lowers the ResNets' same-domain accuracy. The matched models are single runs without intervals, and the reverse control (ViT with the ResNet recipe) was not run. The ResNet-50-IBN matched run was resumed once from its epoch-10 checkpoint after a crash caused by two jobs compiling the toolkit's evaluation module at the same time.

---

## 🔄 Domain Adaptation — AdaBN

Adaptive Batch Normalization (AdaBN) is investigated as a label-free adaptation strategy for CNN backbones.

The procedure recalculates Batch Normalization running statistics using unlabeled images from the target-domain training split while keeping model weights fixed.

| Property | Configuration |
|---|---|
| Target identity labels | Not used |
| Model weights | Fixed |
| Batch Normalization statistics | Recalculated |
| Target-domain data | Unlabeled training images |
| Applicable architectures | ResNet-50, ResNet-50-IBN |

> ⚠️ **Protocol distinction:** AdaBN uses unlabeled target-domain data. This is transductive unsupervised adaptation, not strict zero-shot domain generalization.

ViT-B/16 and DeiT-B/16 use Layer Normalization, so AdaBN is not applied to them.

---

## ⚡ Computational Analysis

Computational profiling compares ResNet-50 and ViT-B/16.

### FP32 Benchmark

| Metric | ResNet-50 | ViT-B/16 |
|---|---|---|
| Parameters (M) | 23.51 | 85.75 |
| MACs (G) | 4.05 | 11.34 |
| Batch-1 latency (ms) | 6.03 | 10.84 |
| Throughput (images/s) | 414.6 | 141.5 |
| Training step, batch 64 (s) | 0.475 | 1.389 |
| Training memory (MB) | 4,246 | 5,173 |

### FP16 Benchmark

| Metric | ResNet-50 | ViT-B/16 |
|---|---|---|
| Throughput (images/s) | 984.0 | 612.8 |
| Batch-1 latency (ms) | 6.51 | 6.11 |

> 📌 These measurements are hardware- and implementation-dependent. ResNet-50-IBN was not independently profiled. Refer to `scripts/measure_cost.py` for the benchmark implementation.

---

## 🏋️ Training Configuration

| Setting | CNN Backbones | ViT-B/16 and DeiT-B/16 |
|---|---|---|
| Optimizer | Adam | SGD |
| Learning rate | 3.5 × 10⁻⁴ | 8 × 10⁻³ |
| Scheduler | Step decay (×0.1 at epochs 40 and 90) | Cosine to 1.6 × 10⁻⁵ |
| Epochs | 120 | 60 |
| Weight decay | 5 × 10⁻⁴ | 1 × 10⁻⁴ |
| Precision | AMP | FP32 |
| Batch size | 64 | 64 |
| Input resolution | 256 × 128 | 256 × 128 |
| Triplet loss | Margin 0.3 | Soft margin |
| Classification loss | Label smoothing 0.1 | No label smoothing |
| Pretraining | ImageNet-1k | ViT: ImageNet-21k → 1k; DeiT: ImageNet-1k only |

> The recipe-matched control (ResNets with the ViT column's settings, 60 epochs) is reported in its own section above.

> ⚠️ **Important:** the architectures were not trained under identical conditions. Pretraining history, optimizers, schedules and training duration differ. The DeiT checkpoint also comes from a different training recipe than the ImageNet-21k ViT checkpoint. The findings therefore compare the evaluated configurations rather than isolating architecture as the sole causal factor.

---

## 🚀 Reproduction Guide

The experiments were developed for Kaggle notebook environments.

### 1. Environment Setup

1. Open `notebooks/Person_ReID_FINAL_queue.ipynb`.
2. Enable GPU acceleration (two T4 GPUs run two jobs in parallel).
3. Enable internet access for dependency and checkpoint downloads.
4. Attach the relevant datasets.
5. Execute the notebook cell.

### 2. Hugging Face Checkpoint Backup

The experiment queue supports checkpoint backup and resumption through a private Hugging Face repository. Kaggle sessions last at most 12 hours, so running the same cell again restores finished stages and resumes interrupted ones.

Configure either:

- a Kaggle Secret named `Person_Reid`, or
- an environment variable named `HF_TOKEN`.

> 🔐 **Security:** never commit access tokens, credentials, or private configuration files to GitHub.

### 3. Per-query results and intervals

1. Open a new Kaggle notebook (GPU T4, internet on, `Person_Reid` secret on), paste `scripts/reid_per_query.py` into a cell and run it. It downloads each stored model from the backup, evaluates it on both datasets, deletes the weights and writes `per_query.zip`. Set `PQ_ONLY = "matched"` to evaluate only the recipe-matched runs.
2. Unzip the `.npz` files into one folder and run, locally (needs only `numpy`):

```bash
python scripts/reid_bootstrap_ci.py results/per_query --n-boot 10000 --exclude market_r50
```

Use `--by query` to resample queries instead of identities.

### 4. Recipe-matched control

Paste `scripts/reid_matched_recipe.py` into one Kaggle cell (GPU T4 x2) and run it. It takes about two hours and backs up to the same Hugging Face repository.

### 5. Logs

Training logs are text files and are included under `results/logs/`. Weights are not included. To refresh them from the backup, set `HF_TOKEN` in your environment (never in a file) and run `python scripts/fetch_logs.py`.

### 6. Compatibility

The implementation includes compatibility adjustments for FastReID v1.3 and the software environment used in this project. Exact dependency versions should be verified before attempting reproduction.

---

## 📋 Experiment Tracking

| Experiment | Status |
|---|---|
| ResNet-50 — Market-1501 (three runs) | ✅ Completed |
| ResNet-50-IBN — Market-1501 (three runs) | ✅ Completed |
| ViT-B/16 — Market-1501 (three runs) | ✅ Completed |
| ResNet-50 — DukeMTMC-reID | ✅ Completed |
| ResNet-50-IBN — DukeMTMC-reID | ✅ Completed |
| ViT-B/16 — DukeMTMC-reID | ✅ Completed |
| Cross-dataset evaluation, all backbones, both directions | ✅ Completed |
| AdaBN evaluation (ResNets) | ✅ Completed |
| DeiT-B/16 control (Market-1501 → Duke) | ✅ Completed |
| Per-query evaluation and bootstrap intervals | ✅ Completed |
| Recipe-matched ResNet-50 and ResNet-50-IBN (single runs) | ✅ Completed |

Only completed experiments contribute to the reported tables.

---

## ⚠️ Limitations & Research Considerations

- **Pretraining differences:** ViT-B/16 uses ImageNet-21k followed by ImageNet-1k pretraining, while the CNNs use ImageNet-1k. The DeiT control narrows this but comes from a different checkpoint recipe, and no CNN with ImageNet-21k pretraining was run.
- **Optimization differences:** optimizers, schedules and training epochs are not identical. The recipe-matched control addresses this for the ResNets, but it is a single run per model and the reverse control was not run.
- **Limited repetitions:** the Market-trained backbones have three runs each. The DeiT control, the recipe-matched ResNets and the Duke-trained models are single runs, and standard deviations from three runs are rough. The bootstrap intervals cover test-set sampling only.
- **Retained weights:** two models (the first Market-trained ResNet-50-IBN run and the Duke-trained ResNet-50-IBN) have no stored weights, so they are missing from the per-query intervals.
- **Two dataset pairs:** all conclusions rest on Market-1501 and DukeMTMC-reID.
- **Computational profiling:** measurements depend on hardware, precision, batch size and benchmarking methodology.
- **Dataset ethics:** DukeMTMC-reID was withdrawn by its original authors in 2019 following privacy concerns. Review current institutional, ethical and publication requirements before using it.

The findings should be interpreted as an empirical comparison under the documented experimental conditions, not a definitive ranking of CNNs and transformers.

---

## 🛡️ Responsible Dataset Use

This repository does not redistribute Market-1501 or DukeMTMC-reID.

Users are responsible for:

- Obtaining datasets through appropriate channels.
- Respecting dataset licenses and usage restrictions.
- Reviewing institutional and publication requirements.
- Avoiding unnecessary distribution of identifiable images or personal information.
- Checking permissions before distributing model weights or derived data.

---

## 📚 References & Citation

Relevant foundational work includes FastReID, Market-1501, DukeMTMC-reID, the Vision Transformer (ViT) and Data-efficient Image Transformers (DeiT). See `CITATION.cff` for repository citation metadata.

If you use this repository in academic work, please cite the associated manuscript once publication details are available. Contact: rizviwajih@gmail.com

## 📄 License

The repository code is released under the MIT License, unless otherwise specified.

Third-party libraries, pretrained checkpoints and datasets remain subject to their respective licenses and usage terms.

---

<div align="center">

**Syed Wajeeh Abbas Rizvi** · Independent Researcher, Karachi, Pakistan

</div>
