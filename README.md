# Comprehensive Benchmarking of YOLO Architectures for Real-Time Agricultural Object Detection: A Case Study in Citrus Fruit Recognition

Reproducible code, split manifests, and configuration for the lemon-detection
benchmark of seven YOLO variants (YOLOv5nu, YOLOv8n, YOLOv11n/s/m/l, YOLOv12n)
trained under a single unified protocol and evaluated on a held-out, leakage-free
test set over three matched random seeds.

This repository accompanies the manuscript submitted to *IEEE Access*
(Manuscript ID **Access-2026-32891**). It contains everything required to reproduce
the held-out test-set results reported in Tables 4–6 and the supplementary tables
and figures.

---

## Key results (held-out test set, mean ± SD over seeds 0, 1, 2)

| Model | Precision | Recall | mAP@0.5 | mAP@0.5–0.95 | F1 | FPS | Params (M) | Size (MB) |
|---|---|---|---|---|---|---|---|---|
| YOLOv11s | 0.893 ± 0.003 | 0.845 ± 0.004 | **0.908 ± 0.002** | 0.716 ± 0.005 | 0.868 ± 0.002 | 72.6 | 9.41 | 19.18 |
| YOLOv11l | 0.897 ± 0.008 | 0.844 ± 0.008 | 0.907 ± 0.004 | **0.724 ± 0.004** | 0.870 ± 0.005 | 29.3 | 25.28 | 51.20 |
| YOLOv11m | 0.885 ± 0.011 | **0.857 ± 0.005** | 0.906 ± 0.002 | 0.721 ± 0.004 | **0.871 ± 0.003** | 36.5 | 20.03 | 40.51 |
| YOLOv11n | 0.874 ± 0.008 | 0.830 ± 0.008 | 0.903 ± 0.001 | 0.696 ± 0.001 | 0.851 ± 0.003 | 72.0 | 2.58 | 5.47 |
| YOLOv12n | 0.879 ± 0.003 | 0.843 ± 0.012 | 0.901 ± 0.002 | 0.694 ± 0.001 | 0.861 ± 0.008 | 58.1 | 2.56 | 5.52 |
| YOLOv5nu | 0.862 ± 0.021 | 0.833 ± 0.011 | 0.893 ± 0.003 | 0.660 ± 0.005 | 0.847 ± 0.005 | 78.6 | 2.50 | 5.27 |
| YOLOv8n | 0.878 ± 0.019 | 0.819 ± 0.007 | 0.892 ± 0.002 | 0.674 ± 0.003 | 0.847 ± 0.005 | **82.3** | 3.01 | 6.25 |

The four accuracy-leading variants (v11s, v11l, v11m, v11n) span mAP@0.5
0.903–0.908 and are **not** statistically separable (paired Wilcoxon, all *p* ≥ 0.25;
see Table 6 / `results/wilcoxon.csv`). Model choice is therefore driven by
efficiency, not accuracy. See `docs/MODEL_SELECTION.md` for the deployment guide.

> **Note on statistical power.** With three seeds the minimum attainable Wilcoxon
> *p*-value is 0.25, so the tests cannot reach α = 0.05 by construction. They are
> reported alongside per-seed standard deviations as evidence of *comparability*,
> not of a definitive ranking. Per-seed values are in `results/per_run.csv`.

---

## Dataset

- **Single class:** `lemon` (mature, immature, post-harvest, diseased, and damaged
  fruit treated as one class — the class spans natural appearance variation; the
  model does **not** perform maturity, disease, grading, or quality assessment).
- **1,431 annotated images / 11,339 bounding boxes.**
- **Source-group-disjoint split by scene:** 1,275 train / 60 val / 96 test images
  (10,214 / 377 / 748 boxes). No scene contributes images to more than one split.
- **Leakage audited:** 0 shared scene identifiers across splits and 0 byte-identical
  duplicate images across splits. One unreadable image was removed during
  verification.
- **Augmentation** is applied to the **training split only, at train time**;
  validation and test contain original images exclusively.
- **Licence:** CC BY 4.0.

**Download:** the images and YOLO-format annotations are archived on Mendeley Data:
P. Pathmanaban (2026), *Lemon Dataset*, Mendeley Data, V1,
doi: [10.17632/hrd9f4rtp5.1](https://doi.org/10.17632/hrd9f4rtp5.1)
(CC BY 4.0). The exact per-partition image lists used in the paper are in
[`manifests/`](manifests/) so the split can be reproduced regardless of how the raw
archive is unpacked.

The dataset originates from the Roboflow project `lemon-8fwfh` (workspace
`sem-txysb`) and was re-partitioned source-group-disjoint as described in the paper
and implemented in [`scripts/step1_resplit.py`](scripts/step1_resplit.py).

### Expected layout after download

```
LEMON_DATA_CLEAN/
├── train/
│   ├── images/*.jpg
│   └── labels/*.txt        # YOLO format: class cx cy w h (normalised)
├── valid/
│   ├── images/*.jpg
│   └── labels/*.txt
├── test/
│   ├── images/*.jpg
│   └── labels/*.txt
└── data.yaml
```

---

## Reproducing the benchmark

### 1. Environment

```bash
pip install -r requirements.txt
```

Reference environment (as used for the paper): Ultralytics 8.4.120,
PyTorch 2.11.0, CUDA 12.8, Python 3.12, single NVIDIA T4 GPU (Google Colab).

### 2. Build the leakage-free split (optional — manifests are provided)

```bash
python scripts/step1_resplit.py \
    --src /path/to/raw_lemon \
    --dst /path/to/LEMON_DATA_CLEAN \
    --seed 42
```

Verify no leakage:

```bash
python scripts/verify_split.py --root /path/to/LEMON_DATA_CLEAN
```

### 3. Run the multi-seed benchmark (7 models × 3 seeds)

```bash
python scripts/run_benchmark.py \
    --data  /path/to/LEMON_DATA_CLEAN/data.yaml \
    --out   ./LEMON_BENCH \
    --seeds 0 1 2
```

The run is resumable: finished `model/seed` combinations (marked by a `DONE.json`)
are skipped, and an interrupted Stage-2 run resumes from `last.pt`.

### 4. Regenerate tables and figures

```bash
python scripts/make_figures.py --bench ./LEMON_BENCH
```

This writes `per_run.csv`, `per_model_summary.csv`, the Wilcoxon table, the radar /
trade-off plots, and the supplementary qualitative figures.

---

## Training protocol (identical for every model and seed)

| Setting | Value |
|---|---|
| Schedule | Two-stage: Stage 1 = 10 epochs head-only (backbone frozen); Stage 2 = up to 50 epochs all layers |
| Optimiser | AdamW, weight decay 0.0005 |
| LR schedule | Cosine annealing, initial LR 0.0008 |
| Warm-up | 3 epochs |
| Early stopping | patience 25 |
| Batch size | 16 |
| Image size | 640 × 640 |
| Dropout | 0.1 |
| Init | COCO pre-trained weights |
| Augmentation | mosaic (1.0), mixup (0.1), copy-paste (0.05), scale (0.5), HSV, flip; close-mosaic final 20% |
| Seeds | 0, 1, 2 |

Full hyperparameters are in [`configs/train_config.yaml`](configs/train_config.yaml).

## Latency protocol

FPS is measured on a single NVIDIA T4 at **batch size 1, native precision**, with
explicit GPU synchronisation, **10 warm-up** iterations discarded and **100 timed**
iterations, **inclusive of preprocessing and NMS**. Implemented in
`controlled_fps()` in [`scripts/run_benchmark.py`](scripts/run_benchmark.py).

---

## Repository structure

```
.
├── README.md
├── LICENSE                     # code licence (MIT)
├── LICENSE-DATA                # CC BY 4.0 (dataset & annotations)
├── CITATION.cff
├── requirements.txt
├── configs/
│   ├── data.yaml              # single-class lemon dataset config
│   └── train_config.yaml     # full training hyperparameters
├── manifests/
│   ├── train_images.txt      # exact per-partition image lists
│   ├── valid_images.txt
│   └── test_images.txt
├── scripts/
│   ├── step1_resplit.py      # source-group-disjoint re-split
│   ├── verify_split.py       # leakage / duplicate audit
│   ├── run_benchmark.py      # 7 models × 3 seeds, resumable
│   └── make_figures.py       # tables + figures from results
├── results/
│   ├── per_run.csv           # every model × seed metric
│   ├── per_model_summary.csv # mean ± SD per model
│   └── wilcoxon.csv          # paired tests, four leaders
└── docs/
    ├── MODEL_SELECTION.md    # deployment-scenario guide (paper Table 7)
    └── REPRODUCIBILITY.md    # environment, seeds, known caveats
```

---

## Deployment demo

A browser-based inference demo (YOLOv11m) is hosted on Hugging Face Spaces:
<https://huggingface.co/spaces/pathmanabanp13/YOLO_LEMON>

This is an **accessibility demonstration only**. It is not evidence of on-device
edge, mobile, or UAV performance; dedicated on-target benchmarking is identified as
future work.

---

## Citation

If you use this dataset or code, please cite the paper (see
[`CITATION.cff`](CITATION.cff)). BibTeX will be added on publication.

Please also cite the dataset:

> P. Pathmanaban (2026), *Lemon Dataset*, Mendeley Data, V1,
> doi: [10.17632/hrd9f4rtp5.1](https://doi.org/10.17632/hrd9f4rtp5.1)

## Licence

- **Code:** MIT (see [`LICENSE`](LICENSE)).
- **Dataset and annotations:** CC BY 4.0 (see [`LICENSE-DATA`](LICENSE-DATA)).
