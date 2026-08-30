# Reproducibility notes

## Reference environment

| Component | Version |
|---|---|
| Ultralytics | 8.4.120 |
| PyTorch | 2.11.0 |
| CUDA | 12.8 |
| Python | 3.12 |
| GPU | NVIDIA T4 (Google Colab) |

Install with `pip install -r requirements.txt`. Exact minor versions matter for
byte-for-byte metric reproduction; small deviations are expected on different
hardware or library versions but should stay within the reported seed-to-seed
standard deviations.

## Determinism and seeds

Every model is trained under three matched random seeds (0, 1, 2), holding data
partitioning, model configuration, schedule, and hardware constant. Per-seed
test-set metrics are in [`../results/per_run.csv`](../results/per_run.csv);
per-model means ± SD in
[`../results/per_model_summary.csv`](../results/per_model_summary.csv).

## The split

The held-out results in the paper come from a single source-group-disjoint
train/val/test split. The exact per-partition image lists are in
[`../manifests/`](../manifests/). To rebuild the split from raw data use
`scripts/step1_resplit.py` (seed 42) and confirm with `scripts/verify_split.py`,
which must report **0 shared scenes** and **0 byte-duplicate images** across every
pair of splits before training.

Counts: 1,431 images / 11,339 boxes, partitioned 1,275 / 60 / 96 images
(10,214 / 377 / 748 boxes).

## Statistical power — read before quoting the tests

With only three seeds, the paired Wilcoxon signed-rank test has a minimum
attainable *p*-value of **0.25**, so it **cannot** reach significance at α = 0.05 by
construction. The tests in [`../results/wilcoxon.csv`](../results/wilcoxon.csv) are
reported alongside per-seed standard deviations as evidence that the leading
variants are *statistically comparable*, not as a definitive ranking. If you need
inferential power, increase the number of seeds (e.g. 5–10) or add a bootstrap
confidence interval over runs; `run_benchmark.py --seeds 0 1 2 3 4 ...` supports
arbitrary seed lists.

## Latency measurement

FPS is measured on a single T4 at batch size 1, native precision, with explicit GPU
synchronisation, 10 warm-up iterations discarded and 100 timed iterations,
**inclusive of preprocessing and NMS**. The browser demo is an accessibility aid and
is not a substitute for dedicated on-target (edge / mobile / UAV) benchmarking.

## Known caveats carried from development

- Roboflow-exported filenames carry a `.rf.<hash>` suffix and augmentation
  suffixes; `base_id()` in the split scripts collapses these to the original scene
  so augmented copies never straddle a split boundary.
- One unreadable image encountered during verification was removed.
- Validation/test partitions contain original images only; augmentation is applied
  to the training split at train time.
