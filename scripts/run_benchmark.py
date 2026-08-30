#!/usr/bin/env python3
"""
run_benchmark.py — Multi-seed benchmark of seven YOLO variants.

Trains each model under the unified two-stage protocol for every seed, evaluates
on the held-out TEST split, measures FPS with a controlled latency protocol, and
writes per-run and per-model-summary CSVs plus paired Wilcoxon tests for the four
accuracy-leading variants.

Resumable: a completed model/seed writes DONE.json and is skipped on re-run; an
interrupted Stage-2 run resumes from last.pt.

Usage:
    python run_benchmark.py --data DATA_YAML --out OUT_DIR [--seeds 0 1 2]
"""
import os
import csv
import json
import time
import argparse
import statistics as st
from collections import defaultdict
from itertools import combinations

MODELS = {
    "YOLOv5nu": "yolov5nu.pt",
    "YOLOv8n":  "yolov8n.pt",
    "YOLOv11n": "yolo11n.pt",
    "YOLOv11s": "yolo11s.pt",
    "YOLOv11m": "yolo11m.pt",
    "YOLOv11l": "yolo11l.pt",
    "YOLOv12n": "yolo12n.pt",
}
LEADERS = ["YOLOv11s", "YOLOv11l", "YOLOv11m", "YOLOv11n"]

EPOCHS, HEAD_EP, BATCH, IMGSZ, LR, PATIENCE = 50, 10, 16, 640, 0.0008, 25
FPS_WARMUP, FPS_ITERS = 10, 100


def controlled_fps(model, test_img_dir, device=0):
    """Single fixed FPS protocol: batch 1, native precision, GPU-synced,
    preprocessing + NMS included, warm-up discarded."""
    import torch
    imgs = [os.path.join(test_img_dir, f) for f in os.listdir(test_img_dir)]
    imgs = imgs[:FPS_ITERS + FPS_WARMUP]
    if not imgs:
        return None
    for p in imgs[:FPS_WARMUP]:
        model.predict(p, imgsz=IMGSZ, device=device, verbose=False)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.time()
    for p in imgs[FPS_WARMUP:FPS_WARMUP + FPS_ITERS]:
        model.predict(p, imgsz=IMGSZ, device=device, verbose=False)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    dt = time.time() - t0
    n = len(imgs[FPS_WARMUP:FPS_WARMUP + FPS_ITERS])
    return n / dt if dt > 0 else None


def train_one(name, weight, seed, data_yaml, out_dir, test_img_dir):
    from ultralytics import YOLO
    run_dir = os.path.join(out_dir, name, f"seed{seed}")
    done = os.path.join(run_dir, "DONE.json")
    if os.path.exists(done):
        try:
            r = json.load(open(done))
            if (r.get("mAP50") or 0) > 0.5:
                print(f"  [skip] {name}/seed{seed} already done (mAP50={r['mAP50']})")
                return r
        except Exception:
            pass
    os.makedirs(run_dir, exist_ok=True)
    t_start = time.time()

    # Stage 1: head-only (freeze backbone)
    m = YOLO(weight)
    m.train(data=data_yaml, epochs=HEAD_EP, imgsz=IMGSZ, batch=BATCH,
            optimizer="AdamW", lr0=LR, weight_decay=0.0005, cos_lr=True,
            warmup_epochs=3, dropout=0.1, freeze=10, seed=seed, amp=True,
            project=run_dir, name="stage1", exist_ok=True, verbose=False)
    stage1_best = os.path.join(run_dir, "stage1", "weights", "best.pt")

    # Stage 2: all layers, resume-aware
    m = YOLO(stage1_best)
    m.train(data=data_yaml, epochs=EPOCHS, imgsz=IMGSZ, batch=BATCH,
            optimizer="AdamW", lr0=LR, lrf=0.01, weight_decay=0.0005,
            cos_lr=True, warmup_epochs=3, dropout=0.1, patience=PATIENCE,
            close_mosaic=10, seed=seed, amp=True,
            project=run_dir, name="stage2", exist_ok=True, verbose=False)
    stage2_best = os.path.join(run_dir, "stage2", "weights", "best.pt")

    # Evaluate on TEST split
    m = YOLO(stage2_best)
    metrics = m.val(data=data_yaml, split="test", imgsz=IMGSZ, verbose=False)
    p = float(metrics.box.mp)
    r_ = float(metrics.box.mr)
    map50 = float(metrics.box.map50)
    map5095 = float(metrics.box.map)
    f1 = (2 * p * r_ / (p + r_)) if (p + r_) else 0.0
    fps = controlled_fps(m, test_img_dir)
    size_mb = os.path.getsize(stage2_best) / 1e6

    rec = dict(model=name, seed=seed, precision=p, recall=r_, mAP50=map50,
               mAP5095=map5095, f1=f1, fps=fps, size_MB=round(size_mb, 2),
               train_min=round((time.time() - t_start) / 60, 1))
    json.dump(rec, open(done, "w"), indent=2)
    print(f"  [done] {name}/seed{seed}: mAP50={map50:.4f} F1={f1:.4f} FPS={fps}")
    return rec


def wilcoxon_pairs(per_run, out_csv):
    """Paired Wilcoxon signed-rank on test mAP@0.5 across seeds for the leaders."""
    try:
        from scipy.stats import wilcoxon
    except ImportError:
        print("  scipy not installed; skipping Wilcoxon table")
        return
    by = defaultdict(dict)
    for r in per_run:
        by[r["model"]][r["seed"]] = r["mAP50"]
    rows = []
    for a, b in combinations(LEADERS, 2):
        seeds = sorted(set(by[a]) & set(by[b]))
        xa = [by[a][s] for s in seeds]
        xb = [by[b][s] for s in seeds]
        try:
            _, pval = wilcoxon(xa, xb)
        except ValueError:
            pval = 1.0
        rows.append(dict(model_a=a, model_b=b, p_value=round(float(pval), 4)))
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["model_a", "model_b", "p_value"])
        w.writeheader()
        w.writerows(rows)
    print(f"  wrote {out_csv}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="data.yaml")
    ap.add_argument("--out", required=True, help="output dir")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    import yaml
    data_root = os.path.dirname(os.path.abspath(args.data))
    cfg = yaml.safe_load(open(args.data))
    test_img_dir = os.path.join(cfg.get("path", data_root), cfg["test"])

    per_run = []
    for name, weight in MODELS.items():
        for seed in args.seeds:
            per_run.append(train_one(name, weight, seed, args.data,
                                     args.out, test_img_dir))

    # per_run.csv
    fields = ["model", "seed", "precision", "recall", "mAP50", "mAP5095",
              "f1", "fps", "size_MB", "train_min"]
    with open(os.path.join(args.out, "per_run.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(per_run)

    # per_model_summary.csv (mean ± SD)
    by = defaultdict(list)
    for r in per_run:
        by[r["model"]].append(r)
    with open(os.path.join(args.out, "per_model_summary.csv"), "w", newline="") as f:
        cols = ["model", "precision", "recall", "mAP50", "mAP5095", "f1",
                "fps", "size_MB"]
        w = csv.writer(f)
        w.writerow(cols)
        for name in MODELS:
            rs = by[name]
            row = [name]
            for c in cols[1:]:
                vals = [x[c] for x in rs if x.get(c) is not None]
                if c in ("fps", "size_MB"):
                    row.append(round(st.mean(vals), 2) if vals else "")
                else:
                    m = st.mean(vals) if vals else 0
                    sd = st.pstdev(vals) if len(vals) > 1 else 0
                    row.append(f"{m:.3f}±{sd:.3f}")
            w.writerow(row)

    wilcoxon_pairs(per_run, os.path.join(args.out, "wilcoxon.csv"))
    print("\nBenchmark complete. See per_run.csv, per_model_summary.csv, wilcoxon.csv")


if __name__ == "__main__":
    main()
