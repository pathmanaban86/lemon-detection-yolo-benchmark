#!/usr/bin/env python3
"""
make_figures.py — Regenerate the paper's tables and figures from benchmark output.

Reads per_run.csv / per_model_summary.csv produced by run_benchmark.py and writes
the radar plots, the FPS-vs-mAP trade-off scatter, and per-seed dispersion plot to
<bench>/figs/. Qualitative failure-case and generalisation figures require the
trained checkpoints and the test images; see the notebook cells they are derived
from if you need to regenerate those.

Usage:
    python make_figures.py --bench OUT_DIR
"""
import os
import csv
import argparse
import statistics as st
from collections import defaultdict

import numpy as np
import matplotlib.pyplot as plt

ORDER = ["YOLOv5nu", "YOLOv8n", "YOLOv11n", "YOLOv11s",
         "YOLOv11m", "YOLOv11l", "YOLOv12n"]
COLORS = {"YOLOv5nu": "#e6b800", "YOLOv8n": "#e67300", "YOLOv11n": "#8e44ad",
          "YOLOv11s": "#2e86c1", "YOLOv11m": "#27ae60", "YOLOv11l": "#c0392b",
          "YOLOv12n": "#16a085"}
METRICS = [("precision", "Precision"), ("recall", "Recall"),
           ("mAP50", "mAP@0.5"), ("mAP5095", "mAP@0.5-0.95"), ("f1", "F1")]


def load_per_run(path):
    rows = list(csv.DictReader(open(path)))
    for r in rows:
        for k, v in list(r.items()):
            try:
                r[k] = float(v)
            except (ValueError, TypeError):
                pass
    return rows


def means(rows):
    by = defaultdict(list)
    for r in rows:
        by[r["model"]].append(r)
    out = {}
    for m, rs in by.items():
        d = {}
        for k in ("precision", "recall", "mAP50", "mAP5095", "f1",
                  "fps", "size_MB"):
            vals = [x[k] for x in rs if isinstance(x.get(k), float)]
            if vals:
                d[k] = st.mean(vals)
        out[m] = d
    return out


def save(fig, out, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), bbox_inches="tight", dpi=300)
    plt.close(fig)
    print("  saved", name)


def radar(mu, out):
    labels = [lab for _, lab in METRICS]
    ang = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist()
    ang += ang[:1]
    for m in ORDER:
        if m not in mu:
            continue
        vals = [mu[m][k] for k, _ in METRICS]
        vals += vals[:1]
        fig, ax = plt.subplots(subplot_kw=dict(polar=True), figsize=(3, 3))
        ax.plot(ang, vals, color=COLORS[m], linewidth=2)
        ax.fill(ang, vals, color=COLORS[m], alpha=0.25)
        ax.set_xticks(ang[:-1])
        ax.set_xticklabels(labels, fontsize=7)
        ax.set_title(m, fontsize=9)
        save(fig, out, f"radar_{m}")


def tradeoff(mu, out):
    fig, ax = plt.subplots(figsize=(5, 4))
    for m in ORDER:
        if m not in mu:
            continue
        ax.scatter(mu[m]["fps"], mu[m]["mAP50"], color=COLORS[m], s=60)
        ax.annotate(m, (mu[m]["fps"], mu[m]["mAP50"]), fontsize=7,
                    xytext=(4, 4), textcoords="offset points")
    ax.set_xlabel("FPS (T4, batch 1, incl. pre + NMS)")
    ax.set_ylabel("mAP@0.5")
    ax.set_title("Accuracy–efficiency trade-off")
    ax.grid(alpha=0.3)
    save(fig, out, "tradeoff_fps_vs_map")


def dispersion(rows, out):
    by = defaultdict(list)
    for r in rows:
        by[r["model"]].append(r["mAP50"])
    fig, ax = plt.subplots(figsize=(6, 4))
    for i, m in enumerate(ORDER):
        if m not in by:
            continue
        vals = by[m]
        ax.scatter([i] * len(vals), vals, color=COLORS[m], s=40, zorder=3)
        ax.hlines(st.mean(vals), i - 0.25, i + 0.25, color=COLORS[m], lw=2)
    ax.set_xticks(range(len(ORDER)))
    ax.set_xticklabels(ORDER, rotation=30, ha="right", fontsize=7)
    ax.set_ylabel("Test mAP@0.5 (per seed)")
    ax.set_title("Per-seed dispersion")
    ax.grid(alpha=0.3, axis="y")
    save(fig, out, "per_seed_dispersion")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True)
    args = ap.parse_args()
    per_run = os.path.join(args.bench, "per_run.csv")
    if not os.path.exists(per_run):
        raise SystemExit(f"{per_run} not found — run run_benchmark.py first")
    out = os.path.join(args.bench, "figs")
    os.makedirs(out, exist_ok=True)

    rows = load_per_run(per_run)
    mu = means(rows)
    radar(mu, out)
    tradeoff(mu, out)
    dispersion(rows, out)
    print(f"\nFigures written to {out}/")


if __name__ == "__main__":
    main()
