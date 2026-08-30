#!/usr/bin/env python3
"""
step1_resplit.py — Source-group-disjoint re-split of the lemon dataset.

Collapses Roboflow hash + augmentation suffixes back to the ORIGINAL scene id,
groups every image by that id, and assigns each whole group to exactly one
partition (train/val/test). This prevents scene-level leakage: no scene
contributes images to more than one split.

Usage:
    python step1_resplit.py --src RAW_ROOT --dst CLEAN_ROOT [--seed 42]

RAW_ROOT is expected to contain train/valid/test subfolders (each with
images/ and labels/, or flat). CLEAN_ROOT is written fresh.
"""
import os
import re
import shutil
import random
import argparse
from collections import defaultdict

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def base_id(fname):
    """Collapse a filename to its original scene id (strip rf hash + aug suffix)."""
    b = os.path.basename(fname)
    b = re.sub(r"\.rf\.[0-9a-f]+", "", b, flags=re.I)      # roboflow hash
    b = os.path.splitext(b)[0]
    b = re.sub(r"_jpg$|_png$|_jpeg$", "", b, flags=re.I)
    b = re.sub(r"[_-](aug|copy|augmented)?\d+$", "", b, flags=re.I)
    return b.lower()


def dirs(src, split):
    img = os.path.join(src, split, "images")
    lbl = os.path.join(src, split, "labels")
    if not os.path.isdir(img):
        img = os.path.join(src, split)
    if not os.path.isdir(lbl):
        lbl = img
    return img, lbl


def gather_groups(src):
    groups = defaultdict(list)   # base_id -> [(img_path, lbl_path|None)]
    n_img = 0
    for split in ("train", "valid", "test"):
        img_d, lbl_d = dirs(src, split)
        if not os.path.isdir(img_d):
            continue
        for f in os.listdir(img_d):
            if not f.lower().endswith(IMG_EXT):
                continue
            ip = os.path.join(img_d, f)
            lp = os.path.join(lbl_d, os.path.splitext(f)[0] + ".txt")
            groups[base_id(f)].append((ip, lp if os.path.exists(lp) else None))
            n_img += 1
    return groups, n_img


def assign(groups, split=(0.80, 0.10, 0.10), seed=42):
    """Assign whole groups to train/val/test by the requested proportions."""
    random.seed(seed)
    keys = list(groups.keys())
    random.shuffle(keys)
    n = len(keys)
    n_tr = int(round(split[0] * n))
    n_va = int(round(split[1] * n))
    parts = {
        "train": keys[:n_tr],
        "valid": keys[n_tr:n_tr + n_va],
        "test":  keys[n_tr + n_va:],
    }
    return parts


def copy_out(groups, parts, dst):
    for split, keys in parts.items():
        img_out = os.path.join(dst, split, "images")
        lbl_out = os.path.join(dst, split, "labels")
        os.makedirs(img_out, exist_ok=True)
        os.makedirs(lbl_out, exist_ok=True)
        n_img = n_box = 0
        for k in keys:
            for ip, lp in groups[k]:
                shutil.copy2(ip, os.path.join(img_out, os.path.basename(ip)))
                n_img += 1
                if lp and os.path.exists(lp):
                    dst_lp = os.path.join(lbl_out, os.path.basename(lp))
                    shutil.copy2(lp, dst_lp)
                    n_box += sum(1 for ln in open(dst_lp) if ln.strip())
        print(f"  {split:5}: {len(keys):5d} scenes | {n_img:5d} images | {n_box:6d} boxes")


def write_yaml(dst):
    with open(os.path.join(dst, "data.yaml"), "w") as f:
        f.write(
            f"path: {dst}\n"
            "train: train/images\nval: valid/images\ntest: test/images\n"
            "nc: 1\nnames: ['lemon']\n"
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="raw dataset root")
    ap.add_argument("--dst", required=True, help="output clean root")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    print("Gathering source images and grouping by scene id...")
    groups, n_img = gather_groups(args.src)
    print(f"  {n_img} images -> {len(groups)} distinct scene groups")

    parts = assign(groups, seed=args.seed)
    print("Copying group-disjoint partitions:")
    copy_out(groups, parts, args.dst)
    write_yaml(args.dst)
    print(f"\nDone. Clean dataset at: {args.dst}")
    print("Run verify_split.py next to confirm zero cross-split leakage.")


if __name__ == "__main__":
    main()
