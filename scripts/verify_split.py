#!/usr/bin/env python3
"""
verify_split.py — Audit a group-disjoint split for leakage.

Two independent checks, matching the verification described in the paper:
  1. Base-scene identifier check: zero scene ids shared between any pair of splits.
  2. Byte-level hash check: zero images byte-identical across splits.

Also reports per-split image/label/box counts and writes the exact per-partition
image manifests to manifests/.

Usage:
    python verify_split.py --root CLEAN_ROOT [--manifests manifests]
"""
import os
import re
import glob
import hashlib
import argparse
from itertools import combinations

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
SPLITS = ("train", "valid", "test")


def base_id(fname):
    b = os.path.basename(fname)
    b = re.sub(r"\.rf\.[0-9a-f]+", "", b, flags=re.I)
    b = os.path.splitext(b)[0]
    b = re.sub(r"_jpg$|_png$|_jpeg$", "", b, flags=re.I)
    b = re.sub(r"[_-](aug|copy|augmented)?\d+$", "", b, flags=re.I)
    return b.lower()


def img_dir(root, s):
    d = os.path.join(root, s, "images")
    return d if os.path.isdir(d) else os.path.join(root, s)


def lbl_dir(root, s):
    d = os.path.join(root, s, "labels")
    return d if os.path.isdir(d) else img_dir(root, s)


def list_images(root, s):
    d = img_dir(root, s)
    return [os.path.join(d, f) for f in os.listdir(d)
            if f.lower().endswith(IMG_EXT)] if os.path.isdir(d) else []


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def count_boxes(root, s):
    d = lbl_dir(root, s)
    return sum(sum(1 for ln in open(f) if ln.strip())
               for f in glob.glob(os.path.join(d, "*.txt")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--manifests", default="manifests")
    args = ap.parse_args()

    imgs = {s: list_images(args.root, s) for s in SPLITS}
    scene = {s: {base_id(p) for p in imgs[s]} for s in SPLITS}

    print("Per-split counts")
    total_i = total_b = 0
    for s in SPLITS:
        b = count_boxes(args.root, s)
        total_i += len(imgs[s])
        total_b += b
        print(f"  {s:5}: {len(imgs[s]):5d} images | {len(scene[s]):5d} scenes | {b:6d} boxes")
    print(f"  TOTAL: {total_i} images | {total_b} boxes")

    print("\nCheck 1 — shared scene identifiers")
    ok1 = True
    for a, b in combinations(SPLITS, 2):
        shared = scene[a] & scene[b]
        print(f"  {a} ∩ {b}: {len(shared)} shared scenes")
        ok1 &= (len(shared) == 0)

    print("\nCheck 2 — byte-identical images across splits")
    hashes = {s: {sha256(p) for p in imgs[s]} for s in SPLITS}
    ok2 = True
    for a, b in combinations(SPLITS, 2):
        dup = hashes[a] & hashes[b]
        print(f"  {a} ∩ {b}: {len(dup)} byte-duplicate images")
        ok2 &= (len(dup) == 0)

    os.makedirs(args.manifests, exist_ok=True)
    for s in SPLITS:
        out = os.path.join(args.manifests, f"{s}_images.txt")
        with open(out, "w") as f:
            for p in sorted(os.path.basename(x) for x in imgs[s]):
                f.write(p + "\n")
    print(f"\nManifests written to {args.manifests}/")

    print("\nRESULT:", "PASS — no leakage detected"
          if (ok1 and ok2) else "FAIL — leakage present, do not train")


if __name__ == "__main__":
    main()
