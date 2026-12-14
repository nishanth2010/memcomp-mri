#!/usr/bin/env python3
"""
Step 1 of week 2: read the 3,064 Figshare .mat files once and save them as a compact cache.

The cache holds every image and tumour mask resized to 256x256. Each image is scaled to
[0, 1] using its own 1st and 99th intensity percentiles (a per-image step, so it uses no
information from other images and cannot leak between folds). Training-fold z-scoring
happens later, inside train_cnn.py.

Usage
  python prepare_cache.py --input /path/to/1512427.zip --manifest ../01_data_audit/audit_out/split_manifest.csv --out cache

Outputs (in --out)
  images_256.npy   float16, shape (3064, 256, 256)
  masks_256.npy    uint8,   shape (3064, 256, 256)
  index.csv        row order of the arrays: index, file, label, pid, orig_h, orig_w
"""
import argparse
import os
import shutil
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figshare_io import find_files, read_mat, unpack  # noqa: E402

SIZE = 256


def scale01(img):
    x = img.astype(np.float32)
    lo, hi = np.percentile(x, [1, 99])
    if hi <= lo:
        hi = lo + 1.0
    return np.clip((x - lo) / (hi - lo), 0.0, 1.0)


def resize(x, size, order):
    """Resize a 2-D array to size x size (order 1 = bilinear for images, 0 = nearest for masks)."""
    if x.shape == (size, size):
        return x
    from PIL import Image
    mode = Image.BILINEAR if order == 1 else Image.NEAREST
    return np.asarray(Image.fromarray(x).resize((size, size), mode))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, help="The Figshare 1512427.zip, or a folder holding its files")
    ap.add_argument("--manifest", required=True, help="split_manifest.csv from the week-1 audit")
    ap.add_argument("--out", default="cache")
    ap.add_argument("--keep-work", action="store_true", help="Keep the unzipped files (about 2 GB)")
    a = ap.parse_args()

    man = pd.read_csv(a.manifest, dtype={"pid": str})
    os.makedirs(a.out, exist_ok=True)
    work = os.path.join(a.out, "_work")
    root = unpack(a.input, work)
    mats, _, _ = find_files(work, root)
    by_name = {os.path.basename(p): p for p in mats}
    missing = [f for f in man["file"] if f not in by_name]
    if missing:
        sys.exit(f"{len(missing)} files in the manifest were not found in --input, e.g. {missing[:3]}")

    n = len(man)
    images = np.zeros((n, SIZE, SIZE), dtype=np.float16)
    masks = np.zeros((n, SIZE, SIZE), dtype=np.uint8)
    rows = []
    for k, r in enumerate(man.itertuples(index=False)):
        if k != r.index:
            sys.exit("The manifest's index column is not 0..N-1 in order; was it edited?")
        d = read_mat(by_name[r.file])
        if int(d["label"]) != int(r.label) or str(d["pid"]) != str(r.pid):
            sys.exit(f"{r.file}: label/PID in the file do not match the manifest")
        img = d["image"]
        images[k] = resize(scale01(img), SIZE, 1).astype(np.float16)
        if d["mask"] is not None:
            masks[k] = resize((np.asarray(d["mask"]) > 0).astype(np.uint8), SIZE, 0)
        rows.append(dict(index=k, file=r.file, label=int(r.label), pid=r.pid,
                         orig_h=img.shape[0], orig_w=img.shape[1]))
        if (k + 1) % 250 == 0:
            print(f"  cached {k + 1}/{n}")

    np.save(os.path.join(a.out, "images_256.npy"), images)
    np.save(os.path.join(a.out, "masks_256.npy"), masks)
    pd.DataFrame(rows).to_csv(os.path.join(a.out, "index.csv"), index=False)
    if not a.keep_work:
        shutil.rmtree(work, ignore_errors=True)
    print(f"Done: {n} images cached in {a.out}/")


if __name__ == "__main__":
    main()
