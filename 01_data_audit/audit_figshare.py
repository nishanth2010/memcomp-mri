#!/usr/bin/env python3
"""
Week-1 audit for the Figshare brain tumour dataset (Cheng et al., 2015).
Dataset page: https://figshare.com/articles/dataset/brain_tumor_dataset/1512427
DOI:          https://doi.org/10.6084/m9.figshare.1512427

What it does
  1. Unpacks the "Download all" zip, or a folder holding the files, including the
     four inner brainTumorDataPublic_*.zip archives.
  2. Reads every image .mat file (MATLAB v7.3/HDF5 through h5py, with older .mat
     versions read through scipy) and extracts the label, patient ID (PID), image
     and tumour mask.
  3. Checks for corrupt or unreadable files, constant images, empty masks, exact
     duplicates (MD5 of the pixels) and near-duplicates (perceptual hash).
  4. Builds patient groups. Patients that share an exact or near-duplicate image
     are merged into one group, so they can never sit on both sides of a split.
  5. Freezes a 5-fold, patient-grouped, class-stratified split for each seed
     (default seeds 0, 1 and 2) and checks that no group crosses folds.
  6. Compares the result with the authors' cvind.mat folds, if present.
  7. Writes CSV files, a Markdown report and a SHA-256 of the split manifest.

Usage
  pip install -r requirements.txt
  python audit_figshare.py --input path/to/brain_tumor_dataset.zip --out audit_out
  (--input may also be the folder that holds the downloaded files)

Label map (from the dataset README): 1 = meningioma, 2 = glioma, 3 = pituitary.
"""
import argparse
import hashlib
import json
import os
import re
import sys
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone

import numpy as np
import pandas as pd

LABELS = {1: "meningioma", 2: "glioma", 3: "pituitary"}


# ----------------------------------------------------------------------------- unpack
def unpack(src, work):
    """Extract src (zip or folder) into work; unzip nested zips. Return the root folder."""
    os.makedirs(work, exist_ok=True)
    if os.path.isfile(src) and src.lower().endswith(".zip"):
        root = os.path.join(work, "extracted")
        _safe_extract(src, root)
    elif os.path.isdir(src):
        root = src
    else:
        sys.exit(f"--input must be a .zip file or a folder: {src}")
    # Unzip any inner archives, repeating until none remain.
    done = set()
    while True:
        inner = [os.path.join(d, f) for d, _, fs in os.walk(root) for f in fs
                 if f.lower().endswith(".zip") and os.path.join(d, f) not in done]
        if not inner:
            break
        for z in inner:
            target = os.path.join(work, "extracted_inner", os.path.splitext(os.path.basename(z))[0])
            _safe_extract(z, target)
            done.add(z)
    return root


def _safe_extract(zpath, target):
    os.makedirs(target, exist_ok=True)
    with zipfile.ZipFile(zpath) as z:
        for m in z.infolist():
            dest = os.path.realpath(os.path.join(target, m.filename))
            if not dest.startswith(os.path.realpath(target) + os.sep) and dest != os.path.realpath(target):
                raise RuntimeError(f"Unsafe path in {zpath}: {m.filename}")
        z.extractall(target)


def find_files(work, root):
    mats, cvind, readme = [], None, None
    for base in {root, work}:
        for d, _, fs in os.walk(base):
            for f in fs:
                p = os.path.join(d, f)
                fl = f.lower()
                if fl == "cvind.mat":
                    cvind = p
                elif fl.endswith(".mat") and not f.startswith("._"):
                    mats.append(p)
                elif fl.startswith("readme") and fl.endswith(".txt"):
                    readme = p
    # Deduplicate by basename (a folder input plus work dir could list a file twice).
    seen, uniq = set(), []
    for p in sorted(mats, key=_num_key):
        b = os.path.basename(p)
        if b not in seen:
            seen.add(b)
            uniq.append(p)
    return uniq, cvind, readme


def _num_key(p):
    m = re.match(r"(\d+)", os.path.basename(p))
    return (int(m.group(1)) if m else 10**9, os.path.basename(p))


# ----------------------------------------------------------------------------- read
def read_mat(path):
    """Return dict(label, pid, image, mask) or raise."""
    try:
        import h5py
        with h5py.File(path, "r") as f:
            g = f["cjdata"]
            label = int(np.array(g["label"]).ravel()[0])
            pid_raw = np.array(g["PID"]).ravel()
            pid = "".join(chr(int(c)) for c in pid_raw if int(c) != 0).strip()
            image = np.array(g["image"]).T          # MATLAB is column-major
            mask = np.array(g["tumorMask"]).T if "tumorMask" in g else None
            return dict(label=label, pid=pid, image=image, mask=mask)
    except OSError:
        pass  # not HDF5, so try the older MATLAB formats
    import scipy.io as sio
    d = sio.loadmat(path, squeeze_me=True, struct_as_record=False)
    c = d["cjdata"]
    pid = c.PID if isinstance(c.PID, str) else "".join(map(str, np.atleast_1d(c.PID)))
    return dict(label=int(c.label), pid=str(pid).strip(), image=np.asarray(c.image),
                mask=np.asarray(c.tumorMask) if hasattr(c, "tumorMask") else None)


def read_cvind(path):
    try:
        import h5py
        with h5py.File(path, "r") as f:
            key = [k for k in f.keys() if not k.startswith("#")][0]
            return np.array(f[key]).ravel().astype(int)
    except OSError:
        import scipy.io as sio
        d = sio.loadmat(path, squeeze_me=True)
        key = [k for k in d if not k.startswith("__")][0]
        return np.asarray(d[key]).ravel().astype(int)


# ----------------------------------------------------------------------------- hashing
def to_uint8(img):
    x = img.astype(np.float64)
    lo, hi = np.percentile(x, [1, 99])
    if hi <= lo:
        hi = lo + 1.0
    return (np.clip((x - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)


def phash64(img):
    import imagehash
    from PIL import Image
    h = imagehash.phash(Image.fromarray(to_uint8(img)), hash_size=8)
    bits = h.hash.flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


_POP = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def near_pairs(hashes, thr):
    h = np.array(hashes, dtype=np.uint64)
    out = []
    for i in range(len(h) - 1):
        x = np.bitwise_xor(h[i], h[i + 1:])
        d = _POP[x.view(np.uint8).reshape(-1, 8)].sum(axis=1)
        for j in np.nonzero(d <= thr)[0]:
            out.append((i, i + 1 + int(j), int(d[j])))
    return out


# ----------------------------------------------------------------------------- union-find
class DSU:
    def __init__(self, items):
        self.p = {i: i for i in items}

    def find(self, a):
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, help="Download-all zip, or folder of downloaded files")
    ap.add_argument("--out", default="audit_out")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--phash-threshold", type=int, default=4,
                    help="Max Hamming distance (of 64 bits) for a near-duplicate pair")
    a = ap.parse_args()

    from sklearn.model_selection import StratifiedGroupKFold

    os.makedirs(a.out, exist_ok=True)
    work = os.path.join(a.out, "_work")
    root = unpack(a.input, work)
    mats, cvind_path, readme = find_files(work, root)
    print(f"Found {len(mats)} image .mat files; cvind.mat: {'yes' if cvind_path else 'no'}")
    if not mats:
        sys.exit("No image .mat files found.")

    # 1. Read and check every file.
    rows, md5s, hashes = [], [], []
    for k, p in enumerate(mats):
        r = dict(index=k, file=os.path.basename(p), readable=True, error="", label=None, label_name="",
                 pid="", height=None, width=None, dtype="", min=None, max=None, std=None,
                 mask_pixels=None, md5="", phash="")
        try:
            d = read_mat(p)
            img = d["image"]
            if img.ndim != 2:
                raise ValueError(f"image is {img.ndim}-D")
            if not np.isfinite(img.astype(np.float64)).all():
                raise ValueError("non-finite pixels")
            r.update(label=d["label"], label_name=LABELS.get(d["label"], "unknown"), pid=d["pid"],
                     height=img.shape[0], width=img.shape[1], dtype=str(img.dtype),
                     min=float(img.min()), max=float(img.max()), std=float(img.std()),
                     mask_pixels=int(np.count_nonzero(d["mask"])) if d["mask"] is not None else None)
            r["md5"] = hashlib.md5(np.ascontiguousarray(img).tobytes()).hexdigest()
            ph = phash64(img)
            r["phash"] = f"{ph:016x}"
            md5s.append((k, r["md5"]))
            hashes.append((k, ph))
        except Exception as e:  # noqa: BLE001  (keep auditing the rest)
            r.update(readable=False, error=f"{type(e).__name__}: {e}")
        rows.append(r)
        if (k + 1) % 250 == 0:
            print(f"  read {k + 1}/{len(mats)}")
    inv = pd.DataFrame(rows)
    for c in ["label", "height", "width", "mask_pixels"]:
        inv[c] = inv[c].astype("Int64")

    # 2. Quality flags.
    inv["flag_constant"] = inv["std"].fillna(1) == 0
    inv["flag_empty_mask"] = inv["mask_pixels"].fillna(1) == 0
    inv["flag_bad_label"] = inv["readable"] & ~inv["label"].isin(list(LABELS))
    inv["flag_no_pid"] = inv["readable"] & (inv["pid"] == "")
    inv["exclude"] = ~inv["readable"] | inv["flag_constant"] | inv["flag_bad_label"] | inv["flag_no_pid"]
    inv["exclude_reason"] = np.where(~inv["readable"], "unreadable",
                            np.where(inv["flag_constant"], "constant image",
                            np.where(inv["flag_bad_label"], "unknown label",
                            np.where(inv["flag_no_pid"], "missing PID", ""))))

    # 3. Exact and near duplicates.
    pid_of = dict(zip(inv["index"], inv["pid"]))
    lab_of = dict(zip(inv["index"], inv["label"]))
    by_md5 = defaultdict(list)
    for k, m in md5s:
        by_md5[m].append(k)
    dup_rows = []
    for m, ks in by_md5.items():
        if len(ks) > 1:
            keep = min(ks)
            for k in ks:
                if k != keep:
                    dup_rows.append(dict(kind="exact", i=keep, j=k, hamming=0))
                    if not inv.at[k, "exclude"]:
                        inv.at[k, "exclude"] = True
                        inv.at[k, "exclude_reason"] = f"exact duplicate of index {keep}"
    idx_list = [k for k, _ in hashes]
    for i, j, dist in near_pairs([h for _, h in hashes], a.phash_threshold):
        ki, kj = idx_list[i], idx_list[j]
        if dist == 0 and inv.at[ki, "md5"] == inv.at[kj, "md5"]:
            continue  # already recorded as exact
        dup_rows.append(dict(kind="near", i=ki, j=kj, hamming=dist))
    dups = pd.DataFrame(dup_rows, columns=["kind", "i", "j", "hamming"])
    if len(dups):
        dups["file_i"] = dups["i"].map(dict(zip(inv["index"], inv["file"])))
        dups["file_j"] = dups["j"].map(dict(zip(inv["index"], inv["file"])))
        dups["pid_i"] = dups["i"].map(pid_of)
        dups["pid_j"] = dups["j"].map(pid_of)
        dups["same_patient"] = dups["pid_i"] == dups["pid_j"]
        dups["label_conflict"] = dups["i"].map(lab_of) != dups["j"].map(lab_of)

    # 4. Patient groups (merge patients that share duplicate images).
    pids = sorted(p for p in inv.loc[inv["readable"], "pid"].unique() if p)
    dsu = DSU(pids)
    if len(dups):
        for _, d in dups[~dups["same_patient"]].iterrows():
            if d["pid_i"] and d["pid_j"]:
                dsu.union(d["pid_i"], d["pid_j"])
    group_name = {p: dsu.find(p) for p in pids}
    gid = {g: n for n, g in enumerate(sorted(set(group_name.values())))}
    inv["group_id"] = inv["pid"].map(lambda p: gid.get(group_name.get(p), -1))

    pat = (inv[inv["readable"]].groupby("pid")
           .agg(n_images=("index", "size"),
                labels=("label", lambda s: ",".join(map(str, sorted(set(s))))),
                group_id=("group_id", "first"))
           .reset_index())
    pat["mixed_labels"] = pat["labels"].str.contains(",")

    # 5. Patient-grouped, class-stratified folds.
    use = inv[~inv["exclude"]].copy()
    fold_cols, checks = [], []
    for s in a.seeds:
        sgkf = StratifiedGroupKFold(n_splits=a.folds, shuffle=True, random_state=s)
        col = f"fold_seed{s}"
        use[col] = -1
        for f, (_, te) in enumerate(sgkf.split(use, use["label"], groups=use["group_id"])):
            use.iloc[te, use.columns.get_loc(col)] = f
        cross = use.groupby("group_id")[col].nunique()
        checks.append(dict(seed=s, groups_crossing_folds=int((cross > 1).sum())))
        fold_cols.append(col)
    inv = inv.merge(use[["index"] + fold_cols], on="index", how="left")
    for c in fold_cols:
        inv[c] = inv[c].fillna(-1).astype(int)

    # 6. Authors' cvind.mat.
    cv_note = "cvind.mat not found."
    if cvind_path:
        try:
            cv = read_cvind(cvind_path)
            if len(cv) == len(inv):
                inv["cvind_fold"] = cv
                spans = inv[inv["readable"]].groupby("pid")["cvind_fold"].nunique()
                cv_note = (f"cvind.mat has {len(cv)} entries, folds {sorted(set(cv.tolist()))}; "
                           f"{int((spans > 1).sum())} of {len(spans)} patients span more than one cvind fold "
                           f"({'patient-disjoint' if (spans > 1).sum() == 0 else 'NOT patient-disjoint'}).")
            else:
                cv_note = f"cvind.mat has {len(cv)} entries but {len(inv)} images were found; not compared."
        except Exception as e:  # noqa: BLE001
            cv_note = f"cvind.mat could not be read: {e}"

    # 7. Outputs.
    summ = []
    for c in fold_cols:
        t = inv[inv[c] >= 0]
        for f in range(a.folds):
            ff = t[t[c] == f]
            summ.append(dict(seed=c.replace("fold_seed", ""), fold=f, images=len(ff), patients=ff["pid"].nunique(),
                             **{LABELS[l]: int((ff["label"] == l).sum()) for l in LABELS}))
    summ = pd.DataFrame(summ)

    manifest_cols = ["index", "file", "pid", "group_id", "label", "label_name", "exclude", "exclude_reason"] \
        + fold_cols + (["cvind_fold"] if "cvind_fold" in inv else [])
    manifest = inv[manifest_cols]
    mpath = os.path.join(a.out, "split_manifest.csv")
    manifest.to_csv(mpath, index=False)
    sha = hashlib.sha256(open(mpath, "rb").read()).hexdigest()
    with open(os.path.join(a.out, "split_manifest.sha256"), "w") as fh:
        fh.write(f"{sha}  split_manifest.csv\n")
    inv.to_csv(os.path.join(a.out, "inventory.csv"), index=False)
    dups.to_csv(os.path.join(a.out, "duplicates.csv"), index=False)
    pat.to_csv(os.path.join(a.out, "patients.csv"), index=False)
    summ.to_csv(os.path.join(a.out, "fold_summary.csv"), index=False)

    readable = inv["readable"]
    n_exact = int((dups["kind"] == "exact").sum()) if len(dups) else 0
    near = dups[dups["kind"] == "near"] if len(dups) else dups
    lines = [
        "# Figshare brain tumour dataset: week-1 audit",
        "",
        f"Run: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}  ",
        f"Input: `{os.path.basename(os.path.abspath(a.input))}`  ",
        f"Split manifest SHA-256: `{sha}`",
        "",
        "## Inventory",
        "",
        f"- Image files found: {len(inv)} (expected 3,064)",
        f"- Readable: {int(readable.sum())}; unreadable: {int((~readable).sum())}",
        f"- Patients (unique PID): {inv.loc[readable, 'pid'].nunique()} (expected 233)",
        f"- Patients with more than one label: {int(pat['mixed_labels'].sum())}",
        f"- Class counts: " + ", ".join(f"{LABELS[l]} {int((inv['label'] == l).sum())}" for l in LABELS),
        f"- Image sizes: " + ", ".join(f"{h}x{w}: {n}" for (h, w), n in
                                       Counter(zip(inv.loc[readable, 'height'], inv.loc[readable, 'width'])).most_common()),
        f"- Constant images: {int(inv['flag_constant'].sum())}; empty tumour masks: {int(inv['flag_empty_mask'].sum())}",
        "",
        "## Duplicates",
        "",
        f"- Exact duplicate copies (identical pixels): {n_exact}",
        f"- Near-duplicate pairs (pHash Hamming <= {a.phash_threshold}): {len(near)}",
        f"  - within the same patient (usually adjacent slices, expected): {int(near['same_patient'].sum()) if len(near) else 0}",
        f"  - across different patients (merged into one group): {int((~near['same_patient']).sum()) if len(near) else 0}",
        f"  - with conflicting labels: {int(near['label_conflict'].sum()) if len(near) else 0}",
        f"- Patient groups after merging: {inv.loc[readable, 'group_id'].nunique()}",
        f"- Images excluded from the split: {int(inv['exclude'].sum())}",
        "",
        "Review cross-patient pairs in duplicates.csv by eye before relying on the merge.",
        "",
        "## Split",
        "",
        f"- {a.folds}-fold StratifiedGroupKFold by patient group, seeds {a.seeds}",
        "- Groups crossing folds: " + ", ".join(f"seed {c['seed']}: {c['groups_crossing_folds']}" for c in checks)
        + " (must be 0)",
        f"- Authors' folds: {cv_note}",
        "",
        "Per-fold counts are in fold_summary.csv.",
        "",
        "## Files",
        "",
        "- split_manifest.csv: the frozen split; use it for every experiment",
        "- split_manifest.sha256: checksum; re-check it before each run",
        "- inventory.csv: every file with checks, hashes and flags",
        "- duplicates.csv: exact and near-duplicate pairs",
        "- patients.csv: per-patient counts, labels and group",
        "- fold_summary.csv: images, patients and classes per fold",
    ]
    with open(os.path.join(a.out, "audit_report.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    with open(os.path.join(a.out, "run_config.json"), "w") as fh:
        json.dump(vars(a), fh, indent=2)
    print("\n".join(lines))
    if any(c["groups_crossing_folds"] for c in checks):
        sys.exit("ERROR: a patient group crosses folds.")


if __name__ == "__main__":
    main()
