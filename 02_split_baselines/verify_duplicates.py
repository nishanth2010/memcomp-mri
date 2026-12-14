#!/usr/bin/env python3
"""
Step 2 of week 2: check the week-1 near-duplicate pairs with stricter pixel tests, then
rebuild the patient groups and the frozen split from the confirmed pairs only.

Why: the week-1 audit merged patients whenever two of their images had perceptual hashes
(pHash, 64 bits) within Hamming distance 4. On MRI slices of the same sequence and
orientation, pHash at that threshold also matches different people with similar head
shape, so it merged patients with different tumour types into large groups. Merging is
safe against leakage, but it is not a patient-level split and it is hard to defend in a
paper. A real duplicate (the same slice stored twice) should match almost pixel for pixel
AND have the tumour mask in the same place.

For each near-duplicate pair the script computes, on the 256x256 cache:
  ssim   structural similarity (Gaussian window, sigma 1.5)
  corr   Pearson correlation of the pixels
  dice   overlap of the two tumour masks
A cross-patient pair is CONFIRMED when ssim >= --ssim-min AND dice >= --dice-min.
Same-patient pairs (mostly adjacent slices) are scored too, as a reference.

Usage
  python verify_duplicates.py --cache cache --audit ../01_data_audit/audit_out --out audit_out_v2

Outputs (in --out)
  pair_checks.csv           every near pair with ssim, corr, dice and the decision
  pairs_cross_patient_*.png side-by-side pictures of every cross-patient pair, for review by eye
  split_manifest.csv        rebuilt split (same columns, seeds and folds as week 1)
  split_manifest.sha256, patients.csv, fold_summary.csv, verify_report.md

--accept all     reproduces the week-1 grouping (merges every pHash pair); use it to check
                 that this script rebuilds the week-1 manifest byte for byte.
--accept none    merges no image pairs (groups = patients, after the record-number merge below).

PIDs that share an MR record number and differ only by a letter suffix (MR024780B, MR024780D,
MR024780E ...) are merged into one patient as well, unless --no-stem-merge is given.
"""
import argparse
import hashlib
import os
import re
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figshare_io import DSU, LABELS  # noqa: E402


# ----------------------------------------------------------------------------- similarity
def ssim(a, b, sigma=1.5, data_range=1.0):
    from scipy.ndimage import gaussian_filter
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    c1, c2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2
    mu_a, mu_b = gaussian_filter(a, sigma), gaussian_filter(b, sigma)
    saa = gaussian_filter(a * a, sigma) - mu_a ** 2
    sbb = gaussian_filter(b * b, sigma) - mu_b ** 2
    sab = gaussian_filter(a * b, sigma) - mu_a * mu_b
    m = ((2 * mu_a * mu_b + c1) * (2 * sab + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (saa + sbb + c2))
    return float(m.mean())


def corr(a, b):
    a = a.astype(np.float64).ravel()
    b = b.astype(np.float64).ravel()
    if a.std() == 0 or b.std() == 0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def dice(ma, mb):
    ma, mb = ma > 0, mb > 0
    s = ma.sum() + mb.sum()
    return float(2 * np.logical_and(ma, mb).sum() / s) if s else 1.0


# ----------------------------------------------------------------------------- split rebuild
def pid_stem(pid):
    """Glioma PIDs such as MR024780B, MR024780D and MR024780E share the record number MR024780 and
    differ only by a letter suffix. They are treated as the same person."""
    m = re.match(r"^(MR\d+)[A-Z]?$", pid)
    return m.group(1) if m else pid


def stem_pairs(pids):
    by = {}
    for p in pids:
        by.setdefault(pid_stem(p), []).append(p)
    return [(ps[0], q) for ps in by.values() for q in ps[1:]]


def rebuild_split(man, accepted_pairs, seeds, folds):
    """Same procedure as week-1 audit_figshare.py, steps 4-5."""
    from sklearn.model_selection import StratifiedGroupKFold
    man = man.copy()
    pids = sorted(p for p in man["pid"].unique() if p)
    dsu = DSU(pids)
    for pi, pj in accepted_pairs:
        dsu.union(pi, pj)
    root = {p: dsu.find(p) for p in pids}
    gid = {g: n for n, g in enumerate(sorted(set(root.values())))}
    man["group_id"] = man["pid"].map(lambda p: gid[root[p]])

    use = man[~man["exclude"]].copy()
    checks, fold_cols = [], []
    for s in seeds:
        col = f"fold_seed{s}"
        sgkf = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=s)
        use[col] = -1
        for f, (_, te) in enumerate(sgkf.split(use, use["label"], groups=use["group_id"])):
            use.iloc[te, use.columns.get_loc(col)] = f
        checks.append(dict(seed=s, crossing=int((use.groupby("group_id")[col].nunique() > 1).sum())))
        fold_cols.append(col)
    man = man.drop(columns=[c for c in man.columns if c.startswith("fold_seed")])
    man = man.merge(use[["index"] + fold_cols], on="index", how="left")
    for c in fold_cols:
        man[c] = man[c].fillna(-1).astype(int)
    cols = ["index", "file", "pid", "group_id", "label", "label_name", "exclude", "exclude_reason"] \
        + fold_cols + (["cvind_fold"] if "cvind_fold" in man else [])
    return man[cols], checks


def fold_summary(man, folds):
    rows = []
    for c in [c for c in man.columns if c.startswith("fold_seed")]:
        t = man[man[c] >= 0]
        for f in range(folds):
            ff = t[t[c] == f]
            rows.append(dict(seed=c.replace("fold_seed", ""), fold=f, images=len(ff),
                             patients=ff["pid"].nunique(),
                             **{LABELS[l]: int((ff["label"] == l).sum()) for l in LABELS}))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- pictures
def pair_pages(pairs, images, out, prefix, per_page=8):
    from PIL import Image, ImageDraw
    tile, cap = 192, 34
    files = []
    for p0 in range(0, len(pairs), per_page):
        chunk = pairs.iloc[p0:p0 + per_page]
        canvas = Image.new("L", (3 * tile, len(chunk) * (tile + cap)), 255)
        draw = ImageDraw.Draw(canvas)
        for r, row in enumerate(chunk.itertuples(index=False)):
            a = images[row.i].astype(np.float32)
            b = images[row.j].astype(np.float32)
            y = r * (tile + cap)
            for c, x in enumerate([a, b, np.abs(a - b)]):
                im = Image.fromarray((np.clip(x, 0, 1) * 255).astype(np.uint8)).resize((tile, tile))
                canvas.paste(im, (c * tile, y + cap))
            draw.text((4, y + 2), f"{row.file_i} pid {row.pid_i} ({LABELS[row.label_i]})  vs  "
                                  f"{row.file_j} pid {row.pid_j} ({LABELS[row.label_j]})", fill=0)
            draw.text((4, y + 17), f"hamming {row.hamming}  ssim {row.ssim:.3f}  corr {row.corr:.3f}  "
                                   f"mask dice {row.dice:.2f}  -> {row.decision}   [left | right | difference]",
                      fill=0)
        path = os.path.join(out, f"{prefix}_{p0 // per_page + 1:02d}.png")
        canvas.save(path)
        files.append(os.path.basename(path))
    return files


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", default="cache", help="Folder written by prepare_cache.py")
    ap.add_argument("--audit", required=True, help="Week-1 audit_out folder")
    ap.add_argument("--out", default="audit_out_v2")
    ap.add_argument("--ssim-min", type=float, default=0.95)
    ap.add_argument("--dice-min", type=float, default=0.80)
    ap.add_argument("--accept", choices=["verified", "all", "none"], default="verified")
    ap.add_argument("--no-pictures", action="store_true")
    ap.add_argument("--no-stem-merge", action="store_true",
                    help="Do not merge PIDs that share an MR record number (e.g. MR024780B and MR024780E)")
    a = ap.parse_args()

    import json
    cfg = json.load(open(os.path.join(a.audit, "run_config.json")))
    seeds, folds = cfg["seeds"], cfg["folds"]
    man = pd.read_csv(os.path.join(a.audit, "split_manifest.csv"),
                      dtype={"pid": str, "exclude_reason": str}, keep_default_na=False)
    dups = pd.read_csv(os.path.join(a.audit, "duplicates.csv"), dtype={"pid_i": str, "pid_j": str})
    os.makedirs(a.out, exist_ok=True)

    lab = dict(zip(man["index"], man["label"]))
    dups["label_i"] = dups["i"].map(lab)
    dups["label_j"] = dups["j"].map(lab)

    images = masks = None
    if a.accept == "verified" or not a.no_pictures:
        idx = pd.read_csv(os.path.join(a.cache, "index.csv"), dtype={"pid": str})
        if not (idx["file"].tolist() == man["file"].tolist() and idx["pid"].tolist() == man["pid"].tolist()):
            sys.exit("cache/index.csv does not match the manifest row order; rerun prepare_cache.py")
        images = np.load(os.path.join(a.cache, "images_256.npy"), mmap_mode="r")
        masks = np.load(os.path.join(a.cache, "masks_256.npy"), mmap_mode="r")

    if images is not None:
        m = []
        for k, r in enumerate(dups.itertuples(index=False)):
            ia, ib = images[r.i].astype(np.float32), images[r.j].astype(np.float32)
            m.append(dict(ssim=ssim(ia, ib), corr=corr(ia, ib), dice=dice(masks[r.i], masks[r.j])))
            if (k + 1) % 100 == 0:
                print(f"  scored {k + 1}/{len(dups)} pairs")
        dups = pd.concat([dups, pd.DataFrame(m)], axis=1)
        dups["passes_pixel_test"] = (dups["ssim"] >= a.ssim_min) & (dups["dice"] >= a.dice_min)
    else:
        dups["ssim"] = dups["corr"] = dups["dice"] = np.nan
        dups["passes_pixel_test"] = False

    cross = ~dups["same_patient"]
    if a.accept == "all":
        acc = cross
    elif a.accept == "none":
        acc = cross & False
    else:
        acc = cross & dups["passes_pixel_test"]
    dups["decision"] = np.where(~cross, "same patient", np.where(acc, "MERGE", "not merged"))
    dups.to_csv(os.path.join(a.out, "pair_checks.csv"), index=False)

    pairs = list(zip(dups.loc[acc, "pid_i"], dups.loc[acc, "pid_j"]))
    stems = [] if (a.no_stem_merge or a.accept == "all") else stem_pairs(sorted(man["pid"].unique()))
    new, checks = rebuild_split(man, pairs + stems, seeds, folds)
    n_stem = len({pid_stem(p) for q in stems for p in q})
    mpath = os.path.join(a.out, "split_manifest.csv")
    new.to_csv(mpath, index=False)
    sha = hashlib.sha256(open(mpath, "rb").read()).hexdigest()
    with open(os.path.join(a.out, "split_manifest.sha256"), "w") as fh:
        fh.write(f"{sha}  split_manifest.csv\n")
    summ = fold_summary(new, folds)
    summ.to_csv(os.path.join(a.out, "fold_summary.csv"), index=False)
    pat = (new.groupby("pid").agg(n_images=("index", "size"),
                                  labels=("label", lambda s: ",".join(map(str, sorted(set(s))))),
                                  group_id=("group_id", "first")).reset_index())
    grp = new.groupby("group_id").agg(patients=("pid", "nunique"), labels=("label", "nunique"))
    pat.to_csv(os.path.join(a.out, "patients.csv"), index=False)

    pics = []
    if not a.no_pictures and images is not None:
        cp = dups[cross].sort_values("ssim", ascending=False)
        pics = pair_pages(cp, images, a.out, "pairs_cross_patient")

    old_sha = open(os.path.join(a.audit, "split_manifest.sha256")).read().split()[0]
    same = dups[~cross]
    cpx = dups[cross]

    def q(s):
        return "n/a" if s.isna().all() else f"median {s.median():.3f}, range {s.min():.3f} to {s.max():.3f}"

    lines = [
        "# Duplicate verification and rebuilt split",
        "",
        f"Run: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}  ",
        f"Mode: `--accept {a.accept}`; confirmed = ssim >= {a.ssim_min} and mask dice >= {a.dice_min}",
        "",
        "## Pixel tests on the week-1 pHash pairs",
        "",
        f"- Same-patient pairs: {len(same)}; ssim {q(same['ssim'])}; mask dice {q(same['dice'])}",
        f"- Cross-patient pairs: {len(cpx)}; ssim {q(cpx['ssim'])}; mask dice {q(cpx['dice'])}",
        f"- Cross-patient pairs that pass the pixel test: {int(cpx['passes_pixel_test'].sum())}",
        f"- Cross-patient pairs with conflicting labels that pass: "
        f"{int((cpx['passes_pixel_test'] & cpx['label_conflict']).sum())} (any here would be a labelling error: inspect by eye)",
        f"- Image pairs merged in this rebuild: {int(acc.sum())}",
        f"- PIDs merged because they share an MR record number: {len(stems) + n_stem if stems else 0} PIDs "
        f"in {n_stem} record numbers" + ("" if stems else " (stem merge off)"),
        "",
        "## Rebuilt split",
        "",
        f"- Patient groups: {new['group_id'].nunique()} (week 1: {man['group_id'].nunique()}); "
        f"groups with more than one patient: {int((grp['patients'] > 1).sum())}; "
        f"groups mixing tumour types: {int((grp['labels'] > 1).sum())}",
        f"- Groups crossing folds: " + ", ".join(f"seed {c['seed']}: {c['crossing']}" for c in checks) + " (must be 0)",
        f"- Fold sizes (images): " + ", ".join(
            f"seed {s}: {'/'.join(str(v) for v in g['images'])}" for s, g in summ.groupby("seed")),
        f"- New manifest SHA-256: `{sha}`",
        f"- Week-1 manifest SHA-256: `{old_sha}`" + ("  (identical)" if sha == old_sha else ""),
        "",
        "Pictures for review by eye: " + (", ".join(pics) if pics else "none"),
    ]
    open(os.path.join(a.out, "verify_report.md"), "w").write("\n".join(lines) + "\n")
    json.dump(dict(vars(a), seeds=seeds, folds=folds), open(os.path.join(a.out, "run_config.json"), "w"), indent=2)
    print("\n".join(lines))
    if any(c["crossing"] for c in checks):
        sys.exit("ERROR: a patient group crosses folds.")


if __name__ == "__main__":
    main()
