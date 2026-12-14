#!/usr/bin/env python3
"""
Step 4 of week 2: collect the results of train_cnn.py into one table.

For each architecture and seed it reports
  - per outer fold: slice-level test metrics, and the inner-CV (OOF) metrics
  - pooled over the outer folds that are finished: slice-level and patient-level metrics
    with patient-bootstrap 95% confidence intervals (1,000 resamples of patients)

Usage
  python summarize.py --runs runs --out results
Outputs: results/summary.md, results/per_fold.csv, results/pooled.csv
"""
import argparse
import glob
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import bootstrap_ci, metrics, patient_level  # noqa: E402

KEYS = ["accuracy", "macro_f1", "balanced_accuracy", "mcc", "auc_ovr_macro", "ece",
        "sens_meningioma", "sens_glioma", "sens_pituitary"]


def mfun(d):
    return metrics(d["y"].to_numpy(), d[["p0", "p1", "p2"]].to_numpy())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="results")
    ap.add_argument("--reps", type=int, default=1000)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    per_fold, pooled = [], []
    shas = set()
    for sd in sorted(glob.glob(os.path.join(a.runs, "*", "seed*"))):
        arch, seed = sd.split(os.sep)[-2], sd.split(os.sep)[-1]
        preds = []
        for od in sorted(glob.glob(os.path.join(sd, "outer*"))):
            f = od.split("outer")[-1]
            row = dict(arch=arch, seed=seed, outer_fold=f)
            if os.path.exists(os.path.join(od, "config.json")):
                shas.add(json.load(open(os.path.join(od, "config.json")))["manifest_sha256"])
            if os.path.exists(os.path.join(od, "test_pred.csv")):
                d = pd.read_csv(os.path.join(od, "test_pred.csv"), dtype={"pid": str})
                preds.append(d)
                row.update({f"test_{k}": v for k, v in mfun(d).items() if k in KEYS + ["n"]})
            if os.path.exists(os.path.join(od, "inner_metrics.json")):
                im = json.load(open(os.path.join(od, "inner_metrics.json")))
                row.update({f"oof_{k}": im[k] for k in ["accuracy", "macro_f1"]})
            per_fold.append(row)
        if not preds:
            continue
        d = pd.concat(preds, ignore_index=True)
        for level, data, fn in [("slice", d, mfun), ("patient", patient_level(d), mfun)]:
            m = fn(data)
            lo, hi = bootstrap_ci(data, fn, reps=a.reps)
            r = dict(arch=arch, seed=seed, level=level, outer_folds=len(preds), n=m["n"])
            for k in KEYS:
                r[k] = m[k]
                r[f"{k}_ci"] = f"{lo[k]:.3f}-{hi[k]:.3f}"
            pooled.append(r)

    if not per_fold:
        sys.exit(f"No runs found under {a.runs}/")
    pf = pd.DataFrame(per_fold)
    po = pd.DataFrame(pooled)
    pf.to_csv(os.path.join(a.out, "per_fold.csv"), index=False)
    po.to_csv(os.path.join(a.out, "pooled.csv"), index=False)

    lines = ["# Week-2 baseline results", ""]
    lines.append("Split manifest SHA-256: " + ", ".join(f"`{s}`" for s in sorted(shas))
                 + ("  **WARNING: runs used different manifests**" if len(shas) > 1 else ""))
    lines += ["", "## Pooled over finished outer folds (95% patient-bootstrap CI)", "",
              "| Model | Seed | Level | Folds | n | Accuracy | Macro-F1 | Bal. acc. | MCC | AUC (OvR) | ECE |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in pooled:
        c = lambda k: f"{r[k]:.3f} ({r[k + '_ci']})"  # noqa: E731
        lines.append(f"| {r['arch']} | {r['seed']} | {r['level']} | {r['outer_folds']} | {r['n']} | {c('accuracy')} | "
                     f"{c('macro_f1')} | {c('balanced_accuracy')} | {c('mcc')} | {c('auc_ovr_macro')} | {r['ece']:.3f} |")
    lines += ["", "## Per outer fold (slice level)", "", pf.round(4).to_markdown(index=False)
              if _has_tabulate() else pf.round(4).to_string(index=False)]
    open(os.path.join(a.out, "summary.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


def _has_tabulate():
    try:
        import tabulate  # noqa: F401
        return True
    except ImportError:
        return False


if __name__ == "__main__":
    main()
