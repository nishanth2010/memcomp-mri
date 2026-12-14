"""
E12 final screen (used in the paper): re-apply the external-set screen with a stricter threshold.
Removes every image with SSIM >= 0.40 to any Figshare image, or r >= 0.97 and SSIM >= 0.25, and every
'Augmented' image. Keeps the first screen as screen_v1.csv and moves old e12a/e12b results to *_old.csv.

Usage (repository root, after `run.sh ext`):
    python 13_external_validation_bench/rescreen.py bdneuro pmram
    python 13_external_validation_bench/ext_eval.py --name bdneuro --jobs 12   (and the same for pmram)
"""
import sys, os, shutil
import pandas as pd
T = 0.40
for n in sys.argv[1:]:
    d = "external/" + n + "/"
    if not os.path.exists(d + "screen_v1.csv"):
        shutil.copy(d + "screen.csv", d + "screen_v1.csv")
    for f in ["e12a", "e12b"]:
        if os.path.exists(d + f + ".csv"):
            os.replace(d + f + ".csv", d + f + "_old.csv")
    s = pd.read_csv(d + "screen_v1.csv")
    aug = s["file"].str.startswith("Augment")
    hi = s["ssim"] >= T
    rc = (s["corr"] >= 0.97) & (s["ssim"] >= T - 0.15)
    s["removed"] = hi | rc | aug
    s.to_csv(d + "screen.csv", index=False)
    k = s[~s["removed"]]
    print(n, "kept", len(k))
    print(k["label"].value_counts().sort_index())
