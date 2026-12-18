"""Paired bootstrap gaps for the review-2 experiments (scale, Objects365 pretraining, repeat-factor sampling).

  python jedi_review2_boot_report.py [--dir ~/Jedi/Result/bootstrap_review2]

Reads per_class_ap.npz written by jedi_bootstrap.py over ~/Jedi/Result/bootstrap_review2/seeds and applies the same
bias-corrected two-level (test images + runs) intervals as jedi_bootstrap_report.py, for the comparisons of interest.
"""
import argparse, os
import numpy as np
import pandas as pd
from jedi_bootstrap_report import metrics

PAIRS = [("19_YOLO26l", "09_YOLO26m"), ("20_YOLO26x", "09_YOLO26m"), ("20_YOLO26x", "19_YOLO26l"),
         ("13_RF-DETR-M", "19_YOLO26l"), ("13_RF-DETR-M", "20_YOLO26x"),
         ("22_D-FINE-M-O365-tuned", "15_D-FINE-M-tuned"), ("21_YOLO26m-RFS", "09_YOLO26m")]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dir", default=os.path.expanduser("~/Jedi/Result/bootstrap_review2"))
    a = ap.parse_args(); z = np.load(os.path.join(a.dir, "per_class_ap.npz"))
    folders = list(z["models"]); M = metrics(z); B = M["AP"].shape[0] - 1; R = M["AP"].shape[1]
    pick = np.random.default_rng(1).integers(0, R, size=(B, len(folders), R))
    rows = []
    for k in ("AP", "AP50", "AP_rare", "AP_common", "AP_frequent"):
        v = M[k]; point = v[0].mean(0)
        total = np.take_along_axis(v[1:].transpose(0, 2, 1), pick, 2).mean(2)
        total = total - (total.mean(0) - point)
        for x, y in PAIRS:
            i, j = folders.index(x), folders.index(y); d = total[:, i] - total[:, j]
            lo, hi = np.percentile(d, [2.5, 97.5])
            rows.append(dict(metric=k, model_a=x, model_b=y, diff=point[i] - point[j], total_lo=lo, total_hi=hi,
                             per_run=" ".join(f"{t:+.1f}" for t in v[0, :, i] - v[0, :, j]),
                             resolved=bool(lo > 0 or hi < 0)))
    P = pd.DataFrame(rows); P.round(2).to_csv(os.path.join(a.dir, "review2_pairwise.csv"), index=False)
    pd.set_option("display.width", 250); print(P.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
