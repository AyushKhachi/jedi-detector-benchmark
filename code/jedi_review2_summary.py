"""Aggregate the review-2 training runs (scale study, RFS, O365 pretraining) against their baselines.

  python jedi_review2_summary.py  -> ~/Jedi/Result/review2/summary.csv (+ printed table)
"""
import glob, json, os
import numpy as np, pandas as pd

R2 = os.path.expanduser("~/Jedi/Result/review2")
SEEDS = os.path.expanduser("~/Jedi/Result/seeds")
KEYS = ["AP", "AP50", "AP75", "APs", "APm", "APl", "AP_rare", "AP_common", "AP_frequent", "AR100", "F1_macro"]
NEW = {"19_YOLO26l": "YOLO26l", "20_YOLO26x": "YOLO26x", "21_YOLO26m-RFS": "YOLO26m + RFS",
       "22_D-FINE-M-O365-tuned": "D-FINE-M (O365)"}
BASE = {"09_YOLO26m": "YOLO26m", "15_D-FINE-M-tuned": "D-FINE-M", "13_RF-DETR-M": "RF-DETR-M"}


def find(run_dir, folder):
    f = glob.glob(os.path.join(run_dir, "**", folder, "test", "metrics_test.json"), recursive=True)
    return json.load(open(f[0])) if f else None


def eff(run_dir, folder):
    f = glob.glob(os.path.join(run_dir, "**", folder, "**", "efficiency*.json"), recursive=True) + \
        glob.glob(os.path.join(run_dir, "**", folder, "summary*.json"), recursive=True)
    for p in f:
        d = json.load(open(p))
        e = d.get("efficiency", d)
        if "params_M" in e: return {"params_M": e["params_M"], "gflops": e.get("gflops")}
    return {}


rows = []
for folder, name in {**BASE, **NEW}.items():
    dirs = [os.path.join(SEEDS, r) for r in ("repro42", "seed43", "seed44")] if folder in BASE else \
           [os.path.join(R2, f"seed{s}") for s in (42, 43, 44)]
    ms = [m for m in (find(d, folder) for d in dirs) if m]
    if not ms: continue
    row = {"model": name, "n_runs": len(ms), **eff(dirs[0], folder)}
    for k in KEYS:
        v = np.array([m[k] for m in ms if k in m]) * 100
        row[k] = round(v.mean(), 1); row[k + "_sd"] = round(v.std(ddof=1), 1) if len(v) > 1 else np.nan
        row[k + "_runs"] = " ".join(f"{x:.1f}" for x in v)
    rows.append(row)
df = pd.DataFrame(rows); df.to_csv(os.path.join(R2, "summary.csv"), index=False)
with pd.option_context("display.width", 250, "display.max_columns", 60):
    print(df[["model", "n_runs", "params_M", "gflops"] + [c for k in KEYS for c in (k, k + "_sd")]].to_string(index=False))
    print(df[["model", "AP_runs", "AP_rare_runs"]].to_string(index=False))
