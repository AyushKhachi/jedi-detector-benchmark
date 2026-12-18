"""Seed-variance figures: mean +/- sample std of the test metrics over the three seed runs (repro42, seed43, seed44).

  python jedi_seed_figs.py [--seeds ~/Jedi/Result/seeds] [--ref ~/Jedi/Result/models] [--out ~/Jedi/Result/seeds/comparison]

Writes table_seed_mean_std.csv, fig_frequency_groups and fig_accuracy_vs_speed (same style as jedi_compare.py).
Latency, parameters and GFLOPs come from the reference run (--ref): they are properties of the architecture.
"""
import argparse, os
import numpy as np
import jedi_common as jc
import jedi_compare as cmp

RUNS = ("repro42", "seed43", "seed44")
METRICS = ["AP", "AP50", "AP75", "APs", "APm", "APl", "AR100", "AP_rare", "AP_common", "AP_frequent", "F1_macro"]


def seed_table(seeds_dir, ref_dir):
    registry = cmp.load_registry()
    ref, _ = cmp.split_variants(cmp.load_summaries([ref_dir], registry), registry)
    df = cmp.main_table(ref, registry).set_index("_folder")
    runs = [cmp.main_table(cmp.load_summaries([os.path.join(seeds_dir, r, "models")], registry), registry).set_index("_folder")
            for r in RUNS]
    df = df.loc[[f for f in df.index if all(f in r.index for r in runs)]]
    for m in METRICS:
        v = np.stack([r.loc[df.index, m].to_numpy(float) for r in runs])
        df[m + "_ref"] = df[m]; df[m] = v.mean(0); df[m + "_sd"] = v.std(0, ddof=1)
    return df.reset_index()


def extra_rows(extra_dir, folders):
    """Mean/sd rows for models trained only in the review-2 runs (seed42/43/44 under extra_dir); latency etc. from seed42."""
    registry = cmp.load_registry()
    runs = [cmp.main_table(cmp.load_summaries([os.path.join(extra_dir, f"seed{s}")], registry), registry).set_index("_folder")
            for s in (42, 43, 44)]
    df = runs[0].loc[[f for f in folders if all(f in r.index for r in runs)]].copy()
    for m in METRICS:
        v = np.stack([r.loc[df.index, m].to_numpy(float) for r in runs])
        df[m + "_ref"] = np.nan; df[m] = v.mean(0); df[m + "_sd"] = v.std(0, ddof=1)
    return df.reset_index()


def fig_frequency_groups(df, out):
    plt = cmp._plt()
    cols, labels = ["AP_rare", "AP_common", "AP_frequent"], ["rare (<100 train)", "common (100-499)", "frequent (>=500)"]
    d = df.sort_values("AP", ascending=False)
    x = np.arange(len(d)); w = 0.8 / len(cols)
    fig, ax = plt.subplots(figsize=(max(9, 0.75 * len(d) + 2), 4.8))
    for i, (c, lab, colr) in enumerate(zip(cols, labels, ["#86b6ef", "#2a78d6", "#104281"])):
        ax.bar(x + (i - (len(cols) - 1) / 2) * w, d[c], w, color=colr, label=lab, edgecolor="white", linewidth=1.5,
               yerr=d[c + "_sd"], error_kw=dict(ecolor=cmp.INK, elinewidth=0.9, capsize=2, capthick=0.9))
    ax.set_xticks(x); ax.set_xticklabels(d["Model"], rotation=35, ha="right")
    ax.grid(axis="x", visible=False); ax.set(ylabel="test AP@[.5:.95] (mean $\\pm$ s.d., 3 runs)")
    ax.legend(frameon=False, ncol=len(cols), loc="upper right")
    ax.set_ylim(0, (d[cols].to_numpy() + d[[c + "_sd" for c in cols]].to_numpy()).max() * 1.12)
    ax.set_title("Long-tail behaviour: AP by class-frequency group", loc="left", color=cmp.INK)
    jc._save(fig, out, "fig_frequency_groups"); return fig


def fig_accuracy_vs_speed(df, out):
    plt = cmp._plt()
    df = df.copy(); col = "Latency_plot"
    df[col] = df["Latency_fp32_ms"].astype(float)
    idx = list(df.index)                               # two models at the same latency and AP would hide each other:
    for n, i in enumerate(idx):                        # draw such a pair 3% apart on the (log) latency axis
        for j in idx[n + 1:]:
            if abs(np.log(df.at[i, col] / df.at[j, col])) < 0.02 and abs(df.at[i, "AP"] - df.at[j, "AP"]) < 1.0:
                df.at[i, col] *= 0.97; df.at[j, col] *= 1.03
    fig, ax = plt.subplots(figsize=(8, 5.5))
    for g, gd in df.groupby("Family"):                 # error bars first: _scatter fixes the label positions afterwards
        ax.errorbar(gd[col], gd["AP"], yerr=gd["AP_sd"], fmt="none", ecolor=cmp.GROUP_STYLE[g]["color"], elinewidth=1.2,
                    capsize=3, capthick=1.2, zorder=2.5)
    cmp._scatter(ax, df, col, "latency per image, batch 1, FP32 (ms, log scale; lower is better)", logx=True)
    ax.set_ylabel("test AP@[.5:.95] (mean $\\pm$ s.d., 3 runs)")
    cmp._legend_groups(ax, set(df["Family"]), pareto=True, fig=fig)
    gpu = df["GPU"].dropna().unique()
    ax.set_title("Accuracy vs speed" + (f" ({gpu[0]})" if len(gpu) == 1 else ""), loc="left", color=cmp.INK)
    jc._save(fig, out, "fig_accuracy_vs_speed"); return fig


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default=os.path.expanduser("~/Jedi/Result/seeds"))
    ap.add_argument("--ref", default=os.path.expanduser("~/Jedi/Result/models"))
    ap.add_argument("--out", default=os.path.expanduser("~/Jedi/Result/seeds/comparison"))
    ap.add_argument("--extra-dir", default=None, help="review-2 results root with seed42/43/44 (e.g. ~/Jedi/Result/review2)")
    ap.add_argument("--extra", nargs="*", default=[], help="folders from --extra-dir added to the speed figure only")
    a = ap.parse_args()
    df = seed_table(a.seeds, a.ref)
    if a.extra:
        import pandas as pd
        main = df; df = pd.concat([main, extra_rows(os.path.expanduser(a.extra_dir), a.extra)], ignore_index=True)
        os.makedirs(a.out, exist_ok=True)
        fig_accuracy_vs_speed(df, a.out)
        print(df[["Model", "AP", "AP_sd", "Latency_fp32_ms"]].sort_values("AP", ascending=False).round(2).to_string(index=False))
        raise SystemExit
    os.makedirs(a.out, exist_ok=True)
    df.round(2).to_csv(os.path.join(a.out, "table_seed_mean_std.csv"), index=False)
    fig_frequency_groups(df, a.out); fig_accuracy_vs_speed(df, a.out)
    print(df[["Model", "AP", "AP_sd", "AP_ref", "Latency_fp32_ms"]].sort_values("AP", ascending=False).round(2).to_string(index=False))
