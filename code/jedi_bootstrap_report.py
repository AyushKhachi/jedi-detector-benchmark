"""Confidence intervals and pairwise gaps from the bootstrap replicates of jedi_bootstrap.py.

  python jedi_bootstrap_report.py [--dir ~/Jedi/Result/bootstrap]

Two intervals are reported for the mean over the three runs of each model:
  test   - test-set sampling only: the three runs are averaged in every image replicate;
  total  - test-set sampling and run-to-run variation: in every image replicate each model's three runs are also
           redrawn with replacement before averaging (a two-level bootstrap; with three runs this slightly
           understates the run-to-run part).
Pairwise differences use the same image replicate for both models (paired). A gap is called resolved when the
95% interval of the difference excludes zero.
AP is a non-linear statistic and its bootstrap replicates are biased upwards (about +0.7 AP overall and +1.3 AP on
the rare classes here, from duplicated images); every percentile interval is therefore shifted by the bootstrap
bias (mean of the replicates minus the actual value). For the paired differences the bias is below 0.1 AP.
"""
import argparse, os
import numpy as np
import pandas as pd
import jedi_compare as cmp
import jedi_common as jc


def metrics(npz):
    AP, AP50, g, names = npz["AP"], npz["AP50"], npz["groups"], list(npz["cat_names"])
    machine = np.array([n == "machine" for n in names])
    with np.errstate(all="ignore"), __import__("warnings").catch_warnings():
        __import__("warnings").simplefilter("ignore", RuntimeWarning)
        M = {"AP": np.nanmean(AP, -1), "AP50": np.nanmean(AP50, -1),
             "AP_rare": np.nanmean(AP[..., g == "rare"], -1), "AP_common": np.nanmean(AP[..., g == "common"], -1),
             "AP_frequent": np.nanmean(AP[..., g == "frequent"], -1), "AP_organisms": np.nanmean(AP[..., ~machine], -1)}
    return {k: 100 * v for k, v in M.items()}                  # each: [replicate, run, model]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dir", default=os.path.expanduser("~/Jedi/Result/bootstrap"))
    a = ap.parse_args(); z = np.load(os.path.join(a.dir, "per_class_ap.npz"))
    folders = list(z["models"]); reg = cmp.load_registry()
    names = [cmp.load_summaries([os.path.expanduser("~/Jedi/Result/models")], reg)[f]["model"] for f in folders]
    M = metrics(z); B = M["AP"].shape[0] - 1; R = M["AP"].shape[1]
    rng = np.random.default_rng(1)
    pick = rng.integers(0, R, size=(B, len(folders), R))       # run redraw per replicate and model
    rows, mean_test, mean_total = [], {}, {}
    for k, v in M.items():
        point = v[0].mean(0)                                    # replicate 0 = actual test set, mean of the runs
        test = v[1:].mean(1)                                    # B x model
        total = np.take_along_axis(v[1:].transpose(0, 2, 1), pick, 2).mean(2)
        test, total = test - (test.mean(0) - point), total - (total.mean(0) - point)    # bias-corrected
        mean_test[k], mean_total[k] = test, total
        for i, n in enumerate(names):
            rows.append(dict(metric=k, model=n, folder=folders[i], mean=point[i], run_sd=v[0, :, i].std(ddof=1),
                             boot_bias=v[1:, :, i].mean() - point[i],
                             ci_test_lo=np.percentile(test[:, i], 2.5), ci_test_hi=np.percentile(test[:, i], 97.5),
                             ci_total_lo=np.percentile(total[:, i], 2.5), ci_total_hi=np.percentile(total[:, i], 97.5)))
    ci = pd.DataFrame(rows); ci.round(2).to_csv(os.path.join(a.dir, "ci_per_model.csv"), index=False)
    order = list(ci[ci.metric == "AP"].sort_values("mean", ascending=False)["model"])
    pr = []
    for k in M:
        pt = M[k][0].mean(0)
        for i in range(len(names)):
            for j in range(len(names)):
                if i == j: continue
                dt, dT = mean_test[k][:, i] - mean_test[k][:, j], mean_total[k][:, i] - mean_total[k][:, j]
                pr.append(dict(metric=k, model_a=names[i], model_b=names[j], diff=pt[i] - pt[j],
                               test_lo=np.percentile(dt, 2.5), test_hi=np.percentile(dt, 97.5),
                               total_lo=np.percentile(dT, 2.5), total_hi=np.percentile(dT, 97.5),
                               p_total=min(1.0, 2 * min((dT <= 0).mean(), (dT >= 0).mean()))))
    P = pd.DataFrame(pr)
    P["resolved_test"] = (P.test_lo > 0) | (P.test_hi < 0); P["resolved_total"] = (P.total_lo > 0) | (P.total_hi < 0)
    P.round(3).to_csv(os.path.join(a.dir, "pairwise_gaps.csv"), index=False)
    fig_matrix(P, order, a.dir)
    pd.set_option("display.width", 250)
    for k in ("AP", "AP_rare", "AP_organisms", "AP_frequent"):
        print(f"\n== {k} (B={B})"); c = ci[ci.metric == k].set_index("model").loc[order]
        print(c[["mean", "run_sd", "ci_test_lo", "ci_test_hi", "ci_total_lo", "ci_total_hi"]].round(1).to_string())
    print("\n== adjacent gaps in AP order")
    for k in ("AP", "AP_rare"):
        for x, y in zip(order, order[1:]):
            r = P[(P.metric == k) & (P.model_a == x) & (P.model_b == y)].iloc[0]
            print(f"{k:8s} {x:34s} - {y:34s} {r['diff']:+5.1f}  test [{r.test_lo:+.1f},{r.test_hi:+.1f}]  total [{r.total_lo:+.1f},{r.total_hi:+.1f}]  {'resolved' if r.resolved_total else 'tie'}")


def fig_matrix(P, order, out):
    plt = cmp._plt(); from matplotlib.colors import TwoSlopeNorm
    fig, axes = plt.subplots(1, 2, figsize=(16, 7.4), layout="constrained")
    for ax, k, title in zip(axes, ("AP", "AP_rare"), ("AP", "AP on rare classes")):
        d = P[P.metric == k].set_index(["model_a", "model_b"])
        n = len(order); D = np.full((n, n), np.nan); S = np.zeros((n, n), bool)
        for i, x in enumerate(order):
            for j, y in enumerate(order):
                if i != j: D[i, j] = d.loc[(x, y), "diff"]; S[i, j] = d.loc[(x, y), "resolved_total"]
        lim = np.nanmax(np.abs(D))
        im = ax.imshow(D, cmap="RdBu", norm=TwoSlopeNorm(0, -lim, lim))
        for i in range(n):
            for j in range(n):
                if i != j:
                    ax.text(j, i, f"{D[i, j]:.1f}" if S[i, j] else "·", ha="center", va="center", fontsize=6.5,
                            color=("white" if abs(D[i, j]) > 0.55 * lim else cmp.INK) if S[i, j] else cmp.MUTED)
        ax.set_xticks(range(n)); ax.set_yticks(range(n)); ax.grid(False)
        ax.set_xticklabels(order, rotation=60, ha="right", fontsize=7.5); ax.set_yticklabels(order, fontsize=7.5)
        ax.set_title(f"{title}: row minus column", loc="left", color=cmp.INK, fontsize=10)
        fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, label="difference (AP points)")
    fig.supxlabel("numbers: 95% interval (test images and training runs) excludes zero;  ·: unresolved",
                  color=cmp.MUTED, fontsize=9)
    jc._save(fig, out, "fig_pairwise_gaps")


if __name__ == "__main__":
    main()
