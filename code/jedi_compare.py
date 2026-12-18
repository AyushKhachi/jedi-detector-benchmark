"""
jedi_compare.py - cross-model comparison for the J-EDI benchmark paper.

Reads <results_dir>/<model_folder>/summary.json (+ per-class CSV, curves) for every finished model and
writes tables (CSV + LaTeX) and figures (PNG 300 dpi + PDF) into an output folder:

  table_main          AP suite, rare/common/frequent AP, F1, params, GFLOPs, latency, training time
  table_per_class_ap  models x classes AP (test)
  table_tide          TIDE dAP per error type
  table_recipes       training recipe per model (epochs, batch, optimiser / lr, augmentation, EMA, FP16 mode)
  table_ablation_tuning   shared recipe vs tuned recipe for models that have a tuned variant (models.json "tunes")
  fig_ap_ranking, fig_accuracy_vs_speed, fig_accuracy_vs_cost, fig_frequency_groups, fig_object_size,
  fig_per_class_heatmap, fig_tide, fig_pr_curves

    python jedi_compare.py --results ~/Jedi/results/models --out ~/Jedi/results/comparison
Several --results folders may be given (e.g. Kaggle downloads + HPC runs); later folders win on duplicates.
A tuned variant (models.json "tunes": <folder>) replaces its shared-recipe model in the main tables and figures; the
pair goes to table_ablation_tuning. --all-variants keeps both in the main tables / figures.
Speed: FP32 latency is the main metric (every model runs eager PyTorch at FP32); FP16 is secondary, because the
FP16 path differs per framework (see FP16_MODE).
"""
import argparse, glob, json, os
import numpy as np
import jedi_common as jc

GROUP_STYLE = {   # colour = identity of the detector family (fixed order), marker = redundant encoding
    "CNN": dict(color="#2a78d6", marker="o", label="CNN detectors"),
    "YOLO": dict(color="#eb6834", marker="s", label="YOLO family"),
    "DETR": dict(color="#1baf7a", marker="^", label="Detection transformers"),
}
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#7a5bd6"]
INK, MUTED, GRID = "#1f1f1e", "#6b6a63", "#e4e3dd"
# How each benchmark path runs FP16 (run_benchmark.py / train_det.predict_pil / rfdetr 1.11 RFDETR.inference()).
FP16_MODE = {"torchvision": "autocast", "transformers": "autocast", "ultralytics": "FP16 weights (half=True)",
             "rfdetr": "FP16 weights + TorchScript trace"}
# Framework defaults that are not stored in summary.json (Ultralytics 8.4 default.yaml; rfdetr 1.11 training_config.json).
FRAMEWORK_RECIPE = {
    "ultralytics": dict(aug="mosaic (off last 10 ep), HSV, scale 0.5, translate 0.1, flip", ema="0.9999"),
    "rfdetr": dict(aug="flip, multi-scale resize, random crop", ema="0.993"),
}


# Inference input handling per framework, and what each checkpoint was pretrained on before fine-tuning on J-EDI
# (from the model publications / model cards; every detector starts from COCO detection weights).
INPUT_MODE = {"torchvision": "aspect-preserving resize, short side 480 / long side <= 640",
              "ultralytics": "letterbox to 640 (rectangular, 480x640 for 4:3 images)",
              "rfdetr": "stretch to 576x576"}
PRETRAIN = [("fasterrcnn", "ResNet-50 ImageNet-1k (supervised); detector COCO"),
            ("retinanet", "ResNet-50 ImageNet-1k (supervised); detector COCO"),
            ("fcos", "ResNet-50 ImageNet-1k (supervised); detector COCO"),
            ("yolo", "none (backbone trained from scratch); detector COCO"),
            ("rt-detr", "HGNetv2 ImageNet-1k (supervised); detector COCO"),
            ("deformable", "ResNet-50 ImageNet-1k (supervised); detector COCO"),
            ("d-fine", "HGNetv2-B2 ImageNet-1k (supervised); detector COCO"),
            ("rf-detr", "DINOv2 ViT (self-supervised, LVD-142M); detector Objects365 + COCO")]


def _input_pretrain(s):
    fw, folder = s.get("training", {}).get("framework", ""), s.get("_folder", "").lower().replace("_", "-")
    if fw == "transformers":
        inp = "stretch to 640x640" if "d-fine" in folder else "aspect-preserving resize, short side 480 / long side <= 640"
    else:
        inp = INPUT_MODE.get(fw, "")
    pre = next((v for k, v in PRETRAIN if k in folder), "")
    return inp, pre


def model_group(summary_or_folder, registry=None):
    folder = summary_or_folder if isinstance(summary_or_folder, str) else summary_or_folder.get("_folder", "")
    if registry and folder in registry and registry[folder].get("group"):
        return registry[folder]["group"]
    n = folder.lower()
    if "yolo" in n: return "YOLO"
    if "detr" in n or "dfine" in n or "d-fine" in n: return "DETR"
    return "CNN"


def load_registry(here=None):
    p = os.path.join(here or os.path.dirname(os.path.abspath(__file__)), "models.json")
    return {m["folder"]: m for m in jc.load_json(p)} if os.path.exists(p) else {}


def load_summaries(results_dirs, registry=None):
    found = {}
    for rd in results_dirs:
        for p in sorted(glob.glob(os.path.join(rd, "*", "summary.json")) + glob.glob(os.path.join(rd, "*", "*", "summary.json"))):
            s = jc.load_json(p); folder = os.path.basename(os.path.dirname(p))
            if folder in ("Results", "Result"):            # Kaggle download layout: <model>/Results/summary.json
                folder = os.path.basename(os.path.dirname(os.path.dirname(p)))
            s["_folder"], s["_dir"] = folder, os.path.dirname(p)
            found[folder] = s
    order = list(registry) if registry else []
    return dict(sorted(found.items(), key=lambda kv: (order.index(kv[0]) if kv[0] in order else 99, kv[0])))


def _plt():
    plt = jc._plt()
    plt.rcParams.update({"axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True, "font.size": 10})
    return plt


# ------------------------------------------------------------------------------ tables
def main_table(S, registry=None):
    import pandas as pd
    rows = []
    for f, s in S.items():
        t, e, tr = s["test"], s.get("efficiency", {}), s.get("training", {})
        pct = lambda k: 100 * t.get(k, float("nan"))
        rows.append({"Model": s["model"], "Family": model_group(s, registry),
                     "AP": pct("AP"), "AP50": pct("AP50"), "AP75": pct("AP75"),
                     "APs": pct("APs"), "APm": pct("APm"), "APl": pct("APl"), "AR100": pct("AR100"),
                     "AP_rare": pct("AP_rare"), "AP_common": pct("AP_common"), "AP_frequent": pct("AP_frequent"),
                     "AP_organisms": pct("AP_organisms_only"), "F1_macro": pct("F1_macro"),
                     "val_AP": 100 * s["valid"].get("AP", float("nan")),
                     "Params_M": e.get("params_M"), "GFLOPs": e.get("gflops"),
                     "Latency_fp32_ms": e.get("fp32", {}).get("latency_ms_mean"),
                     "Latency_fp16_ms": e.get("fp16", {}).get("latency_ms_mean"),
                     "FPS_fp32": e.get("fp32", {}).get("fps"),
                     "FPS_fp16": e.get("fp16", {}).get("fps"),
                     "GPU": e.get("fp32", {}).get("gpu"),
                     "Train_h": tr.get("train_hours", tr.get("wall_hours_incl_setup")),
                     "Best_epoch": tr.get("best_epoch"), "_folder": f})
    return pd.DataFrame(rows)


def split_variants(S, registry):
    """-> (main summaries, [(shared-recipe folder, tuned folder)]): a tuned variant replaces the model it tunes."""
    pairs = [(registry[f]["tunes"], f) for f in S if registry.get(f, {}).get("tunes") in S]
    drop = {a for a, _ in pairs}
    return {f: s for f, s in S.items() if f not in drop}, pairs


def _recipe_row(s):
    tr, e = s.get("training", {}), s.get("efficiency", {})
    fw = tr.get("framework", "")
    if fw == "ultralytics":
        h = tr.get("hyperparameters", {}) if isinstance(tr.get("hyperparameters"), dict) else {}
        ep, bs, opt = tr.get("epochs_run", tr.get("epochs")), tr.get("batch_used", tr.get("batch")), f"{h.get('optimizer', 'auto')}, lr0 {h.get('lr0', '')}"
        aug, ema = FRAMEWORK_RECIPE[fw]["aug"], FRAMEWORK_RECIPE[fw]["ema"]
    elif fw == "rfdetr":
        ep, bs, opt = tr.get("epochs"), tr.get("effective_batch"), f"AdamW, lr {tr.get('lr', 0):.0e}"
        aug, ema = FRAMEWORK_RECIPE[fw]["aug"], FRAMEWORK_RECIPE[fw]["ema"]
    else:   # train_det.py (torchvision / transformers)
        r = tr.get("recipe", {}) if isinstance(tr.get("recipe"), dict) else {}
        ep, bs = tr.get("epochs_run", r.get("epochs")), tr.get("total_batch")
        opt = f"{str(r.get('opt', '')).replace('adamw', 'AdamW').replace('sgd', 'SGD')}, lr {tr.get('lr', 0):.1e}"
        aug = tr.get("augmentation", "")
        ema = str(tr["ema_decay"]) if tr.get("ema_decay") else "no"
    inp, pre = _input_pretrain(s)
    return {"Model": s["model"], "Framework": fw, "Epochs": ep, "Batch": bs, "Optimiser": opt, "Augmentation": aug,
            "EMA": ema, "Best_epoch": tr.get("best_epoch"), "Input": inp, "Pretraining": pre,
            "FP16_mode": FP16_MODE.get(fw, "")}


def recipe_table(S):
    import pandas as pd
    return pd.DataFrame([_recipe_row(s) for s in S.values()])


def ablation_table(S, pairs):
    import pandas as pd
    rows = []
    for a, b in pairs:
        for f, tag in ((a, "shared"), (b, "tuned")):
            s, r = S[f], _recipe_row(S[f])
            t = s["test"]
            rows.append({"Model": S[a]["model"], "Recipe": tag, "Epochs": r["Epochs"], "Optimiser": r["Optimiser"],
                         "Augmentation": r["Augmentation"], "EMA": r["EMA"], "Best_epoch": r["Best_epoch"],
                         "val_AP": 100 * s["valid"].get("AP", float("nan")), "AP": 100 * t.get("AP", float("nan")),
                         "AP50": 100 * t.get("AP50", float("nan")), "AP_rare": 100 * t.get("AP_rare", float("nan")),
                         "dAP": 100 * (t.get("AP", float("nan")) - S[a]["test"].get("AP", float("nan"))) if tag == "tuned" else float("nan")})
    return pd.DataFrame(rows)


def _tex(v):
    return str(v).replace("_", "\\_").replace("%", "\\%").replace("&", "\\&").replace("<=", "$\\leq$")


def to_latex_plain(df, path, cols, caption, label, fmt="{:.1f}"):
    """Booktabs LaTeX table without highlighting (text columns allowed)."""
    lines = ["\\begin{table*}[t]", "\\centering", f"\\caption{{{caption}}}", f"\\label{{{label}}}",
             "\\resizebox{\\textwidth}{!}{%", "\\begin{tabular}{" + "l" * len(cols) + "}", "\\toprule",
             " & ".join(_tex(c) for c in cols) + " \\\\", "\\midrule"]
    for _, r in df.iterrows():
        cells = [("--" if r[c] is None or (isinstance(r[c], float) and np.isnan(r[c])) else
                  fmt.format(r[c]) if isinstance(r[c], (float, np.floating)) else _tex(r[c])) for c in cols]
        lines.append(" & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}}", "\\end{table*}"]
    open(path, "w").write("\n".join(lines) + "\n")


def to_latex(df, path, cols, higher_better, caption, label, fmt="{:.1f}"):
    """Booktabs LaTeX table, best value per column in bold (no jinja2 dependency)."""
    best = {}
    for c in cols:
        v = df[c].astype(float)
        if c in higher_better and v.notna().any():
            best[c] = v.max() if higher_better[c] else v.min()
    lines = ["\\begin{table*}[t]", "\\centering", f"\\caption{{{caption}}}", f"\\label{{{label}}}",
             "\\resizebox{\\textwidth}{!}{%", "\\begin{tabular}{ll" + "r" * len(cols) + "}", "\\toprule",
             "Model & Family & " + " & ".join(c.replace("_", "\\_") for c in cols) + " \\\\", "\\midrule"]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if v is None or (isinstance(v, float) and np.isnan(v)):
                cells.append("--"); continue
            s = fmt.format(v) if isinstance(v, (int, float, np.floating)) else str(v)
            cells.append(f"\\textbf{{{s}}}" if c in best and np.isclose(float(v), best[c]) else s)
        lines.append(f"{r['Model']} & {r['Family']} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}}", "\\end{table*}"]
    open(path, "w").write("\n".join(lines) + "\n")


def per_class_table(S):
    import pandas as pd
    cols = {}
    for f, s in S.items():
        p = os.path.join(s["_dir"], "test", "per_class_metrics_test.csv")
        if os.path.exists(p):
            d = pd.read_csv(p).set_index("name")
            cols[s["model"]] = 100 * d["AP"]
            meta = d[["group", "train_instances", "test_instances"]]
    if not cols:
        return None
    t = pd.DataFrame(cols)
    return meta.join(t).sort_values("train_instances", ascending=False)


def tide_table(S):
    import pandas as pd
    rows = []
    for f, s in S.items():
        td = (s["test"].get("tide") or {}).get("main")
        if td:
            rows.append({"Model": s["model"], **{k: float(v) for k, v in td.items()}})
    return pd.DataFrame(rows).set_index("Model") if rows else None


# ----------------------------------------------------------------------------- figures
def _legend_groups(ax, groups, loc="best", pareto=False, fig=None, **kw):
    """Family legend; with fig= it goes outside the axes, centred under the figure."""
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], color=GROUP_STYLE[g]["color"], marker=GROUP_STYLE[g]["marker"], linestyle="", markersize=8,
                 label=GROUP_STYLE[g]["label"]) for g in GROUP_STYLE if g in groups]
    if pareto:
        hs.append(Line2D([], [], color=MUTED, linestyle="--", linewidth=1, label="Pareto front"))
    if fig is not None:
        fig.legend(handles=hs, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=len(hs), frameon=False, **kw)
    else:
        ax.legend(handles=hs, loc=loc, frameon=False, **kw)


def fig_ap_ranking(df, out):
    plt = _plt()
    d = df.sort_values("AP")
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(d) + 1.2))
    ax.barh(d["Model"], d["AP"], color=[GROUP_STYLE[g]["color"] for g in d["Family"]], height=0.62,
            edgecolor="white", linewidth=2)
    ax.scatter(d["AP50"], d["Model"], marker="|", s=160, color=INK, zorder=3, label="AP50")
    for y, (ap, ap50) in enumerate(zip(d["AP"], d["AP50"])):
        ax.text(ap - 0.6, y, f"{ap:.1f}", va="center", ha="right", color="white", fontsize=9, fontweight="bold")
    ax.set(xlabel="test AP@[.5:.95] (bars)  |  AP50 (ticks)", xlim=(0, max(d["AP50"].max(), d["AP"].max()) * 1.08))
    ax.grid(axis="y", visible=False)
    _legend_groups(ax, set(d["Family"]), fig=fig)
    ax.set_title("J-EDI test accuracy by model", loc="left", color=INK)
    jc._save(fig, out, "fig_ap_ranking"); return fig


def _pareto(x, y):
    o = np.argsort(x); best = -np.inf; px, py = [], []
    for i in o:
        if y[i] > best:
            best = y[i]; px.append(x[i]); py.append(y[i])
    return px, py


def _scatter(ax, d, xcol, xlabel, logx=False):
    for g, gd in d.groupby("Family"):
        st = GROUP_STYLE[g]
        ax.scatter(gd[xcol], gd["AP"], s=70, color=st["color"], marker=st["marker"], edgecolor="white", linewidth=1.5,
                   zorder=3)
    ok = d[xcol].notna() & d["AP"].notna()
    px, py = _pareto(d.loc[ok, xcol].to_numpy(float), d.loc[ok, "AP"].to_numpy(float))
    ax.step(px, py, where="post", color=MUTED, linewidth=1, linestyle="--", zorder=2, label="Pareto front")
    steps = [(px[0], py[0])] + [q for a, b, c in zip(px[1:], py[:-1], py[1:]) for q in ((a, b), (a, c))]   # where="post"
    ax.margins(x=0.18, y=0.08)
    if logx:
        from matplotlib.ticker import FuncFormatter
        ax.set_xscale("log")
        plain = FuncFormatter(lambda v, _: f"{v:g}")
        sparse = FuncFormatter(lambda v, _: f"{v:g}" if round(v / 10 ** np.floor(np.log10(v))) in (2, 3, 5) else "")
        ax.xaxis.set_major_formatter(plain); ax.xaxis.set_minor_formatter(sparse)
        ax.tick_params(axis="x", which="minor", labelsize=8)
    ax.set(xlabel=xlabel, ylabel="test AP@[.5:.95]")
    _place_labels(ax, d[ok], xcol, lines=[steps])


def _segments_cross(p1, p2, q1, q2):
    d = lambda a, b, c: (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    return d(p1, p2, q1) * d(p1, p2, q2) < 0 and d(q1, q2, p1) * d(q1, q2, p2) < 0


def _seg_hits_box(a, b, bb, n=12):
    return any(bb.contains(*(a + (b - a) * s)) for s in np.linspace(0.15, 0.85, n))


def _seg_near(a, b, c, d, tol=4.0, n=24):
    """Does segment a-b come within tol px of segment c-d (crossing, touching or running along it)?"""
    a, b, c, d = map(np.asarray, (a, b, c, d)); cd = d - c; L = max(float(cd @ cd), 1e-9)
    P = a + np.outer(np.linspace(0.08, 0.92, n), b - a)                 # leave the marker end free
    t = np.clip((P - c) @ cd / L, 0, 1)
    return bool((np.hypot(*(P - (c + np.outer(t, cd))).T) < tol).any())


def _seg_meets_box(a, b, bb):
    """Exact test: does segment a-b touch the box (an end inside, or crossing one of its edges)?"""
    if bb.contains(*a) or bb.contains(*b): return True
    c = [(bb.x0, bb.y0), (bb.x1, bb.y0), (bb.x1, bb.y1), (bb.x0, bb.y1)]
    return any(_segments_cross(a, b, c[e], c[(e + 1) % 4]) for e in range(4))


def _place_labels(ax, pts, xcol, lines=()):
    """Label every point without overlaps: try positions close to the marker first, then further out with a
    leader line, and keep the first one whose box hits no other label, marker or plotted line (e.g. the Pareto
    front), stays inside the axes and whose leader line crosses no other leader line, label or plotted line."""
    fig = ax.figure; fig.canvas.draw(); rend = fig.canvas.get_renderer()
    xy = ax.transData.transform(np.c_[pts[xcol].to_numpy(float), pts["AP"].to_numpy(float)])
    obst = [(P[e], P[e + 1]) for L in lines if len(L) > 1 for P in [ax.transData.transform(np.asarray(L, float))]
            for e in range(len(P) - 1)]
    r_mark = 7 * fig.dpi / 72                                     # marker radius in pixels (s=70 -> ~4.2 pt, + edge)
    axbox = ax.get_window_extent(rend)
    near = [(7, 3), (7, -11), (-7, 3), (-7, -11), (0, 9), (0, -17)]
    far = [(rad * np.cos(a), rad * np.sin(a) - 4) for rad in (22, 32, 44, 58, 74)   # 16 directions, growing radius
           for a in np.deg2rad(np.arange(0, 360, 22.5))]
    placed, leaders = [], []
    order = np.argsort(-np.array([sum(np.hypot(*(xy[i] - xy[j])) < 60 for j in range(len(xy))) for i in range(len(xy))]))
    for i in order:                                               # most crowded points choose first
        r = pts.iloc[i]; best = None
        for k, (dx, dy) in enumerate(near + far):
            ha = "left" if dx > 0 else "right" if dx < 0 else "center"
            t = ax.annotate(r["Model"], (r[xcol], r["AP"]), xytext=(dx, dy), textcoords="offset points", ha=ha,
                            fontsize=8, color=INK, annotation_clip=False, zorder=4)
            bb = t.get_window_extent(rend).expanded(1.06, 1.15)
            hits = sum(bb.overlaps(p) for p in placed)
            hits += sum(_seg_hits_box(a, b, bb) for a, b in leaders)     # no label on top of an earlier leader line
            hits += sum(_seg_meets_box(a, b, bb.expanded(1.0, 1.0).padded(4)) for a, b in obst)   # ... or on the Pareto front
            clear = 2.2 * r_mark                                  # keep labels well away from other markers
            hits += sum(1 for j, (mx, my) in enumerate(xy) if j != i and bb.x0 - clear < mx < bb.x1 + clear
                        and bb.y0 - clear < my < bb.y1 + clear)
            hits += 0 if (axbox.x0 <= bb.x0 and bb.x1 <= axbox.x1 and axbox.y0 <= bb.y0 and bb.y1 <= axbox.y1) else 1
            seg = None
            if k >= len(near):                                    # this position needs a leader line
                end = np.array([(bb.x0 + bb.x1) / 2, (bb.y0 + bb.y1) / 2])   # matplotlib aims the line at the text centre
                seg = (xy[i], end)
                hits += sum(_segments_cross(seg[0], seg[1], a, b) for a, b in leaders)
                hits += sum(_seg_near(seg[0], seg[1], a, b) for a, b in obst)
                hits += sum(_seg_hits_box(seg[0], seg[1], p) for p in placed)
                hits += sum(1 for j, m in enumerate(xy) if j != i and _seg_hits_box(seg[0], seg[1], type(bb).from_bounds(
                    m[0] - r_mark, m[1] - r_mark, 2 * r_mark, 2 * r_mark)))
            score = (hits, k)
            if best is None or score < best[0]:
                if best is not None: best[1].remove()
                best = (score, t, bb, k, seg)
            else:
                t.remove()
            if hits == 0: break
        _, t, bb, k, seg = best
        if seg is not None:                                       # moved away from its marker: draw a leader line
            t.remove()
            t = ax.annotate(r["Model"], (r[xcol], r["AP"]), xytext=t.xyann, textcoords="offset points", ha=t.get_ha(),
                            fontsize=8, color=INK, annotation_clip=False, zorder=4,
                            arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6, shrinkA=1, shrinkB=4))
            leaders.append(seg)
        placed.append(bb)


def fig_accuracy_vs_speed(df, out):
    plt = _plt()
    col = "Latency_fp32_ms"   # FP32 = the same eager-PyTorch path for every model; FP16 paths differ per framework
    fig, ax = plt.subplots(figsize=(8, 5.5))
    _scatter(ax, df, col, "latency per image, batch 1, FP32 (ms, log scale; lower is better)", logx=True)
    _legend_groups(ax, set(df["Family"]), pareto=True, fig=fig)
    gpu = df["GPU"].dropna().unique()
    ax.set_title("Accuracy vs speed" + (f" ({gpu[0]})" if len(gpu) == 1 else ""), loc="left", color=INK)
    jc._save(fig, out, "fig_accuracy_vs_speed"); return fig


def fig_accuracy_vs_cost(df, out):
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    _scatter(axes[0], df, "GFLOPs", "GFLOPs at 480x640 (log scale)", logx=True)
    _scatter(axes[1], df, "Params_M", "parameters (M)")
    axes[1].set_ylabel("")
    _legend_groups(axes[1], set(df["Family"]), pareto=True, fig=fig)
    axes[0].set_title("Accuracy vs compute", loc="left", color=INK); axes[1].set_title("Accuracy vs model size", loc="left", color=INK)
    jc._save(fig, out, "fig_accuracy_vs_cost"); return fig


def _grouped_bars(df, cols, labels, colors, title, out, name, ylabel="test AP@[.5:.95]"):
    plt = _plt()
    d = df.sort_values("AP", ascending=False)
    x = np.arange(len(d)); w = 0.8 / len(cols)
    fig, ax = plt.subplots(figsize=(max(9, 0.75 * len(d) + 2), 4.8))
    for i, (c, lab, colr) in enumerate(zip(cols, labels, colors)):
        ax.bar(x + (i - (len(cols) - 1) / 2) * w, d[c], w, color=colr, label=lab, edgecolor="white", linewidth=1.5)
    ax.set_xticks(x); ax.set_xticklabels(d["Model"], rotation=35, ha="right")
    ax.grid(axis="x", visible=False); ax.set(ylabel=ylabel)
    ax.legend(frameon=False, ncol=len(cols), loc="upper right")
    ax.set_title(title, loc="left", color=INK)
    jc._save(fig, out, name); return fig


def fig_frequency_groups(df, out):   # ordinal: rare -> frequent = light -> dark blue
    return _grouped_bars(df, ["AP_rare", "AP_common", "AP_frequent"], ["rare (<100 train)", "common (100-499)", "frequent (>=500)"],
                         ["#86b6ef", "#2a78d6", "#104281"], "Long-tail behaviour: AP by class-frequency group", out, "fig_frequency_groups")


def fig_object_size(df, out):
    return _grouped_bars(df, ["APs", "APm", "APl"], ["small (<32²)", "medium", "large (>96²)"],
                         ["#86b6ef", "#2a78d6", "#104281"], "AP by object size (COCO area ranges)", out, "fig_object_size")


def fig_per_class_heatmap(pc, out):
    if pc is None: return None
    plt = _plt()
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("blue_seq", ["#f4f8fd", "#9ec5f4", "#3987e5", "#1c5cab", "#0d366b"])
    models = [c for c in pc.columns if c not in ("group", "train_instances", "test_instances")]
    M = pc[models].to_numpy(float)
    fig, ax = plt.subplots(figsize=(0.75 * len(models) + 4, 0.38 * len(pc) + 1.8))
    im = ax.imshow(M, cmap=cmap, vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(range(len(models))); ax.set_xticklabels(models, rotation=40, ha="right")
    ax.set_yticks(range(len(pc)))
    ax.set_yticklabels([f"{n}  ({int(t)}, {g[0]})" for n, t, g in zip(pc.index, pc["train_instances"], pc["group"])])
    ax.grid(False)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if not np.isnan(M[i, j]):
                ax.text(j, i, f"{M[i, j]:.0f}", ha="center", va="center", fontsize=7,
                        color="white" if M[i, j] > 55 else INK)
    fig.colorbar(im, ax=ax, fraction=0.025, label="test AP@[.5:.95]")
    ax.set_title("Per-class AP (rows: class (train instances, r/c/f group), sorted by frequency)", loc="left", color=INK)
    jc._save(fig, out, "fig_per_class_heatmap"); return fig


def fig_tide(td, df, out):
    if td is None: return None
    plt = _plt()
    errs = [c for c in ["Cls", "Loc", "Both", "Dupe", "Bkg", "Miss"] if c in td.columns]
    fam = dict(zip(df["Model"], df["Family"]))
    order = td.sum(1).sort_values().index
    fig, axes = plt.subplots(1, len(errs), figsize=(2.3 * len(errs) + 2, 0.36 * len(td) + 1.6), sharey=True)
    for ax, e in zip(np.atleast_1d(axes), errs):
        v = td.loc[order, e]
        ax.barh(range(len(v)), v, color=[GROUP_STYLE[fam.get(m, "CNN")]["color"] for m in v.index], height=0.6)
        ax.set_title(e, color=INK); ax.grid(axis="y", visible=False)
        ax.set_yticks(range(len(v))); ax.set_yticklabels(v.index)
        ax.set_xlim(0, max(1, td[errs].to_numpy().max() * 1.1))
    np.atleast_1d(axes)[0].set_xlabel("dAP (AP50 gained if fixed)")
    fig.suptitle("TIDE error decomposition on the test set", x=0.01, ha="left", color=INK)
    fig.tight_layout()
    jc._save(fig, out, "fig_tide"); return fig


def fig_pr_curves(S, df, out):
    """Class-averaged PR curve at IoU 0.5 (COCO accumulate), one panel per detector family."""
    plt = _plt()
    curves = {}
    for f, s in S.items():
        p = os.path.join(s["_dir"], "test", "curves_test.npz")
        if os.path.exists(p):
            P = np.load(p)["pr_precision"]
            if P.ndim == 5:
                pr = P[0, :, :, 0, -1].astype(float); pr[pr < 0] = np.nan
                curves[s["model"]] = np.nanmean(pr, axis=1)
    if not curves: return None
    fam = dict(zip(df["Model"], df["Family"]))
    groups = [g for g in GROUP_STYLE if any(fam.get(m) == g for m in curves)]
    fig, axes = plt.subplots(1, len(groups), figsize=(5 * len(groups), 4.6), sharey=True)
    rec = np.linspace(0, 1, 101)
    for ax, g in zip(np.atleast_1d(axes), groups):
        ms = [m for m in curves if fam.get(m) == g]
        for i, mname in enumerate(ms):
            ax.plot(rec, curves[mname], color=SERIES[i % len(SERIES)], linewidth=2, label=mname)
        ax.set(xlabel="recall", xlim=(0, 1), ylim=(0, 1.02)); ax.set_title(GROUP_STYLE[g]["label"], loc="left", color=INK)
        ax.legend(frameon=False, fontsize=8, loc="lower left")
    np.atleast_1d(axes)[0].set_ylabel("precision (mean over classes, IoU 0.5)")
    jc._save(fig, out, "fig_pr_curves"); return fig


# ------------------------------------------------------------------------------ driver
def compare(results_dirs, out, registry=None, show=False, all_variants=False):
    import pandas as pd
    os.makedirs(out, exist_ok=True)
    registry = registry if registry is not None else load_registry()
    S_all = load_summaries(results_dirs, registry)
    if not S_all:
        print("no summary.json found in", results_dirs); return None
    S, pairs = split_variants(S_all, registry)
    if all_variants:
        S = S_all
    if pairs:
        ab = ablation_table(S_all, pairs)
        ab.round(1).to_csv(os.path.join(out, "table_ablation_tuning.csv"), index=False)
        to_latex_plain(ab, os.path.join(out, "table_ablation_tuning.tex"),
                       ["Model", "Recipe", "Epochs", "Optimiser", "Augmentation", "EMA", "Best_epoch", "val_AP", "AP", "AP50", "AP_rare", "dAP"],
                       "Shared recipe vs tuned recipe for the detection transformers whose shared-recipe run under-performed "
                       "(test AP, \\%; dAP = tuned $-$ shared). The main tables use the tuned runs.", "tab:ablation_tuning")
    rc = recipe_table(S)
    rc.to_csv(os.path.join(out, "table_recipes.csv"), index=False)
    to_latex_plain(rc, os.path.join(out, "table_recipes.tex"), list(rc.columns),
                   "Training recipe per model. Ultralytics and RF-DETR use their framework defaults; torchvision and "
                   "transformers models use train\\_det.py; FP16\\_mode is the half-precision path used for the FP16 latency.",
                   "tab:recipes")
    df = main_table(S, registry)
    df.drop(columns=["_folder"]).round(2).to_csv(os.path.join(out, "table_main.csv"), index=False)
    hb = {c: True for c in ["AP", "AP50", "AP75", "APs", "APm", "APl", "AR100", "AP_rare", "AP_common", "AP_frequent",
                            "AP_organisms", "F1_macro"]}
    hb.update({"Params_M": False, "GFLOPs": False, "Latency_fp32_ms": False, "FPS_fp32": True, "Train_h": False})
    to_latex(df, os.path.join(out, "table_main_accuracy.tex"),
             ["AP", "AP50", "AP75", "APs", "APm", "APl", "AR100", "AP_rare", "AP_common", "AP_frequent", "F1_macro"], hb,
             "Detection accuracy on the J-EDI test set (COCO metrics, \\%). AP\\_rare/common/frequent follow the LVIS "
             "protocol with train-set instance counts (<100 / 100--499 / $\\geq$500).", "tab:accuracy")
    to_latex(df, os.path.join(out, "table_main_efficiency.tex"),
             ["AP", "Params_M", "GFLOPs", "Latency_fp32_ms", "FPS_fp32", "Latency_fp16_ms", "Train_h"], hb,
             "Efficiency: parameters, GFLOPs (480$\\times$640 input), end-to-end latency (pre-processing, forward pass, "
             "post-processing) at batch 1 on an idle A100 (best of 10 rounds of 200 test images) and training time. "
             "FP32 latency is the main speed metric: every model runs eager PyTorch at FP32. "
             "FP16 latency is secondary and not directly comparable across frameworks: torchvision / transformers use "
             "autocast, Ultralytics casts the weights to FP16, and RF-DETR casts the weights and compiles the model "
             "with a TorchScript trace (its built-in inference() path). At batch 1 the GPU is mostly waiting on kernel "
             "launches, so autocast can be slower than FP32.",
             "tab:efficiency")
    pc = per_class_table(S)
    if pc is not None:
        pc.round(1).to_csv(os.path.join(out, "table_per_class_ap.csv"))
    td = tide_table(S)
    if td is not None:
        td.round(2).to_csv(os.path.join(out, "table_tide.csv"))
    figs = [fig_ap_ranking(df, out), fig_accuracy_vs_speed(df, out), fig_accuracy_vs_cost(df, out),
            fig_frequency_groups(df, out), fig_object_size(df, out), fig_per_class_heatmap(pc, out),
            fig_tide(td, df, out), fig_pr_curves(S, df, out)]
    plt = _plt()
    if show:
        plt.show()
    else:
        for f in figs:
            if f is not None: plt.close(f)
    print(f"comparison of {len(S)} models written to {out}" + (f" (tuned variants replace: {', '.join(a for a, _ in pairs)})"
                                                                   if pairs and not all_variants else ""))
    return df, pc, td


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--all-variants", action="store_true", help="keep shared-recipe and tuned runs side by side")
    a = ap.parse_args()
    compare(a.results, a.out, all_variants=a.all_variants)
