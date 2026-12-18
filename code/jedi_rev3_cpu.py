"""Review-3 analyses on saved predictions (no GPU). Results go to ~/Jedi/Result/rev3/<task>/.

  python jedi_rev3_cpu.py rare threeruns survey coarse curves sahiborder [masked_eval norcal_eval probe_eval]

rare        rare-group sensitivity (cutoffs 50/100/150 training instances; rare without classes < 10 test boxes),
            bootstrap intervals from ~/Jedi/Result/bootstrap/per_class_ap.npz (image level, same method as Table 5)
threeruns   per-class AP (mean, sd, bootstrap interval), TIDE and confusion rates as mean +- sd over the three runs;
            confusion at the macro-F1 threshold selected on the validation split
survey      organism-only AP, occurrence (presence/absence per image and category), counts, empty frames, unmatched
            organism detections, calibration, rare-class recall at a validation-selected precision of 0.9
coarse      AP after merging visually related categories (duplicates inside a merged group removed by NMS, IoU 0.7)
curves      validation AP per epoch (seed-42 run) and convergence summary
sahiborder  SAHI fusion with tile detections that touch an internal tile edge removed
"""
import argparse, io, contextlib, json, os, re, sys
from collections import Counter, defaultdict
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
import pandas as pd
import jedi_common as jc
import jedi_compare as cmp

RUNS = ("repro42", "seed43", "seed44")
SEEDS = os.path.expanduser("~/Jedi/Result/seeds")
OUT = os.path.expanduser("~/Jedi/Result/rev3")
WORK = os.path.expanduser("~/Jedi/work")
REG = None


def names():
    global REG
    REG = REG or cmp.load_registry()
    return {f: REG[f]["name"] if isinstance(REG, dict) and f in REG and "name" in REG[f] else f for f in folders()}


def folders():
    return sorted(d for d in os.listdir(os.path.join(SEEDS, RUNS[0], "models"))
                  if os.path.isfile(os.path.join(SEEDS, RUNS[0], "models", d, "test", "predictions_test.json")))


def short(f):
    m = {m["folder"]: m["name"] for m in jc.load_json(os.path.join(HERE, "models.json"))}
    return m.get(f, f).replace(" (tuned)", "")


def preds(run, f, split="test"):
    return jc.load_json(os.path.join(SEEDS, run, "models", f, split, f"predictions_{split}.json"))


def metrics(run, f, split="test"):
    return jc.load_json(os.path.join(SEEDS, run, "models", f, split, f"metrics_{split}.json"))


def gt(root, split="test"):
    return jc.load_json(jc.sanitized_gt(root, split, os.path.join(WORK, "gt")))


def train_counts(root):
    n = Counter(a["category_id"] for a in jc.load_json(jc.split_paths(root, "train")[0])["annotations"])
    return n


# ------------------------------------------------------------------------------------------------ rare
def task_rare(root, out):
    z = np.load(os.path.expanduser("~/Jedi/Result/bootstrap/per_class_ap.npz"))
    AP = 100 * z["AP"]; fo = list(z["models"]); cids = list(z["cat_ids"]); cn = list(z["cat_names"])
    ntr = train_counts(root); nte = Counter(a["category_id"] for a in gt(root)["annotations"])
    sets = {"rare (<100 train; paper)": [c for c in cids if ntr[c] < 100],
            "rare (<50 train)": [c for c in cids if ntr[c] < 50],
            "rare (<150 train)": [c for c in cids if ntr[c] < 150],
            "rare (<100 train), >=10 test boxes": [c for c in cids if ntr[c] < 100 and nte[c] >= 10],
            "all classes with >=10 test boxes": [c for c in cids if nte[c] >= 10]}
    B, R = AP.shape[0] - 1, AP.shape[1]; pick = np.random.default_rng(1).integers(0, R, size=(B, len(fo), R))
    rows, pairs = [], []
    for sname, cs in sets.items():
        idx = [cids.index(c) for c in cs]
        with np.errstate(all="ignore"), __import__("warnings").catch_warnings():
            __import__("warnings").simplefilter("ignore", RuntimeWarning)
            v = np.nanmean(AP[..., idx], -1)                                     # rep, run, model
        point = v[0].mean(0); tot = np.take_along_axis(v[1:].transpose(0, 2, 1), pick, 2).mean(2)
        tot = tot - (tot.mean(0) - point)
        for i, f in enumerate(fo):
            rows.append(dict(set=sname, classes=", ".join(cn[cids.index(c)] for c in cs), n_classes=len(cs), model=short(f),
                             mean=point[i], sd=v[0, :, i].std(ddof=1), lo=np.percentile(tot[:, i], 2.5), hi=np.percentile(tot[:, i], 97.5)))
        for a, b in (("13_RF-DETR-M", "09_YOLO26m"), ("10_RT-DETR-L", "09_YOLO26m"), ("13_RF-DETR-M", "10_RT-DETR-L"),
                     ("13_RF-DETR-M", "15_D-FINE-M-tuned"), ("23_DEIMv2-M", "13_RF-DETR-M"), ("23_DEIMv2-M", "15_D-FINE-M-tuned"),
                     ("23_DEIMv2-M", "09_YOLO26m")):
            i, j = fo.index(a), fo.index(b); d = tot[:, i] - tot[:, j]
            pairs.append(dict(set=sname, a=short(a), b=short(b), diff=point[i] - point[j], lo=np.percentile(d, 2.5), hi=np.percentile(d, 97.5)))
    pd.DataFrame(rows).round(2).to_csv(os.path.join(out, "rare_sensitivity.csv"), index=False)
    P = pd.DataFrame(pairs).round(2); P.to_csv(os.path.join(out, "rare_sensitivity_pairs.csv"), index=False)
    # per-class AP with intervals (test images + runs), mean over runs
    pc = []
    for k, c in enumerate(cids):
        v = AP[..., k]; point = v[0].mean(0); tot = np.take_along_axis(v[1:].transpose(0, 2, 1), pick, 2).mean(2)
        tot = tot - (np.nanmean(tot, 0) - point)
        for i, f in enumerate(fo):
            pc.append(dict(category=cn[k], train=ntr[c], test=nte[c], model=short(f), AP_mean=point[i], AP_sd=v[0, :, i].std(ddof=1),
                           lo=np.nanpercentile(tot[:, i], 2.5), hi=np.nanpercentile(tot[:, i], 97.5)))
    pd.DataFrame(pc).round(1).to_csv(os.path.join(out, "per_class_ap_ci.csv"), index=False)
    print(P.to_string(index=False))
    print(pd.DataFrame(rows).query("model in ['RF-DETR-M','YOLO26m','RT-DETR-L']")[["set", "n_classes", "model", "mean", "lo", "hi"]].round(1).to_string(index=False))


# ------------------------------------------------------------------------------------------ three runs
def cm_rates(args):
    root, run, f = args
    g = gt(root); cids = [c["id"] for c in jc.categories(root)]; nm = {c["id"]: c["name"] for c in jc.categories(root)}
    thr = metrics(run, f, "valid")["best_conf_threshold"]
    cm = jc.confusion_matrix(g, preds(run, f), cids, thr)           # cm[pred, gt]; last = background
    K = len(cids); matched = cm[:K, :K]; i = {n: cids.index(c) for c, n in nm.items()}
    col = lambda n: matched[:, i[n]].sum() + cm[K, i[n]]
    r = {"run": run, "folder": f, "thr_valid": thr, "misclassified_pct_of_matched": 100 * (matched.sum() - np.trace(matched)) / matched.sum()}
    for a, b in (("shark", "fish"), ("ray", "fish"), ("squat-lobster", "crab"), ("crinoid", "coral/sea-anemone"), ("crinoid", "starfish")):
        r[f"{a}->{b}_pct"] = 100 * matched[i[b], i[a]] / max(col(a), 1)
    return r, cm


def task_threeruns(root, out, workers):
    fo = folders(); cats = jc.categories(root)
    with Pool(workers) as p:
        res = p.map(cm_rates, [(root, r, f) for r in RUNS for f in fo])
    df = pd.DataFrame([r for r, _ in res]); df["model"] = df.folder.map(short)
    df.round(2).to_csv(os.path.join(out, "confusion_rates_per_run.csv"), index=False)
    agg = df.drop(columns=["run", "folder"]).groupby("model").agg(["mean", "std"]).round(1)
    agg.to_csv(os.path.join(out, "confusion_rates_mean_sd.csv"))
    np.savez_compressed(os.path.join(out, "confusion_matrices.npz"), **{f"{r['run']}__{r['folder']}": cm for r, cm in res})
    # TIDE over runs (stored in metrics_test.json of every run)
    t = []
    for r in RUNS:
        for f in fo:
            m = metrics(r, f)["tide"]["main"]; t.append({"run": r, "model": short(f), **m})
    T = pd.DataFrame(t); TA = T.drop(columns="run").groupby("model").agg(["mean", "std"]).round(2)
    T.to_csv(os.path.join(out, "tide_per_run.csv"), index=False); TA.to_csv(os.path.join(out, "tide_mean_sd.csv"))
    # per-class AP mean/sd from the stored per-class tables
    pcs = []
    for r in RUNS:
        for f in fo:
            p = pd.read_csv(os.path.join(SEEDS, r, "models", f, "test", "per_class_metrics_test.csv")); p["run"] = r; p["model"] = short(f); pcs.append(p)
    PC = pd.concat(pcs); PC["AP"] *= 100
    PCA = PC.groupby(["model", "name"]).AP.agg(["mean", "std"]).round(1).reset_index()
    PCA.to_csv(os.path.join(out, "per_class_ap_mean_sd.csv"), index=False)
    fig_heatmap(PCA, cats, root, out)
    print(agg.to_string()); print(TA.to_string())


def fig_heatmap(PCA, cats, root, out):
    plt = cmp._plt()
    ntr = train_counts(root); order_c = [c["name"] for c in sorted(cats, key=lambda c: -ntr[c["id"]])]
    M = PCA.pivot(index="model", columns="name", values="mean")[order_c]
    M = M.loc[M.mean(1).sort_values(ascending=False).index]
    fig, ax = plt.subplots(figsize=(13, 6.2), layout="constrained")
    im = ax.imshow(M.values, cmap="Blues", vmin=0, vmax=80, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M.values[i, j]; ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=7, color="white" if v > 50 else cmp.INK)
    ax.set_xticks(range(M.shape[1])); ax.set_xticklabels(M.columns, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(M.shape[0])); ax.set_yticklabels(M.index, fontsize=8); ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.01, label="test AP (mean of 3 runs)")
    ax.set_title("Per-class AP, mean over three training runs (classes ordered by training frequency)", loc="left", fontsize=10, color=cmp.INK)
    jc._save(fig, out, "fig_per_class_heatmap_3runs")


# ------------------------------------------------------------------------------------------------ survey
def match_classwise(g_by, d_by, iou=0.5):
    """greedy class-wise matching; returns list of (score, tp) and per-image unmatched-detection lists"""
    out = []
    for iid in set(g_by) | set(d_by):
        g = np.array(g_by.get(iid, []), float).reshape(-1, 5); d = np.array(d_by.get(iid, []), float).reshape(-1, 6)
        for c in set(d[:, 4].astype(int)) if len(d) else []:
            gc = g[g[:, 4] == c][:, :4]; dc = d[d[:, 4] == c]; dc = dc[np.argsort(-dc[:, 5])]
            ious = jc._iou_matrix(dc[:, :4], gc); used = np.zeros(len(gc), bool)
            for k in range(len(dc)):
                tp = 0
                if len(gc):
                    cand = np.where(~used, ious[k], -1); j = int(np.argmax(cand))
                    if cand[j] >= iou: used[j] = True; tp = 1
                out.append((iid, c, dc[k, 5], tp))
    return out


def survey_one(args):
    root, run, f = args
    from scipy.stats import spearmanr
    from jedi_leakage import parse
    cats = jc.categories(root); cids = [c["id"] for c in cats]; nm = {c["id"]: c["name"] for c in cats}
    machine = [c for c in cids if nm[c] == "machine"][0]; org = [c for c in cids if c != machine]
    groups, _ = jc.class_frequency_groups(root)
    G = gt(root); P = preds(run, f); Gv = gt(root, "valid"); Pv = preds(run, f, "valid")
    thr = metrics(run, f, "valid")["best_conf_threshold"]
    ims = [i["id"] for i in G["images"]]; fname = {i["id"]: i["file_name"] for i in G["images"]}
    T = defaultdict(Counter); Dt = defaultdict(Counter)
    for a in G["annotations"]: T[a["image_id"]][a["category_id"]] += 1
    for p in P:
        if p["score"] >= thr: Dt[p["image_id"]][p["category_id"]] += 1
    r = {"run": run, "folder": f, "thr_valid": thr, "AP_organisms": 100 * metrics(run, f)["AP_organisms_only"]}
    # occurrence records
    occ = {}
    for c in cids:
        t = np.array([T[i][c] > 0 for i in ims]); d = np.array([Dt[i][c] > 0 for i in ims])
        tp, fp, fn = (t & d).sum(), (~t & d).sum(), (t & ~d).sum()
        P_, R_ = tp / max(tp + fp, 1), tp / max(tp + fn, 1); occ[c] = (P_, R_, 2 * P_ * R_ / max(P_ + R_, 1e-9))
        if nm[c] in ("shark", "ray"):
            lost = (t & ~d & np.array([Dt[i][[k for k in cids if nm[k] == "fish"][0]] > 0 for i in ims])).sum()
            r[f"occ_{nm[c]}_images"] = int(t.sum()); r[f"occ_{nm[c]}_recall"] = 100 * R_; r[f"occ_{nm[c]}_lost_to_fish"] = int(lost)
    for gname in ("rare", "common", "frequent"):
        cs = [c for c in org if groups[c] == gname] if gname != "frequent" else [c for c in cids if groups[c] == "frequent"]
        for k, lab in enumerate(("P", "R", "F1")):
            r[f"occ_{lab}_{gname}"] = 100 * np.mean([occ[c][k] for c in cs])
    r["occ_F1_organisms"] = 100 * np.mean([occ[c][2] for c in org])
    # counts
    tot_t = np.array([sum(T[i][c] for c in org) for i in ims]); tot_d = np.array([sum(Dt[i][c] for c in org) for i in ims])
    r["count_MAE_organisms_per_image"] = float(np.abs(tot_t - tot_d).mean())
    r["count_MAE_per_class_per_image"] = float(np.mean([np.abs(np.array([T[i][c] - Dt[i][c] for i in ims])).mean() for c in org]))
    dive = defaultdict(lambda: [Counter(), Counter()])
    for i in ims:
        dv = parse(fname[i])[0] or fname[i]; dive[dv][0].update(T[i]); dive[dv][1].update(Dt[i])
    rhos = []
    for c in org:
        a = [dive[k][0][c] for k in dive]; b = [dive[k][1][c] for k in dive]
        if sum(a) >= 10: rhos.append(spearmanr(a, b).statistic)
    r["dive_spearman_median"] = float(np.median(rhos)); r["dive_spearman_n_classes"] = len(rhos)
    # empty frames and review workload
    empty = [i for i in ims if sum(T[i].values()) == 0]
    r["empty_frames"] = len(empty); r["empty_frames_with_organism_alert_pct"] = 100 * np.mean([sum(Dt[i][c] for c in org) > 0 for i in empty])
    g_by, d_by = jc._group(G, [p for p in P if p["score"] >= thr])
    m = match_classwise(g_by, d_by)
    r["unmatched_organism_dets_per_image"] = sum(1 for (_, c, _, tp) in m if c != machine and not tp) / len(ims)
    # calibration (all detections with score >= 0.05, class-wise matching at IoU 0.5)
    g_by, d_by = jc._group(G, [p for p in P if p["score"] >= 0.05]); m = np.array([(s, tp) for (_, _, s, tp) in match_classwise(g_by, d_by)])
    bins = np.linspace(0.05, 1, 11); k = np.clip(np.digitize(m[:, 0], bins) - 1, 0, 9); ece = 0
    for b in range(10):
        sel = k == b
        if sel.any(): ece += sel.mean() * abs(m[sel, 0].mean() - m[sel, 1].mean())
    r["ECE_pct"] = 100 * ece
    r["calib_bins"] = json.dumps([[float(m[k == b, 0].mean()), float(m[k == b, 1].mean()), int((k == b).sum())] for b in range(10) if (k == b).any()])
    # rare-class recall at validation-selected precision 0.9 (IoU 0.5)
    gv, dv_ = jc._group(Gv, Pv); mv = match_classwise(gv, dv_); gt_by, dt_by = jc._group(G, P); mt = match_classwise(gt_by, dt_by)
    nv = Counter(a["category_id"] for a in Gv["annotations"]); nt = Counter(a["category_id"] for a in G["annotations"])
    rec, prec, unatt = [], [], 0
    for c in [c for c in org if groups[c] == "rare"]:
        sv = np.array(sorted([(s, tp) for (_, cc, s, tp) in mv if cc == c], key=lambda x: -x[0])).reshape(-1, 2)
        if len(sv) == 0 or nv[c] == 0: unatt += 1; continue
        ctp = np.cumsum(sv[:, 1]); pr = ctp / np.arange(1, len(sv) + 1); ok = np.where(pr >= 0.9)[0]
        if len(ok) == 0: unatt += 1; continue
        th = sv[ok[np.argmax(ctp[ok])], 0]
        st = np.array([(s, tp) for (_, cc, s, tp) in mt if cc == c and s >= th]).reshape(-1, 2)
        rec.append(100 * st[:, 1].sum() / nt[c] if nt[c] else np.nan); prec.append(100 * st[:, 1].mean() if len(st) else np.nan)
    r["rare_recall_at_P90"] = float(np.nanmean(rec)) if rec else np.nan
    r["rare_precision_achieved"] = float(np.nanmean(prec)) if prec else np.nan
    r["rare_classes_P90_unattainable"] = unatt
    return r


def task_survey(root, out, workers):
    with Pool(workers) as p:
        res = p.map(survey_one, [(root, r, f) for r in RUNS for f in folders()])
    df = pd.DataFrame(res); df["model"] = df.folder.map(short); df.to_csv(os.path.join(out, "survey_per_run.csv"), index=False)
    num = df.drop(columns=["run", "folder", "calib_bins"]).groupby("model").agg(["mean", "std"]).round(2)
    num.to_csv(os.path.join(out, "survey_mean_sd.csv"))
    cols = ["AP_organisms", "occ_F1_organisms", "occ_R_rare", "occ_P_rare", "occ_shark_recall", "occ_ray_recall", "count_MAE_organisms_per_image",
            "dive_spearman_median", "empty_frames_with_organism_alert_pct", "unmatched_organism_dets_per_image", "ECE_pct", "rare_recall_at_P90",
            "rare_precision_achieved", "rare_classes_P90_unattainable"]
    print(df.groupby("model")[cols].mean().round(2).sort_values("AP_organisms", ascending=False).to_string())


# ------------------------------------------------------------------------------------------------ coarse
COARSE = [("fish", "shark", "ray"), ("crab", "squat-lobster", "shrimp"), ("starfish", "crinoid", "urchin", "sea-cucumber"),
          ("coral/sea-anemone", "jellyfish")]


def coarse_one(args):
    root, run, f = args
    import torch, torchvision
    cats = jc.categories(root); nm = {c["id"]: c["name"] for c in cats}; byname = {v: k for k, v in nm.items()}
    gmap = {c["id"]: c["id"] for c in cats}
    for grp in COARSE:
        for n in grp: gmap[byname[n]] = byname[grp[0]]
    G = gt(root); G2 = dict(G); G2["annotations"] = [dict(a, category_id=gmap[a["category_id"]]) for a in G["annotations"]]
    keep = sorted(set(gmap.values())); G2["categories"] = [c for c in G["categories"] if c["id"] in keep]
    by = defaultdict(list)
    for p in preds(run, f): by[p["image_id"]].append(p)
    P2 = []
    for iid, ps in by.items():
        b = torch.tensor([[p["bbox"][0], p["bbox"][1], p["bbox"][0] + p["bbox"][2], p["bbox"][1] + p["bbox"][3]] for p in ps], dtype=torch.float64)
        s = torch.tensor([p["score"] for p in ps], dtype=torch.float64); c = torch.tensor([gmap[p["category_id"]] for p in ps])
        k = torchvision.ops.batched_nms(b, s, c, 0.7).numpy()
        P2 += [dict(ps[j], category_id=int(c[j])) for j in k]
    path = os.path.join(OUT, "coarse", f"gt_coarse_{run}_{f}.json")
    if not os.path.exists(path): jc.save_json(G2, path)
    st, E = jc.coco_eval(path, jc.clean_predictions(P2), quiet=True)
    rows = jc.per_class_from_eval(E, G2["categories"])
    merged = [byname[g[0]] for g in COARSE]
    return {"run": run, "folder": f, "AP_coarse": 100 * st["AP"], "AP50_coarse": 100 * st["AP50"],
            "AP_merged_groups": 100 * np.mean([r["AP"] for r in rows if r["category_id"] in merged]),
            **{f"AP_{'+'.join(g)}": 100 * [r["AP"] for r in rows if r["category_id"] == byname[g[0]]][0] for g in COARSE},
            "AP_fine": 100 * metrics(run, f)["AP"]}


def task_coarse(root, out, workers):
    with Pool(workers) as p:
        res = p.map(coarse_one, [(root, r, f) for r in RUNS for f in folders()])
    df = pd.DataFrame(res); df["model"] = df.folder.map(short); df.to_csv(os.path.join(out, "coarse_per_run.csv"), index=False)
    a = df.drop(columns=["run", "folder"]).groupby("model").agg(["mean", "std"]).round(1); a.to_csv(os.path.join(out, "coarse_mean_sd.csv"))
    print(df.drop(columns=["run", "folder"]).groupby("model").mean().round(1).sort_values("AP_coarse", ascending=False).to_string())


# ------------------------------------------------------------------------------------------------ curves
VALCOL = ["metrics/mAP50-95(B)", "val/ema_mAP_50_95", "val_AP"]


def task_curves(root, out):
    plt = cmp._plt(); rows = []
    fig, ax = plt.subplots(figsize=(9, 5.5), layout="constrained")
    for f in folders():
        df = pd.read_csv(os.path.join(SEEDS, "repro42", "models", f, "train_log.csv"))
        col = next(c for c in VALCOL if c in df.columns); v = df[col].dropna().to_numpy(float); v = v * (100 if v.max() <= 1 else 1)
        if f == "13_RF-DETR-M" and "val/mAP_50_95" in df.columns:
            v = np.maximum(v, df["val/mAP_50_95"].dropna().to_numpy(float)[:len(v)] * (100 if df["val/mAP_50_95"].max() <= 1 else 1))
        n = len(v); e = np.arange(1, n + 1); best = int(np.argmax(v)) + 1; tail = max(2, int(round(0.1 * n)))
        rows.append(dict(model=short(f), epochs=n, best_epoch=best, best_val_AP=v.max(), final_val_AP=v[-1],
                         gain_last10pct=v[-1] - v[-tail - 1], gain_last10pct_of_max=v[-tail:].max() - v[:-tail].max()))
        fam = cmp.model_group(f, cmp.load_registry())
        ax.plot(e / n, v, lw=1.2, color=cmp.GROUP_STYLE[fam]["color"], alpha=0.85)
        ax.annotate(short(f), (1, v[-1]), xytext=(4, 0), textcoords="offset points", fontsize=6.5, va="center", color=cmp.INK)
    ax.set(xlabel="fraction of the training schedule", ylabel="validation AP (%)", xlim=(0, 1.25))
    ax.set_title("Validation AP during training (seed-42 run)", loc="left", color=cmp.INK)
    jc._save(fig, out, "fig_learning_curves")
    R = pd.DataFrame(rows).round(2); R.to_csv(os.path.join(out, "convergence.csv"), index=False); print(R.to_string(index=False))


# ------------------------------------------------------------------------------------------------ sahi
def sahi_border_one(args):
    folder, how, root, tol = args
    import pickle, jedi_sahi as js
    raw = pickle.load(open(os.path.join(os.path.expanduser("~/Jedi/Result/sahi/raw"), f"{folder}_test.pkl"), "rb"))
    ims = {i["id"]: i for i in jc.load_json(jc.split_paths(root, "test")[0])["images"]}; P = []; n_drop = n_tile = 0
    for iid, rec in raw.items():
        W, H = ims[iid]["width"], ims[iid]["height"]
        xs = {b[0] for b in js.tiles(W, H, 2)} | {b[2] for b in js.tiles(W, H, 2)}; ys = {b[1] for b in js.tiles(W, H, 2)} | {b[3] for b in js.tiles(W, H, 2)}
        xs = np.array([x for x in xs if 0 < x < W]); ys = np.array([y for y in ys if 0 < y < H])
        t = rec["t2"]
        if how.endswith("small"):
            t = t[(t[:, 2] - t[:, 0]) * (t[:, 3] - t[:, 1]) < 1024]
        touch = np.zeros(len(t), bool)
        for k in (0, 2):
            touch |= (np.abs(t[:, k][:, None] - xs[None]) <= tol).any(1) if len(xs) else False
        for k in (1, 3):
            touch |= (np.abs(t[:, k][:, None] - ys[None]) <= tol).any(1) if len(ys) else False
        n_tile += len(t); n_drop += touch.sum()
        dets = js.merge(np.concatenate([rec["full"], t[~touch]]), "nms")
        P += jc.xyxy_to_coco(iid, dets[:, :4], dets[:, 4], dets[:, 5].astype(int))
    st, _ = jc.coco_eval(jc.sanitized_gt(root, "test", os.path.join(WORK, "gt")), jc.clean_predictions(P), quiet=True)
    return {"folder": folder, "variant": f"full+2x2 {how} border-aware (tol {tol}px)", "AP": 100 * st["AP"], "APs": 100 * st["APs"],
            "ARs": 100 * st["ARs"], "tile_dets_dropped_pct": 100 * n_drop / max(n_tile, 1)}


def task_sahiborder(root, out, workers):
    jobs = [(f, how, root, tol) for f in ("09_YOLO26m", "10_RT-DETR-L", "15_D-FINE-M-tuned", "13_RF-DETR-M", "23_DEIMv2-M") for how in ("nms", "nms small") for tol in (3,)]
    with Pool(min(workers, len(jobs))) as p:
        res = p.map(sahi_border_one, jobs)
    df = pd.DataFrame(res); base = pd.read_csv(os.path.expanduser("~/Jedi/Result/sahi/sahi_results.csv")).query("split == 'test'")
    df = pd.concat([base[base.variant.isin(["full", "full+2x2 nms", "full+2x2<32 nms"])][["folder", "variant", "AP", "APs", "ARs"]], df])
    df["model"] = df.folder.map(short); df.round(2).to_csv(os.path.join(out, "sahi_border.csv"), index=False)
    print(df.sort_values(["model", "variant"]).round(1).to_string(index=False))


# -------------------------------------------------------------------------------- GPU-result evaluation
def masked_one(args):
    root, run, f, gtp_all, gtp_clear = args
    r = {"run": run, "folder": f}
    for v in ("orig", "masked"):
        P = jc.load_json(os.path.join(OUT, "masked", f"{run}_{f}_{v}.json"))
        for tag, g in (("all", gtp_all), ("clear", gtp_clear)):
            st, E = jc.coco_eval(g, P, quiet=True); r[f"AP_{v}_{tag}"] = 100 * st["AP"]
    return r


def task_masked_eval(root, out, workers):
    G = gt(root); hits = jc.load_json(os.path.expanduser("~/Jedi/work_rev3/masked/gt_box_touches_mask.json"))
    Gc = dict(G); Gc["annotations"] = [dict(a, iscrowd=1, ignore=1) if hits.get(str(a["id"]), 0) else a for a in G["annotations"]]
    pc = os.path.join(out, "gt_test_ignore_masked_boxes.json"); jc.save_json(Gc, pc)
    pa = jc.sanitized_gt(root, "test", os.path.join(WORK, "gt"))
    jobs = [(root, r, f, pa, pc) for r in ("repro42", "seed43", "seed44") for f in ("09_YOLO26m", "10_RT-DETR-L", "15_D-FINE-M-tuned", "13_RF-DETR-M", "23_DEIMv2-M")
            if os.path.exists(os.path.join(OUT, "masked", f"{r}_{f}_masked.json"))]
    with Pool(min(workers, len(jobs))) as p:
        res = p.map(masked_one, jobs)
    df = pd.DataFrame(res); df["model"] = df.folder.map(short)
    df["d_all"] = df.AP_masked_all - df.AP_orig_all; df["d_clear"] = df.AP_masked_clear - df.AP_orig_clear
    df.round(2).to_csv(os.path.join(out, "masked_per_run.csv"), index=False)
    a = df.drop(columns=["run", "folder"]).groupby("model").agg(["mean", "std"]).round(2); a.to_csv(os.path.join(out, "masked_mean_sd.csv"))
    print(a.to_string()); print("ignored GT boxes (touch mask):", sum(hits.values()), "of", len(hits))


def norcal_one(args):
    root, run, f, g, split = args
    p = os.path.join(OUT, "norcal", f"{run}_{f}_{split}_g{g:.2f}.json")
    if not os.path.exists(p): return None
    P = jc.load_json(p); gp = jc.sanitized_gt(root, split, os.path.join(WORK, "gt")); st, E = jc.coco_eval(gp, P, quiet=True)
    groups, _ = jc.class_frequency_groups(root); rows = jc.per_class_from_eval(E, jc.categories(root))
    r = {"run": run, "folder": f, "gamma": g, "split": split, "AP": 100 * st["AP"],
         **{f"AP_{k}": 100 * np.nanmean([x["AP"] for x in rows if groups[x["category_id"]] == k]) for k in ("rare", "common", "frequent")}}
    if split == "test":
        # operating point re-selected on validation for this gamma (rescaling shifts all scores)
        cids = [c["id"] for c in jc.categories(root)]; nm = {c["id"]: c["name"] for c in jc.categories(root)}; i = {n: cids.index(c) for c, n in nm.items()}
        ok = set(cids); P = [x for x in P if x["category_id"] in ok]
        Pv = [x for x in jc.load_json(p.replace("_test_", "_valid_")) if x["category_id"] in ok]; thr = macro_f1_threshold(gt(root, "valid"), Pv, cids)
        r["thr_valid"] = thr; r["macroF1_test"] = macro_f1_at(gt(root), P, cids, thr)
        cm = jc.confusion_matrix(gt(root), P, cids, thr)
        for a in ("shark", "ray"):
            r[f"{a}->fish_pct"] = 100 * cm[i["fish"], i[a]] / max(cm[:, i[a]].sum(), 1)
            r[f"{a}_recall_pct"] = 100 * cm[i[a], i[a]] / max(cm[:, i[a]].sum(), 1)
    return r


def _macro_curve(G, P, cids, grid):
    g_by, d_by = jc._group(G, P); m = match_classwise(g_by, d_by); n = Counter(a["category_id"] for a in G["annotations"])
    Pm, Rm = [], []
    for c in cids:
        if not n[c]: continue
        s = np.array([x[2] for x in m if x[1] == c]); tp = np.array([x[3] for x in m if x[1] == c])
        sel = s[None, :] >= grid[:, None] if len(s) else np.zeros((len(grid), 0), bool)
        ntp = (sel * tp[None, :]).sum(1) if len(s) else np.zeros(len(grid)); nd = sel.sum(1)
        Pm.append(np.where(nd > 0, ntp / np.maximum(nd, 1), 1.0)); Rm.append(ntp / n[c])
    mP, mR = np.mean(Pm, 0), np.mean(Rm, 0); return 2 * mP * mR / (mP + mR + 1e-9)


def macro_f1_threshold(G, P, cids):
    s = np.array([p["score"] for p in P]); grid = np.unique(np.quantile(s, np.linspace(0, 1, 300)))
    return float(grid[int(np.argmax(_macro_curve(G, P, cids, grid)))])


def macro_f1_at(G, P, cids, thr):
    return float(100 * _macro_curve(G, P, cids, np.array([thr]))[0])


def task_norcal_eval(root, out, workers):
    gam = (0.0, 0.25, 0.5, 0.75, 1.0)
    jobs = [(root, r, f, g, s) for r in RUNS for f in ("09_YOLO26m", "15_D-FINE-M-tuned", "13_RF-DETR-M", "23_DEIMv2-M") for g in gam for s in ("valid", "test")]
    with Pool(workers) as p:
        res = [r for r in p.map(norcal_one, jobs) if r]
    df = pd.DataFrame(res); df["model"] = df.folder.map(short); df.round(2).to_csv(os.path.join(out, "norcal_all.csv"), index=False)
    v = df[df.split == "valid"].groupby(["model", "gamma"]).AP.mean().reset_index()
    best = v.loc[v.groupby("model").AP.idxmax()].set_index("model").gamma
    t = df[df.split == "test"].copy(); t["chosen"] = [g == best[m] for m, g in zip(t.model, t.gamma)]
    sel = t[(t.gamma == 0) | t.chosen].drop(columns=["run", "folder", "split", "chosen"]).groupby(["model", "gamma"]).agg(["mean", "std"])
    sel.round(2).to_csv(os.path.join(out, "norcal_summary.csv")); print("gamma chosen on validation:", best.to_dict()); print(sel.round(1).to_string())


def task_probe_eval(root, out):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import balanced_accuracy_score, recall_score
    feats = jc.load_json(os.path.join(OUT, "probe", "features.json")); groups, _ = jc.class_frequency_groups(root)
    nm = {c["id"]: c["name"] for c in jc.categories(root)}; fish = [c for c in nm if nm[c] == "fish"][0]; rows = []
    for name, p in feats.items():
        z = np.load(p); sc = StandardScaler().fit(z["train_X"])
        clf = LogisticRegression(max_iter=3000, class_weight="balanced", C=0.5).fit(sc.transform(z["train_X"]), z["train_y"])
        yp = clf.predict(sc.transform(z["test_X"])); y = z["test_y"]; labels = sorted(set(y))
        rec = dict(zip(labels, recall_score(y, yp, labels=labels, average=None)))
        r = {"backbone": name, "dim": z["train_X"].shape[1], "balanced_acc": 100 * balanced_accuracy_score(y, yp)}
        for g in ("rare", "common", "frequent"):
            r[f"recall_{g}"] = 100 * np.mean([rec[c] for c in labels if groups[c] == g])
        for a in ("shark", "ray"):
            c = [k for k in nm if nm[k] == a][0]; r[f"{a}->fish_pct"] = 100 * np.mean(yp[y == c] == fish)
        rows.append(r)
    df = pd.DataFrame(rows).round(1); df.to_csv(os.path.join(out, "probe.csv"), index=False); print(df.to_string(index=False))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("tasks", nargs="+"); ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args(); jc.WORK = WORK; root = jc.find_dataset_root()
    for t in a.tasks:
        out = os.path.join(OUT, t.replace("_eval", "")); os.makedirs(out, exist_ok=True)
        print(f"\n===== {t}", flush=True)
        if t == "rare": task_rare(root, out)
        elif t == "threeruns": task_threeruns(root, out, a.workers)
        elif t == "survey": task_survey(root, out, a.workers)
        elif t == "coarse": task_coarse(root, out, a.workers)
        elif t == "curves": task_curves(root, out)
        elif t == "sahiborder": task_sahiborder(root, out, a.workers)
        elif t == "masked_eval": task_masked_eval(root, out, a.workers)
        elif t == "norcal_eval": task_norcal_eval(root, out, a.workers)
        elif t == "probe_eval": task_probe_eval(root, out)


if __name__ == "__main__":
    main()
