"""Review-2 analyses that need no training (reads the stored test predictions of the three seed runs).

  python jedi_review2_analysis.py [--workers 8] [--out ~/Jedi/Result/review2/analysis]

1. Accuracy by survey vehicle (camera platform), parsed from the file-name prefix of every image.
2. Class-agnostic AP (all categories merged, class-agnostic NMS at IoU 0.7) vs. standard AP -> cost of classification.
3. Most frequent between-class confusions (reference run, confusion matrices at the macro-F1 operating point).
4. Qualitative figure: ground truth vs. YOLO26m vs. RF-DETR-M (reference run) on selected test images.
"""
import argparse, contextlib, io, os, re, collections
from multiprocessing import Pool
import numpy as np
import jedi_common as jc

RUNS = ("repro42", "seed43", "seed44")
SEEDS = os.path.expanduser("~/Jedi/Result/seeds")
REF = os.path.expanduser("~/Jedi/Result/models")
GT = os.path.expanduser("~/Jedi/Result/bootstrap/test_gt.json")
MODELS = ["16_FasterRCNN_R50-FPN-v2-tuned", "17_RetinaNet_R50-FPN-v2-tuned", "18_FCOS_R50-FPN-tuned",
          "04_YOLOv8m", "05_YOLOv9m", "06_YOLOv10m", "07_YOLO11m", "08_YOLOv12m", "09_YOLO26m",
          "14_Deformable-DETR_R50-tuned", "10_RT-DETR-L", "15_D-FINE-M-tuned", "13_RF-DETR-M", "23_DEIMv2-M"]
NAMES = {"16_FasterRCNN_R50-FPN-v2-tuned": "Faster R-CNN", "17_RetinaNet_R50-FPN-v2-tuned": "RetinaNet",
         "18_FCOS_R50-FPN-tuned": "FCOS", "04_YOLOv8m": "YOLOv8m", "05_YOLOv9m": "YOLOv9m", "06_YOLOv10m": "YOLOv10m",
         "07_YOLO11m": "YOLO11m", "08_YOLOv12m": "YOLOv12m", "09_YOLO26m": "YOLO26m",
         "14_Deformable-DETR_R50-tuned": "Deformable DETR", "10_RT-DETR-L": "RT-DETR-L", "15_D-FINE-M-tuned": "D-FINE-M",
         "13_RF-DETR-M": "RF-DETR-M", "23_DEIMv2-M": "DEIMv2-M"}
VEHICLE_NAMES = {"HPD": "Hyper-Dolphin", "2K": "Shinkai 2000", "6K": "Shinkai 6500", "KAIKO": "KAIKO",
                 "3K": "Dolphin-3K", "KMROV": "KM-ROV"}


def vehicle(fn):
    return re.match(r"^(\d*[A-Z]+)", fn).group(1)


def coco_stats(gt, dets, img_ids=None):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    with contextlib.redirect_stdout(io.StringIO()):
        G = COCO(); G.dataset = gt; G.createIndex()
        D = G.loadRes(dets) if dets else COCO()
        E = COCOeval(G, D, "bbox")
        if img_ids is not None: E.params.imgIds = sorted(img_ids)
        E.evaluate(); E.accumulate(); E.summarize()
    return E.stats


def agnostic(gt, dets, iou=0.7):
    import torch, torchvision
    g = {**gt, "categories": [{"id": 1, "name": "object"}],
         "annotations": [{**a, "category_id": 1} for a in gt["annotations"]]}
    by = collections.defaultdict(list)
    for d in dets: by[d["image_id"]].append(d)
    out = []
    for iid, ds in by.items():
        b = torch.tensor([d["bbox"] for d in ds], dtype=torch.float32); b[:, 2:] += b[:, :2]
        s = torch.tensor([d["score"] for d in ds])
        keep = torchvision.ops.nms(b, s, iou)[:jc.MAX_DETS]
        out += [{**ds[k], "category_id": 1} for k in keep.tolist()]
    return g, out


def job(args):
    run, m = args
    gt = jc.load_json(GT)
    dets = jc.load_json(os.path.join(SEEDS, run, "models", m, "test", "predictions_test.json"))
    vids = collections.defaultdict(list)
    for im in gt["images"]: vids[vehicle(im["file_name"])].append(im["id"])
    res = {"run": run, "model": m, "AP_all": coco_stats(gt, dets)[0] * 100}
    for v, ids in vids.items():
        s = set(ids)
        res[f"AP_{v}"] = coco_stats(gt, [d for d in dets if d["image_id"] in s], ids)[0] * 100
    ga, da = agnostic(gt, dets)
    st = coco_stats(ga, da)
    res["AP_agn"], res["AP50_agn"] = st[0] * 100, st[1] * 100
    # organisms only, class-agnostic (machine removed from GT and predictions)
    mid = [c["id"] for c in gt["categories"] if c["name"] == "machine"][0]
    go = {**gt, "annotations": [a for a in gt["annotations"] if a["category_id"] != mid]}
    ga2, da2 = agnostic(go, [d for d in dets if d["category_id"] != mid])
    res["AP_agn_org"] = coco_stats(ga2, da2)[0] * 100
    print(run, m, round(res["AP_all"], 1), round(res["AP_agn"], 1), flush=True)
    return res


def dataset_by_vehicle(root, out):
    import pandas as pd
    rows = []
    for split in ("train", "valid", "test"):
        jp, _ = jc.split_paths(root, split); d = jc.load_json(jp)
        nb = collections.Counter(a["image_id"] for a in d["annotations"])
        area = collections.defaultdict(list)
        for a in d["annotations"]: area[a["image_id"]].append(a["bbox"][2] * a["bbox"][3])
        for im in d["images"]:
            rows.append({"split": split, "vehicle": vehicle(im["file_name"]), "boxes": nb[im["id"]],
                         "areas": area[im["id"]], "h": im["height"]})
    df = pd.DataFrame(rows)
    t = df.groupby(["vehicle", "split"]).agg(images=("boxes", "size"), boxes=("boxes", "sum")).unstack("split").fillna(0)
    sm = df[df.split == "test"].groupby("vehicle")["areas"].apply(
        lambda s: np.mean([a < 32 ** 2 for l in s for a in l]) * 100).rename("test_small_pct")
    h270 = df.groupby("vehicle")["h"].apply(lambda s: np.mean(s == 270) * 100).rename("pct_16x9")
    t.columns = [f"{a}_{b}" for a, b in t.columns]
    t = t.join(sm).join(h270)
    t.to_csv(os.path.join(out, "dataset_by_vehicle.csv")); print(t)
    return t


def load_cm(m):
    """confusion_matrix_test.csv: cm[pred, gt] in header order (+ background); returns a labelled DataFrame"""
    import pandas as pd
    path = os.path.join(REF, m, "test", "confusion_matrix_test.csv")
    names = open(path).readline().lstrip("# ").strip().split(",")
    return pd.DataFrame(np.loadtxt(path, delimiter=",", skiprows=1), index=names, columns=names)


def confusions(out):
    import pandas as pd
    rows = []
    for m in MODELS:
        cm = load_cm(m)
        names = [c for c in cm.columns if c != "background"]
        M = cm.loc[names, names].values  # [pred, gt]
        tot_match = M.sum(); off = M.sum() - np.trace(M)
        rows.append({"model": NAMES[m], "matched": int(tot_match), "misclassified": int(off),
                     "misclass_pct": 100 * off / tot_match})
        for i, p in enumerate(names):
            for j, g in enumerate(names):
                if i != j and M[i, j] > 0:
                    rows.append({"model": NAMES[m], "pred": p, "gt": g, "n": int(M[i, j])})
    df = pd.DataFrame(rows)
    summ = df[df.pred.isna()][["model", "matched", "misclassified", "misclass_pct"]]
    pairs = df[df.pred.notna()].copy()
    pairs["pair"] = pairs.apply(lambda r: " / ".join(sorted([r["gt"], r["pred"]])), axis=1)
    top = pairs.groupby("pair").n.sum().sort_values(ascending=False)
    fam = {"YOLO": [NAMES[m] for m in MODELS[3:9]], "RF-DETR-M": ["RF-DETR-M"]}
    tab = pd.DataFrame({k: pairs[pairs.model.isin(v)].groupby("pair").n.sum() / len(v) for k, v in fam.items()}).fillna(0)
    tab["all13"] = pairs.groupby("pair").n.sum() / len(MODELS)
    tab = tab.sort_values("all13", ascending=False)
    summ.to_csv(os.path.join(out, "misclassification_summary.csv"), index=False)
    tab.to_csv(os.path.join(out, "confusion_pairs.csv"))
    print(summ.to_string(index=False)); print(tab.head(15).round(1).to_string())
    return summ, tab


def confusion_figure(out):
    import pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(13, 6.2), constrained_layout=True)
    for ax, m in zip(axs, ["09_YOLO26m", "13_RF-DETR-M"]):
        cm = load_cm(m)
        order = ["machine", "fish", "coral/sea-anemone", "starfish", "crab", "sponge", "sea-cucumber", "shrimp",
                 "jellyfish", "crinoid", "squat-lobster", "squid", "comb-jelly", "octopus", "urchin", "tunicate",
                 "sea-spider", "shark", "ray", "ragworm", "background"]
        M = cm.loc[order, order].values.T.astype(float)  # rows = ground truth, cols = prediction
        R = M / np.maximum(M.sum(1, keepdims=True), 1); R[-1] = 0
        im = ax.imshow(R * 100, cmap="Blues", vmin=0, vmax=100)
        for i in range(len(order) - 1):
            for j in range(len(order)):
                if R[i, j] >= 0.02:
                    ax.text(j, i, f"{100 * R[i, j]:.0f}", ha="center", va="center", fontsize=5.5,
                            color="white" if R[i, j] > 0.5 else "black")
        lab = [o if o != "coral/sea-anemone" else "coral/anemone" for o in order]
        ax.set_xticks(range(len(order))); ax.set_xticklabels(lab, rotation=90, fontsize=7)
        ax.set_yticks(range(len(order) - 1)); ax.set_yticklabels(lab[:-1], fontsize=7)
        ax.set_ylim(len(order) - 1.5, -0.5)
        ax.set_xlabel("Prediction"); ax.set_ylabel("Ground truth"); ax.set_title(NAMES[m], fontsize=10)
    fig.colorbar(im, ax=axs, shrink=0.7, label="% of ground-truth instances")
    fig.savefig(os.path.join(out, "fig_confusion.pdf")); fig.savefig(os.path.join(out, "fig_confusion.png"), dpi=150)


def qualitative(out, root):
    """Pick test images: (a) RF-DETR-M correct where YOLO26m misclassifies, (b) both wrong, (c) small objects."""
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, matplotlib.patches as pa
    from PIL import Image
    gt = jc.load_json(GT); cname = {c["id"]: c["name"] for c in gt["categories"]}
    _, imdir = jc.split_paths(root, "test")
    thr = {m: jc.load_json(os.path.join(REF, m, "valid", "metrics_valid.json"))["best_conf_threshold"]   # selected on validation
           for m in ("09_YOLO26m", "13_RF-DETR-M")}
    P = {m: collections.defaultdict(list) for m in thr}
    for m in thr:
        for d in jc.load_json(os.path.join(REF, m, "test", "predictions_test.json")):
            if d["score"] >= thr[m]: P[m][d["image_id"]].append(d)
    G = collections.defaultdict(list)
    for a in gt["annotations"]: G[a["image_id"]].append(a)
    ims = {i["id"]: i for i in gt["images"]}

    def iou(a, b):
        ax2, ay2, bx2, by2 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
        iw = max(0, min(ax2, bx2) - max(a[0], b[0])); ih = max(0, min(ay2, by2) - max(a[1], b[1]))
        u = a[2] * a[3] + b[2] * b[3] - iw * ih
        return iw * ih / u if u > 0 else 0

    def outcome(m, iid):
        """per GT: 'tp', 'cls' (localised, wrong label) or 'miss'; plus number of unmatched detections"""
        res, used = [], set()
        for g in G[iid]:
            best = max(((iou(g["bbox"], d["bbox"]), k) for k, d in enumerate(P[m][iid])), default=(0, -1))
            if best[0] >= 0.5:
                used.add(best[1]); res.append("tp" if P[m][iid][best[1]]["category_id"] == g["category_id"] else "cls")
            else: res.append("miss")
        return res, len(P[m][iid]) - len(used)

    rng = np.random.default_rng(0); cand = collections.defaultdict(list)
    for iid in G:
        if len(G[iid]) > 4: continue
        y, fy = outcome("09_YOLO26m", iid); r, fr = outcome("13_RF-DETR-M", iid)
        rare = any(cname[g["category_id"]] in ("octopus", "urchin", "tunicate", "sea-spider", "shark", "ray", "ragworm",
                                                "squid", "comb-jelly", "squat-lobster", "crinoid") for g in G[iid])
        small = any(g["bbox"][2] * g["bbox"][3] < 32 ** 2 for g in G[iid])
        if all(x == "tp" for x in r) and fr == 0 and "cls" in y and rare: cand["rf_right"].append(iid)
        if all(x == "tp" for x in r + y) and fr == 0 and fy == 0 and len(G[iid]) >= 2: cand["both_right"].append(iid)
        if "cls" in r and "cls" in y: cand["both_cls"].append(iid)
        if small and "miss" in r and "miss" in y: cand["small_miss"].append(iid)
    pick = []
    for k, n in (("both_right", 2), ("rf_right", 2), ("both_cls", 1), ("small_miss", 1)):
        c = sorted(cand[k]); print(k, len(c))
        pick += [(k, int(i)) for i in rng.choice(c, size=min(n, len(c)), replace=False)]
    cols = [("Ground truth", None), ("YOLO26m", "09_YOLO26m"), ("RF-DETR-M", "13_RF-DETR-M")]
    fig, axs = plt.subplots(len(pick), 3, figsize=(10.5, 2.75 * len(pick)), constrained_layout=True)
    for r, (k, iid) in enumerate(pick):
        img = Image.open(os.path.join(imdir, ims[iid]["file_name"])).convert("RGB")
        for c, (title, m) in enumerate(cols):
            ax = axs[r, c]; ax.imshow(img); ax.set_axis_off()
            if r == 0: ax.set_title(title, fontsize=10)
            boxes = [(g["bbox"], g["category_id"], None) for g in G[iid]] if m is None else \
                    [(d["bbox"], d["category_id"], d["score"]) for d in P[m][iid]]
            for b, cid, s in boxes:
                ok = m is None or any(iou(b, g["bbox"]) >= 0.5 and g["category_id"] == cid for g in G[iid])
                col = "#2ca02c" if m is None or ok else "#d62728"
                ax.add_patch(pa.Rectangle(b[:2], b[2], b[3], fill=False, lw=1.6, ec=col))
                ax.text(b[0], max(b[1] - 2, 8), cname[cid] + ("" if s is None else f" {s:.2f}"), fontsize=6.5,
                        color="white", bbox=dict(fc=col, ec="none", pad=0.6, alpha=0.85), va="bottom")
        axs[r, 0].text(-0.03, 0.5, "abcdefgh"[r], transform=axs[r, 0].transAxes, fontsize=11, fontweight="bold",
                       ha="right", va="center")
    fig.savefig(os.path.join(out, "fig_qualitative.pdf"), dpi=200); fig.savefig(os.path.join(out, "fig_qualitative.png"), dpi=110)
    jc.save_json({"picked": [{"row": "abcdefgh"[i], "type": k, "image_id": iid, "file": ims[iid]["file_name"]}
                             for i, (k, iid) in enumerate(pick)], "thresholds": thr}, os.path.join(out, "qualitative.json"))


def main():
    import pandas as pd
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default=os.path.expanduser("~/Jedi/Result/review2/analysis"))
    ap.add_argument("--skip-eval", action="store_true")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    root = jc.find_dataset_root()
    dataset_by_vehicle(root, a.out)
    confusions(a.out); confusion_figure(a.out); qualitative(a.out, root)
    if a.skip_eval: return
    with Pool(a.workers) as p:
        res = p.map(job, [(r, m) for m in MODELS for r in RUNS])
    df = pd.DataFrame(res); df["name"] = df.model.map(NAMES)
    df.to_csv(os.path.join(a.out, "per_run.csv"), index=False)
    cols = [c for c in df.columns if c.startswith("AP")]
    g = df.groupby("name", sort=False)[cols].agg(["mean", "std"])
    g.to_csv(os.path.join(a.out, "summary.csv"))
    with pd.option_context("display.width", 250, "display.max_columns", 50):
        print(g.round(1))


if __name__ == "__main__":
    main()
