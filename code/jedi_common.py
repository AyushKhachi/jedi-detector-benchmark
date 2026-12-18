"""
jedi_common.py - shared utilities for the J-EDI Organism Detection benchmark.

Every model notebook embeds this exact file so that all models are evaluated with
identical code:
  * dataset discovery on Kaggle + format conversion (COCO -> YOLO / RF-DETR layout)
  * unified COCO evaluation (pycocotools) + per-class / per-frequency-group AP
  * matching-based P / R / F1 curves, confusion matrix, PR curves, TIDE error analysis
  * efficiency measurement (params, GFLOPs, latency, FPS, memory)
  * qualitative prediction grids, training curves, summary JSON and results ZIP

Prediction format expected by the evaluator (standard COCO results format):
  [{"image_id": int, "category_id": int (original JEDI id 1..20),
    "bbox": [x, y, w, h] in original image pixels, "score": float}, ...]
"""
import os, io, json, glob, time, math, random, shutil, platform, contextlib, subprocess, sys
from collections import defaultdict, Counter
import numpy as np

SPLIT_DIRS = {"train": "coco_train_data", "valid": "coco_valid_data", "test": "coco_test_data"}
SEED = int(os.environ.get("JEDI_SEED") or 42)      # JEDI_SEED: other seeds for the seed-variance runs
WORK = os.environ.get("JEDI_WORK") or ("/kaggle/working" if os.path.isdir("/kaggle/working") else os.getcwd())
SCORE_THR_EVAL = 0.001      # keep almost everything for mAP computation
MAX_DETS = 100              # COCO standard max detections per image
IOU_MATCH = 0.5             # IoU used for P/R/F1 and confusion matrix
FREQ_BINS = (100, 500)      # train instances: rare < 100 <= common < 500 <= frequent
QUAL_N = 12                 # images in qualitative grid (same images for every model)


# ----------------------------------------------------------------------------- setup
def seed_everything(seed=SEED):
    random.seed(seed); np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def limit_gpu_memory():
    """Cap this process's GPU memory when JEDI_GPU_MEM_GB is set (shared GPUs, e.g. the RU cluster).
    No-op on Kaggle / when unset."""
    gb = float(os.environ.get("JEDI_GPU_MEM_GB", 0) or 0)
    if gb <= 0:
        return
    import torch
    if torch.cuda.is_available():
        total = torch.cuda.get_device_properties(0).total_memory / 2 ** 30
        torch.cuda.set_per_process_memory_fraction(min(1.0, gb / total), 0)
        print(f"GPU memory capped at {gb:.0f} GB of {total:.0f} GB", flush=True)


def gpu_load_snapshot():
    """Utilisation / memory of the visible GPU(s) from nvidia-smi (other users' load biases latency)."""
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used,memory.total",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30).stdout
        vis = os.environ.get("CUDA_VISIBLE_DEVICES")
        rows = [dict(zip(("index", "util_pct", "mem_used_MB", "mem_total_MB"), map(int, l.split(","))))
                for l in q.strip().splitlines() if l.strip()]
        if vis:
            keep = {int(v) for v in vis.split(",") if v.strip().isdigit()}
            rows = [r for r in rows if r["index"] in keep] or rows
        return rows
    except Exception as e:
        return [{"error": repr(e)}]


def find_dataset_root(search_roots=("/kaggle/input", WORK, ".", "..")):
    """Return the folder that contains coco_train_data / coco_valid_data / coco_test_data.
    Set the environment variable JEDI_DATA_ROOT to search a custom location first (e.g. outside Kaggle)."""
    if os.environ.get("JEDI_DATA_ROOT"):
        if not os.path.isdir(os.environ["JEDI_DATA_ROOT"]):     # fail loudly instead of silently searching elsewhere
            raise FileNotFoundError(f"JEDI_DATA_ROOT={os.environ['JEDI_DATA_ROOT']} does not exist")
        search_roots = (os.environ["JEDI_DATA_ROOT"],)
    for r in search_roots:
        if not os.path.isdir(r):
            continue
        hits = glob.glob(os.path.join(r, "**", SPLIT_DIRS["train"], "coco.json"), recursive=True)
        if hits:
            root = os.path.dirname(os.path.dirname(sorted(hits, key=len)[0]))
            for s in SPLIT_DIRS.values():
                assert os.path.isfile(os.path.join(root, s, "coco.json")), f"missing {s}/coco.json in {root}"
            return root
    raise FileNotFoundError("Could not find 'coco_train_data/coco.json'. Attach the J-EDI dataset "
                            "to the notebook (Add Input) - see the first markdown cell.")


def split_paths(root, split):
    d = os.path.join(root, SPLIT_DIRS[split])
    return os.path.join(d, "coco.json"), os.path.join(d, "images")


def load_json(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def save_json(obj, p):
    os.makedirs(os.path.dirname(os.path.abspath(p)), exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, default=_json_default)


def _json_default(o):
    if isinstance(o, (np.integer,)): return int(o)
    if isinstance(o, (np.floating,)): return float(o)
    if isinstance(o, np.ndarray): return o.tolist()
    return str(o)


def sanitized_gt(root, split, out_dir=None):
    """Write a pycocotools-safe copy of the GT json (int iscrowd, float area) and return its path."""
    out_dir = out_dir or os.path.join(WORK, "gt")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, f"{split}_gt.json")
    if not os.path.exists(out):
        d = load_json(split_paths(root, split)[0])
        for a in d["annotations"]:
            a["iscrowd"] = int(a.get("iscrowd", 0))
            a["area"] = float(a["bbox"][2] * a["bbox"][3])
            a["bbox"] = [float(v) for v in a["bbox"]]
        d.setdefault("info", {}); d.setdefault("licenses", [])
        save_json(d, out)
    return out


def categories(root):
    cats = sorted(load_json(split_paths(root, "train")[0])["categories"], key=lambda c: c["id"])
    return cats


def class_frequency_groups(root):
    """LVIS-style rare / common / frequent grouping based on TRAIN instance counts."""
    d = load_json(split_paths(root, "train")[0])
    cnt = Counter(a["category_id"] for a in d["annotations"])
    groups = {}
    for c in d["categories"]:
        n = cnt.get(c["id"], 0)
        groups[c["id"]] = "rare" if n < FREQ_BINS[0] else ("common" if n < FREQ_BINS[1] else "frequent")
    return groups, dict(cnt)


def system_info():
    info = {"python": sys.version.split()[0], "platform": platform.platform()}
    try:
        import torch
        info.update(torch=torch.__version__, cuda=torch.version.cuda,
                    gpus=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
    except Exception:
        pass
    for pkg in ("torchvision", "ultralytics", "transformers", "rfdetr", "pycocotools", "numpy"):
        try:
            info[pkg] = __import__(pkg).__version__
        except Exception:
            pass
    return info


def dataset_summary(root):
    rows = []
    for s in SPLIT_DIRS:
        d = load_json(split_paths(root, s)[0])
        rows.append(dict(split=s, images=len(d["images"]), boxes=len(d["annotations"]),
                         images_with_boxes=len({a["image_id"] for a in d["annotations"]})))
    return rows


# ------------------------------------------------------------------ format converters
def _link(src, dst):
    if os.path.lexists(dst):
        return
    try:
        os.symlink(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def coco_to_yolo(root, out_dir=None):
    """Create an Ultralytics dataset (symlinked images + YOLO txt labels). Returns data.yaml path
    and the yolo_index -> coco category_id list."""
    out_dir = out_dir or os.path.join(WORK, "yolo_data")
    cats = categories(root)
    cat_ids = [c["id"] for c in cats]
    idx = {cid: i for i, cid in enumerate(cat_ids)}
    for s in SPLIT_DIRS:
        jp, imdir = split_paths(root, s)
        d = load_json(jp)
        anns = defaultdict(list)
        for a in d["annotations"]:
            anns[a["image_id"]].append(a)
        os.makedirs(os.path.join(out_dir, "images", s), exist_ok=True)
        os.makedirs(os.path.join(out_dir, "labels", s), exist_ok=True)
        for im in d["images"]:
            W, H = im["width"], im["height"]
            _link(os.path.join(imdir, im["file_name"]), os.path.join(out_dir, "images", s, im["file_name"]))
            lines = []
            for a in anns[im["id"]]:
                x, y, w, h = a["bbox"]
                x1, y1 = max(0.0, x), max(0.0, y)
                x2, y2 = min(float(W), x + w), min(float(H), y + h)
                if x2 - x1 < 1 or y2 - y1 < 1:
                    continue
                lines.append(f"{idx[a['category_id']]} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} "
                             f"{(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}")
            stem = os.path.splitext(im["file_name"])[0]
            with open(os.path.join(out_dir, "labels", s, stem + ".txt"), "w") as f:
                f.write("\n".join(lines))
    yaml_path = os.path.join(out_dir, "data.yaml")
    with open(yaml_path, "w") as f:
        f.write(f"path: {out_dir}\ntrain: images/train\nval: images/valid\ntest: images/test\nnames:\n")
        for i, c in enumerate(cats):
            f.write(f"  {i}: '{c['name']}'\n")
    return yaml_path, cat_ids


def coco_to_roboflow_layout(root, out_dir=None):
    """RF-DETR layout: <out>/{train,valid,test}/_annotations.coco.json. Images are linked both
    next to the json and inside images/ so either path convention resolves."""
    out_dir = out_dir or os.path.join(WORK, "rf_data")
    for s in SPLIT_DIRS:
        jp, imdir = split_paths(root, s)
        d = os.path.join(out_dir, s)
        os.makedirs(os.path.join(d, "images"), exist_ok=True)
        js = load_json(jp)
        for a in js["annotations"]:
            a["iscrowd"] = int(a.get("iscrowd", 0)); a["area"] = float(a["bbox"][2] * a["bbox"][3])
        save_json(js, os.path.join(d, "_annotations.coco.json"))
        for im in js["images"]:
            src = os.path.join(imdir, im["file_name"])
            _link(src, os.path.join(d, im["file_name"]))
            _link(src, os.path.join(d, "images", im["file_name"]))
    return out_dir


# --------------------------------------------------------------------- predictions io
def clean_predictions(preds, max_dets=MAX_DETS, score_thr=SCORE_THR_EVAL):
    """Filter by score, keep top-k per image, cast to python types."""
    by_img = defaultdict(list)
    for p in preds:
        if p["score"] >= score_thr and p["bbox"][2] > 0 and p["bbox"][3] > 0:
            by_img[int(p["image_id"])].append(p)
    out = []
    for iid, ps in by_img.items():
        ps.sort(key=lambda p: -p["score"])
        for p in ps[:max_dets]:
            out.append({"image_id": iid, "category_id": int(p["category_id"]),
                        "bbox": [round(float(v), 2) for v in p["bbox"]], "score": round(float(p["score"]), 5)})
    return out


def ultralytics_json_to_coco(pred_json, root, split, yolo_cat_ids):
    """Convert Ultralytics `val(save_json=True)` output (image_id = file stem, category_id = class index + 1)
    to J-EDI image ids / category ids. Ultralytics' validation uses multi-label NMS (a box may carry several
    class hypotheses), which is the standard COCO protocol; `predict()` keeps only the top class per box."""
    d = load_json(split_paths(root, split)[0])
    stem2id = {os.path.splitext(i["file_name"])[0]: i["id"] for i in d["images"]}
    out = []
    for p in load_json(pred_json):
        stem = os.path.splitext(os.path.basename(str(p.get("file_name", p["image_id"]))))[0]
        out.append({"image_id": stem2id[stem], "category_id": int(yolo_cat_ids[int(p["category_id"]) - 1]),
                    "bbox": [float(v) for v in p["bbox"]], "score": float(p["score"])})
    return out


def xyxy_to_coco(image_id, boxes_xyxy, scores, cat_ids):
    out = []
    for (x1, y1, x2, y2), s, c in zip(np.asarray(boxes_xyxy, dtype=float), np.asarray(scores, dtype=float),
                                      np.asarray(cat_ids)):
        out.append({"image_id": int(image_id), "category_id": int(c),
                    "bbox": [x1, y1, x2 - x1, y2 - y1], "score": float(s)})
    return out


# ---------------------------------------------------------------------- COCO metrics
COCO_STAT_NAMES = ["AP", "AP50", "AP75", "APs", "APm", "APl", "AR1", "AR10", "AR100", "ARs", "ARm", "ARl"]


def coco_eval(gt_path, preds, quiet=False):
    """Run pycocotools bbox evaluation. Returns (stats_dict, COCOeval object)."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO(gt_path)
    if len(preds) == 0:
        return {k: 0.0 for k in COCO_STAT_NAMES}, None
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        dt = gt.loadRes(preds)
        E = COCOeval(gt, dt, "bbox")
        E.params.maxDets = [1, 10, MAX_DETS]
        E.evaluate(); E.accumulate(); E.summarize()
    if not quiet:
        print(buf.getvalue().split("Accumulating")[-1].split("DONE")[-1])
    stats = {k: float(v) for k, v in zip(COCO_STAT_NAMES, E.stats)}
    return stats, E


def per_class_from_eval(E, cats):
    """Per-class AP, AP50, AP75, APs/m/l and AR100 from a COCOeval object."""
    P = E.eval["precision"]   # [T, R, K, A, M]
    Rc = E.eval["recall"]     # [T, K, A, M]
    cat_ids = E.params.catIds
    name = {c["id"]: c["name"] for c in cats}

    def _ap(p):
        p = p[p > -1]
        return float(np.mean(p)) if p.size else float("nan")

    rows = []
    for k, cid in enumerate(cat_ids):
        r = Rc[:, k, 0, -1]; r = r[r > -1]
        rows.append({"category_id": cid, "name": name[cid],
                     "AP": _ap(P[:, :, k, 0, -1]), "AP50": _ap(P[0, :, k, 0, -1]),
                     "AP75": _ap(P[5, :, k, 0, -1]), "APs": _ap(P[:, :, k, 1, -1]),
                     "APm": _ap(P[:, :, k, 2, -1]), "APl": _ap(P[:, :, k, 3, -1]),
                     "AR100": float(np.mean(r)) if r.size else float("nan")})
    return rows


# ------------------------------------------------- matching-based P/R/F1 + confusion
def _iou_matrix(a, b):
    """a: [N,4] xyxy, b: [M,4] xyxy -> [N,M]"""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    tl = np.maximum(a[:, None, :2], b[None, :, :2]); br = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(br - tl, 0, None).prod(-1)
    aa = (a[:, 2:] - a[:, :2]).prod(-1); ab = (b[:, 2:] - b[:, :2]).prod(-1)
    return inter / (aa[:, None] + ab[None, :] - inter + 1e-9)


def _group(gt_json, preds):
    gts = defaultdict(list); dts = defaultdict(list)
    for a in gt_json["annotations"]:
        x, y, w, h = a["bbox"]; gts[a["image_id"]].append((x, y, x + w, y + h, a["category_id"]))
    for p in preds:
        x, y, w, h = p["bbox"]; dts[p["image_id"]].append((x, y, x + w, y + h, p["category_id"], p["score"]))
    return gts, dts


def pr_f1_curves(gt_json, preds, cat_ids, iou_thr=IOU_MATCH):
    """Per-class greedy (score-sorted) matching at a single IoU, then P/R/F1 as a function of the
    confidence threshold. Returns dict with curves and best-F1 operating point."""
    gts, dts = _group(gt_json, preds)
    n_gt = Counter(a["category_id"] for a in gt_json["annotations"])
    scores = {c: [] for c in cat_ids}; tps = {c: [] for c in cat_ids}
    for iid in set(gts) | set(dts):
        g = np.array(gts.get(iid, []), dtype=float).reshape(-1, 5)
        d = np.array(dts.get(iid, []), dtype=float).reshape(-1, 6)
        for c in cat_ids:
            gc = g[g[:, 4] == c][:, :4]; dc = d[d[:, 4] == c]
            if len(dc) == 0:
                continue
            dc = dc[np.argsort(-dc[:, 5])]
            ious = _iou_matrix(dc[:, :4], gc)
            used = np.zeros(len(gc), bool)
            for i in range(len(dc)):
                tp = 0
                if len(gc):
                    cand = np.where(~used, ious[i], -1)
                    j = int(np.argmax(cand))
                    if cand[j] >= iou_thr:
                        used[j] = True; tp = 1
                scores[c].append(dc[i, 5]); tps[c].append(tp)
    thr = np.linspace(0, 1, 101)
    P = np.zeros((len(cat_ids), len(thr))); R = np.zeros_like(P)
    TPt = np.zeros(len(thr)); FPt = np.zeros(len(thr)); NGt = sum(n_gt.get(c, 0) for c in cat_ids)
    for k, c in enumerate(cat_ids):
        s = np.array(scores[c]); t = np.array(tps[c])
        for j, th in enumerate(thr):
            m = s >= th
            tp = t[m].sum(); fp = m.sum() - tp
            P[k, j] = tp / (tp + fp) if (tp + fp) > 0 else 1.0
            R[k, j] = tp / n_gt[c] if n_gt.get(c, 0) > 0 else 0.0
            TPt[j] += tp; FPt[j] += fp
    F1 = 2 * P * R / (P + R + 1e-9)
    valid = np.array([n_gt.get(c, 0) > 0 for c in cat_ids])
    mP, mR = P[valid].mean(0), R[valid].mean(0)
    mF1 = 2 * mP * mR / (mP + mR + 1e-9)
    b = int(np.argmax(mF1))
    microP = TPt / np.maximum(TPt + FPt, 1); microR = TPt / max(NGt, 1)
    microF1 = 2 * microP * microR / (microP + microR + 1e-9)
    return {"thr": thr, "P": P, "R": R, "F1": F1, "mP": mP, "mR": mR, "mF1": mF1, "valid": valid,
            "best_thr": float(thr[b]), "best_P": float(mP[b]), "best_R": float(mR[b]), "best_F1": float(mF1[b]),
            "micro_P": float(microP[b]), "micro_R": float(microR[b]), "micro_F1": float(microF1[b]),
            "per_class_best": [{"category_id": c, "P": float(P[k, b]), "R": float(R[k, b]), "F1": float(F1[k, b])}
                               for k, c in enumerate(cat_ids)]}


def confusion_matrix(gt_json, preds, cat_ids, conf_thr, iou_thr=IOU_MATCH):
    """Class-agnostic IoU matching (Ultralytics/YOLO convention). Last row/col = background.
    cm[pred, gt]: unmatched GT -> cm[bg, gt]; unmatched detection -> cm[pred, bg]."""
    K = len(cat_ids); idx = {c: i for i, c in enumerate(cat_ids)}
    cm = np.zeros((K + 1, K + 1), dtype=np.int64)
    gts, dts = _group(gt_json, [p for p in preds if p["score"] >= conf_thr])
    for iid in set(gts) | set(dts):
        g = np.array(gts.get(iid, []), dtype=float).reshape(-1, 5)
        d = np.array(dts.get(iid, []), dtype=float).reshape(-1, 6)
        ious = _iou_matrix(g[:, :4], d[:, :4])
        gi, di = np.where(ious > iou_thr)
        matches = []
        if len(gi):
            m = np.stack([gi, di, ious[gi, di]], 1)
            m = m[np.argsort(-m[:, 2])]
            m = m[np.unique(m[:, 1], return_index=True)[1]]
            m = m[np.argsort(-m[:, 2])]
            m = m[np.unique(m[:, 0], return_index=True)[1]]
            matches = m
        mg = set(); md = set()
        for gk, dk, _ in matches:
            gk, dk = int(gk), int(dk)
            cm[idx[int(d[dk, 4])], idx[int(g[gk, 4])]] += 1; mg.add(gk); md.add(dk)
        for gk in range(len(g)):
            if gk not in mg:
                cm[K, idx[int(g[gk, 4])]] += 1
        for dk in range(len(d)):
            if dk not in md:
                cm[idx[int(d[dk, 4])], K] += 1
    return cm


# ----------------------------------------------------------------------------- TIDE
def tide_analysis(gt_path, preds_path, out_dir):
    """TIDE (Bolya et al., ECCV 2020) error decomposition. Returns dict or None if unavailable."""
    try:
        for a, t in (("float", float), ("int", int), ("bool", bool), ("object", object)):
            if a not in np.__dict__:
                setattr(np, a, t)
        from tidecv import TIDE, datasets
        tide = TIDE()
        with contextlib.redirect_stdout(io.StringIO()):
            tide.evaluate_range(datasets.COCO(gt_path), datasets.COCOResult(preds_path), mode=TIDE.BOX)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            tide.summarize()
        print(buf.getvalue())
        errs = tide.get_all_errors()
        main = list(errs["main"].values())[0]; special = list(errs["special"].values())[0]
        res = {"main": {k: float(v) for k, v in main.items()}, "special": {k: float(v) for k, v in special.items()}}
        try:
            tide.plot(out_dir)
        except Exception:
            pass
        return res
    except Exception as e:
        print("TIDE skipped:", repr(e))
        return None


# ---------------------------------------------------------------------------- plots
def _plt():
    import matplotlib
    if "ipykernel" not in sys.modules:      # headless scripts / torchrun; keep the inline backend in notebooks
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.style.use("default")                # tidecv imports seaborn, which changes the global style
    plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 300, "font.size": 9, "axes.grid": True,
                         "grid.alpha": 0.3, "font.family": "DejaVu Sans"})
    return plt


def _save(fig, out_dir, name):
    os.makedirs(out_dir, exist_ok=True)
    fig.savefig(os.path.join(out_dir, name + ".png"), bbox_inches="tight")
    fig.savefig(os.path.join(out_dir, name + ".pdf"), bbox_inches="tight")


def plot_pr_curves(E, cats, out_dir, title):
    plt = _plt()
    P = E.eval["precision"]; rec = np.linspace(0, 1, 101)
    name = {c["id"]: c["name"] for c in cats}
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, t, lab in ((axes[0], 0, "IoU=0.50"), (axes[1], None, "IoU=0.50:0.95")):
        curves = []
        for k, cid in enumerate(E.params.catIds):
            p = P[t, :, k, 0, -1] if t is not None else P[:, :, k, 0, -1].mean(0)
            if (p > -1).any():
                p = np.where(p < 0, 0, p); curves.append(p)
                ax.plot(rec, p, lw=0.8, alpha=0.6, label=f"{name[cid]} {np.mean(p):.3f}")
        if curves:
            m = np.mean(curves, 0)
            ax.plot(rec, m, lw=3, color="k", label=f"mean {m.mean():.3f}")
        ax.set(xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1.02), title=f"{title} - PR ({lab})")
    axes[1].legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=7)
    _save(fig, out_dir, "pr_curves"); plt.close(fig)


def plot_conf_curves(cur, out_dir, title):
    plt = _plt()
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for ax, key, mkey, lab in ((axes[0], "F1", "mF1", "F1"), (axes[1], "P", "mP", "Precision"),
                               (axes[2], "R", "mR", "Recall")):
        for k in range(len(cur["valid"])):
            if cur["valid"][k]:
                ax.plot(cur["thr"], cur[key][k], lw=0.7, alpha=0.5)
        ax.plot(cur["thr"], cur[mkey], lw=3, color="k", label=f"all classes (best F1 {cur['best_F1']:.3f} @ {cur['best_thr']:.2f})")
        ax.axvline(cur["best_thr"], ls="--", color="r", lw=1)
        ax.set(xlabel="Confidence", ylabel=lab, xlim=(0, 1), ylim=(0, 1.02), title=f"{lab}-Confidence")
    axes[0].legend(fontsize=8)
    fig.suptitle(f"{title} (IoU={IOU_MATCH})")
    _save(fig, out_dir, "f1_p_r_confidence_curves"); plt.close(fig)


def plot_confusion(cm, cats, out_dir, title, conf_thr):
    plt = _plt()
    names = [c["name"] for c in cats] + ["background"]
    for norm in (True, False):
        m = cm.astype(float)
        if norm:
            m = m / np.maximum(m.sum(0, keepdims=True), 1)
        fig, ax = plt.subplots(figsize=(11, 9.5))
        im = ax.imshow(m, cmap="Blues", vmin=0, vmax=1 if norm else None)
        ax.grid(False)
        ax.set_xticks(range(len(names))); ax.set_yticks(range(len(names)))
        ax.set_xticklabels(names, rotation=90); ax.set_yticklabels(names)
        for i in range(len(names)):
            for j in range(len(names)):
                v = m[i, j]
                if v > (0.005 if norm else 0):
                    ax.text(j, i, f"{v:.2f}" if norm else f"{int(v)}", ha="center", va="center", fontsize=6,
                            color="white" if (v > 0.5 * m.max()) else "black")
        ax.set(xlabel="Ground truth", ylabel="Predicted",
               title=f"{title} - confusion matrix ({'normalised by GT column' if norm else 'counts'}; conf>={conf_thr:.2f}, IoU>{IOU_MATCH})")
        fig.colorbar(im, fraction=0.046)
        _save(fig, out_dir, "confusion_matrix_normalized" if norm else "confusion_matrix_counts"); plt.close(fig)


def plot_per_class_ap(rows, groups, out_dir, title):
    plt = _plt()
    rows = sorted(rows, key=lambda r: -np.nan_to_num(r["AP50"]))
    col = {"rare": "#d62728", "common": "#ff7f0e", "frequent": "#1f77b4"}
    fig, ax = plt.subplots(figsize=(12, 4.5))
    x = np.arange(len(rows))
    ax.bar(x - 0.2, [r["AP50"] for r in rows], 0.4, color=[col[groups[r["category_id"]]] for r in rows], label="AP50")
    ax.bar(x + 0.2, [r["AP"] for r in rows], 0.4, color=[col[groups[r["category_id"]]] for r in rows], alpha=0.45,
           label="AP50:95")
    ax.set_xticks(x); ax.set_xticklabels([r["name"] for r in rows], rotation=60, ha="right")
    ax.set(ylabel="AP", ylim=(0, 1), title=f"{title} - per-class AP (solid AP50, light AP50:95; red rare / orange common / blue frequent)")
    _save(fig, out_dir, "per_class_ap"); plt.close(fig)


def qualitative_images(gt_json, n=QUAL_N, seed=0):
    """Deterministic selection (identical across models): images with >= 2 GT boxes, diverse classes."""
    anns = defaultdict(list)
    for a in gt_json["annotations"]:
        anns[a["image_id"]].append(a["category_id"])
    cand = sorted(i for i, v in anns.items() if len(v) >= 2)
    rng = random.Random(seed); rng.shuffle(cand)
    chosen, seen = [], Counter()
    for iid in cand:
        main = Counter(anns[iid]).most_common(1)[0][0]
        if seen[main] < 2:
            chosen.append(iid); seen[main] += 1
        if len(chosen) == n:
            break
    return chosen


def plot_qualitative(gt_json, preds, img_dir, cats, out_dir, title, conf_thr):
    plt = _plt()
    from PIL import Image
    name = {c["id"]: c["name"] for c in cats}
    ids = qualitative_images(gt_json)
    info = {i["id"]: i for i in gt_json["images"]}
    gts, dts = _group(gt_json, [p for p in preds if p["score"] >= conf_thr])
    cols = 4; rows = math.ceil(len(ids) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 3.4 * rows))
    for ax, iid in zip(np.ravel(axes), ids):
        ax.imshow(Image.open(os.path.join(img_dir, info[iid]["file_name"])).convert("RGB")); ax.axis("off")
        for x1, y1, x2, y2, c in gts.get(iid, []):
            ax.add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec="lime", lw=1.5, ls="--"))
        for x1, y1, x2, y2, c, s in dts.get(iid, []):
            ax.add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec="red", lw=1.2))
            ax.text(x1, y1 - 2, f"{name[int(c)]} {s:.2f}", color="white", fontsize=6,
                    bbox=dict(facecolor="red", alpha=0.6, pad=0.5, lw=0))
    for ax in np.ravel(axes)[len(ids):]:
        ax.axis("off")
    fig.suptitle(f"{title}: green dashed = ground truth, red = prediction (conf >= {conf_thr:.2f})")
    fig.tight_layout()
    _save(fig, out_dir, "qualitative_predictions"); plt.close(fig)


def plot_training_curves(csv_path, out_dir, title, x_col="epoch"):
    """Plot every numeric column of a training log CSV (one subplot per column group)."""
    import pandas as pd
    plt = _plt()
    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]
    if x_col not in df.columns:
        df[x_col] = np.arange(1, len(df) + 1)
    cols = [c for c in df.columns if c != x_col and pd.api.types.is_numeric_dtype(df[c]) and df[c].notna().any()]
    groups = defaultdict(list)
    for c in cols:
        lc = c.lower()
        g = ("Train loss" if "loss" in lc and ("train" in lc or "val" not in lc) else
             "Val loss" if "loss" in lc else
             "Val mAP" if "map" in lc or lc.endswith("ap") or "ap50" in lc or "/ap" in lc else
             "Precision / Recall" if "precision" in lc or "recall" in lc else
             "Learning rate" if "lr" in lc else "Time" if "time" in lc else "Other")
        groups[g].append(c)
    n = len(groups); ncol = min(3, n); nrow = math.ceil(n / ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(5.2 * ncol, 3.6 * nrow), squeeze=False)
    for ax, (g, cs) in zip(axes.ravel(), groups.items()):
        for c in cs[:12]:
            ax.plot(df[x_col], df[c], lw=1.4, label=c)
        ax.set(title=g, xlabel=x_col); ax.legend(fontsize=6)
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    fig.suptitle(f"{title} - training curves"); fig.tight_layout()
    _save(fig, out_dir, "training_curves"); plt.close(fig)


# --------------------------------------------------------------- full evaluation suite
def evaluate_all(root, split, preds, out_dir, model_name):
    """Run the complete unified evaluation for one split. Saves JSON/CSV/figures, returns metrics."""
    import pandas as pd
    out = os.path.join(out_dir, split); fig_dir = os.path.join(out, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    gt_path = sanitized_gt(root, split)
    gt = load_json(gt_path)
    cats = categories(root); cat_ids = [c["id"] for c in cats]
    groups, train_cnt = class_frequency_groups(root)
    preds = clean_predictions(preds)
    pred_path = os.path.join(out, f"predictions_{split}.json"); save_json(preds, pred_path)
    print(f"[{model_name} | {split}] {len(preds)} detections on {len(gt['images'])} images")

    stats, E = coco_eval(gt_path, preds)
    rows = per_class_from_eval(E, cats) if E is not None else []
    for r in rows:
        r["group"] = groups[r["category_id"]]; r["train_instances"] = train_cnt.get(r["category_id"], 0)
        r[f"{split}_instances"] = sum(1 for a in gt["annotations"] if a["category_id"] == r["category_id"])

    def _mean(key, sel):
        v = [r[key] for r in rows if sel(r) and not np.isnan(r[key])]
        return float(np.mean(v)) if v else float("nan")

    grp = {f"AP_{g}": _mean("AP", lambda r, g=g: r["group"] == g) for g in ("rare", "common", "frequent")}
    grp.update({f"AP50_{g}": _mean("AP50", lambda r, g=g: r["group"] == g) for g in ("rare", "common", "frequent")})
    machine_ids = [c["id"] for c in cats if c.get("supercategory") == "machine" or c["name"] == "machine"]
    grp["AP_organisms_only"] = _mean("AP", lambda r: r["category_id"] not in machine_ids)
    grp["AP50_organisms_only"] = _mean("AP50", lambda r: r["category_id"] not in machine_ids)

    cur = pr_f1_curves(gt, preds, cat_ids)
    for r, pc in zip(rows, cur["per_class_best"]):
        r.update({"P@bestF1": pc["P"], "R@bestF1": pc["R"], "F1@bestF1": pc["F1"]})
    cm = confusion_matrix(gt, preds, cat_ids, cur["best_thr"])
    tide = tide_analysis(gt_path, pred_path, fig_dir)

    if E is not None:
        plot_pr_curves(E, cats, fig_dir, model_name)
        plot_per_class_ap(rows, groups, fig_dir, model_name)
    plot_conf_curves(cur, fig_dir, model_name)
    plot_confusion(cm, cats, fig_dir, model_name, cur["best_thr"])
    img_dir = split_paths(root, split)[1]
    plot_qualitative(gt, preds, img_dir, cats, fig_dir, model_name, max(cur["best_thr"], 0.05))

    pd.DataFrame(rows).to_csv(os.path.join(out, f"per_class_metrics_{split}.csv"), index=False)
    np.savetxt(os.path.join(out, f"confusion_matrix_{split}.csv"), cm, fmt="%d", delimiter=",",
               header=",".join([c["name"] for c in cats] + ["background"]))
    np.savez(os.path.join(out, f"curves_{split}.npz"), thr=cur["thr"], P=cur["P"], R=cur["R"], F1=cur["F1"],
             pr_precision=E.eval["precision"] if E is not None else np.zeros(1))
    metrics = {"model": model_name, "split": split, **stats, **grp,
               "P@bestF1_macro": cur["best_P"], "R@bestF1_macro": cur["best_R"], "F1_macro": cur["best_F1"],
               "P@bestF1_micro": cur["micro_P"], "R@bestF1_micro": cur["micro_R"], "F1_micro": cur["micro_F1"],
               "best_conf_threshold": cur["best_thr"], "num_detections": len(preds), "tide": tide}
    save_json(metrics, os.path.join(out, f"metrics_{split}.json"))
    return metrics, pd.DataFrame(rows)


# --------------------------------------------------------------------- efficiency
def count_params(module):
    return sum(p.numel() for p in module.parameters()) / 1e6


def count_gflops(fn):
    """GFLOPs of one forward call fn() via torch.utils.flop_counter (FLOPs = 2 x MACs; ops without a
    registered formula, e.g. grid_sample in deformable attention, are not counted)."""
    import torch
    from torch.utils.flop_counter import FlopCounterMode
    for grad in (False, True):   # custom autograd kernels (e.g. deformable attention) may need grad mode
        try:
            with torch.set_grad_enabled(grad), FlopCounterMode(display=False) as fc:
                fn()
            return fc.get_total_flops() / 1e9
        except Exception as e:
            err = e
    print("FLOP counting failed:", repr(err))
    return float("nan")


def benchmark_latency(infer_fn, images, n_warmup=20, n_iters=200, label="fp32", n_rounds=None, gap_s=None):
    """End-to-end latency (pre-process + forward + post-process/NMS) at batch size 1 on images that
    are already loaded in memory. Returns stats in milliseconds.
    With JEDI_LAT_ROUNDS > 1 the n_iters images are timed in several rounds spread JEDI_LAT_GAP_S seconds
    apart and the round with the lowest median is reported (the least disturbed window on a shared GPU);
    every round's stats are kept under "rounds"."""
    import torch
    n_rounds = n_rounds or int(os.environ.get("JEDI_LAT_ROUNDS", 1))
    gap_s = float(os.environ.get("JEDI_LAT_GAP_S", 15)) if gap_s is None else gap_s
    n_iters = min(n_iters, len(images))
    for i in range(n_warmup):
        infer_fn(images[i % len(images)])
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    rounds = []
    for r in range(n_rounds):
        if r: time.sleep(gap_s)
        ts = []
        for i in range(n_iters):
            torch.cuda.synchronize(); t0 = time.perf_counter()
            infer_fn(images[i])
            torch.cuda.synchronize(); ts.append((time.perf_counter() - t0) * 1000)
        ts = np.array(ts)
        rounds.append({"latency_ms_mean": float(ts.mean()), "latency_ms_std": float(ts.std()),
                       "latency_ms_median": float(np.median(ts)), "latency_ms_p95": float(np.percentile(ts, 95)),
                       "gpu_load": gpu_load_snapshot()})
    best = min(rounds, key=lambda d: d["latency_ms_median"])
    res = {"precision": label, **{k: v for k, v in best.items() if k != "gpu_load"},
           "fps": float(1000 / best["latency_ms_mean"]), "peak_gpu_mem_MB": torch.cuda.max_memory_allocated() / 2 ** 20,
           "n_images": int(n_iters), "gpu": torch.cuda.get_device_name(0)}
    if n_rounds > 1:
        res.update(n_rounds=n_rounds, best_round=rounds.index(best), rounds=rounds)
    print(f"[{label}] {res['latency_ms_mean']:.2f} +/- {res['latency_ms_std']:.2f} ms  ->  {res['fps']:.1f} FPS"
          + (f"  (best of {n_rounds} rounds; round medians "
             + " ".join(f"{d['latency_ms_median']:.1f}" for d in rounds) + ")" if n_rounds > 1 else ""))
    return res


def load_benchmark_images(root, split="test", n=200):
    from PIL import Image
    d = load_json(split_paths(root, split)[0]); imdir = split_paths(root, split)[1]
    ims = sorted(d["images"], key=lambda x: x["id"])[:n]
    return [Image.open(os.path.join(imdir, i["file_name"])).convert("RGB") for i in ims]


# --------------------------------------------------------------- summary + packaging
def write_summary(out_dir, model_name, family, metrics_test, metrics_valid, efficiency, train_info, extra=None):
    summary = {"model": model_name, "family": family, "test": metrics_test, "valid": metrics_valid,
               "efficiency": efficiency, "training": train_info, "system": system_info(), **(extra or {})}
    save_json(summary, os.path.join(out_dir, "summary.json"))
    keys = ["AP", "AP50", "AP75", "APs", "APm", "APl", "AR100", "AP_rare", "AP_common", "AP_frequent",
            "AP_organisms_only", "F1_macro"]
    line = {k: round(metrics_test.get(k, float("nan")) * 100, 2) for k in keys}
    eff = efficiency.get("fp32", {}) if efficiency else {}
    line.update(params_M=efficiency.get("params_M"), GFLOPs=efficiency.get("gflops"),
                latency_ms=eff.get("latency_ms_mean"), FPS=eff.get("fps"))
    print(json.dumps({model_name: line}, indent=1, default=_json_default))
    return summary


def package_results(out_dir, zip_stem, extra_paths=(), zip_dir=None):
    """Copy extra files into out_dir, zip everything to <zip_dir or WORK>/<zip_stem>.zip and show a link."""
    for p in extra_paths:
        if p and os.path.exists(p):
            dst = os.path.join(out_dir, "artifacts", os.path.basename(p.rstrip("/")))
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            if os.path.isdir(p):
                shutil.copytree(p, dst, dirs_exist_ok=True, symlinks=False)
            else:
                shutil.copy2(p, dst)
    zp = shutil.make_archive(os.path.join(zip_dir or WORK, zip_stem), "zip", out_dir)
    print(f"ZIP ready: {zp} ({os.path.getsize(zp) / 2 ** 20:.1f} MB)")
    try:
        from IPython.display import FileLink, display
        display(FileLink(os.path.relpath(zp, os.getcwd())))
    except Exception:
        pass
    return zp
