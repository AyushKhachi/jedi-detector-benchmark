"""
jedi_sahi.py - SAHI-style sliced inference (Akyon et al., ICIP 2022) for the four strongest detectors.

No retraining: the reference-run checkpoints are reused. Stage 1 (GPU, --infer) runs every image once at full
size and once per tile for an n x n grid (n = 2, 3; 20 % overlap; each tile is upsampled by the model's own
pre-processing to its usual input size) and stores the raw detections. Stage 2 (CPU, --evaluate) merges full-image
and tile detections with either class-wise NMS (IoU 0.5) or SAHI's default GREEDYNMM (IOS 0.5; merged box = union,
score = max), keeps the top 100 per image and evaluates with the benchmark's COCO protocol. The settings are compared
on the validation split; the test split is reported for all of them.

    python jedi_sahi.py --infer --models 09_YOLO26m 10_RT-DETR-L 15_D-FINE-M-tuned 13_RF-DETR-M
    python jedi_sahi.py --evaluate
"""
import argparse, math, os, pickle, sys, time
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import jedi_common as jc

WORK = os.path.expanduser("~/Jedi/work")
OUT = os.path.expanduser("~/Jedi/Result/sahi")
GRIDS = (2, 3)
OVERLAP = 0.2
MODELS = {m["folder"]: m for m in jc.load_json(os.path.join(HERE, "models.json"))}
DEFAULT = ["09_YOLO26m", "10_RT-DETR-L", "15_D-FINE-M-tuned", "13_RF-DETR-M", "23_DEIMv2-M"]


# ------------------------------------------------------------------------- predictors
def make_predictor(folder, cats):
    """Returns f(list of PIL) -> list of [N, 6] arrays (x1, y1, x2, y2, score, category_id) at score >= 0.001."""
    import torch
    m = MODELS[folder]; run = os.path.join(WORK, "runs", folder); cat_ids = np.array([c["id"] for c in cats])
    if m["kind"] == "ul":
        from ultralytics import YOLO, RTDETR
        net = (RTDETR if m["arch"] == "rtdetr" else YOLO)(os.path.join(run, "weights", "best.pt"))

        def f(pils):
            out = []
            for r in net.predict(pils, imgsz=640, conf=jc.SCORE_THR_EVAL, iou=0.7, max_det=300, device=0, verbose=False):
                b = r.boxes
                out.append(np.c_[b.xyxy.cpu().numpy(), b.conf.cpu().numpy(), cat_ids[b.cls.cpu().numpy().astype(int)]])
            return out
        return f
    if m["kind"] == "hf":
        import train_det as td
        dev = torch.device("cuda", 0)
        adapter = td.build_adapter(m["key"], cats); net = adapter.build()
        net.load_state_dict(torch.load(os.path.join(run, "best.pth"), map_location="cpu")); net.to(dev).eval()

        def f(pils):
            b = adapter.collate([(p, np.zeros((0, 4), np.float32), np.zeros(0, np.int64), {"id": 0}) for p in pils], train=False)
            return [np.c_[bx, sc, ct] for bx, sc, ct in adapter.infer(net, b, dev)]
        return f
    if m["kind"] == "rf":
        import rfdetr
        best = os.path.join(run, "checkpoint_best_total.pth")
        off = jc.load_json(os.path.join(run, "preds_valid_test.json"))["label_offset"]
        net = getattr(rfdetr, m["key"])(pretrain_weights=best, resolution=576)

        def f(pils):
            dets = net.predict(pils, threshold=jc.SCORE_THR_EVAL)
            dets = dets if isinstance(dets, list) else [dets]
            out = []
            for d in dets:
                c = np.asarray(d.class_id).astype(int) + off
                out.append(np.c_[np.asarray(d.xyxy).reshape(-1, 4), np.asarray(d.confidence), c])
            return out
        return f
    if m["kind"] == "deimv2":
        import jedi_rev3_gpu as g
        return g.make_predictor(folder, cats, run)
    raise ValueError(folder)


def tiles(W, H, n):
    from sahi.slicing import get_slice_bboxes
    sw, sh = math.ceil(W / (n - (n - 1) * OVERLAP)), math.ceil(H / (n - (n - 1) * OVERLAP))
    return get_slice_bboxes(image_height=H, image_width=W, slice_height=sh, slice_width=sw,
                            overlap_height_ratio=OVERLAP, overlap_width_ratio=OVERLAP)


def infer(folder, root, split, chunk=32):
    from PIL import Image
    path = os.path.join(OUT, "raw", f"{folder}_{split}.pkl")
    if os.path.exists(path):
        print("cached", path, flush=True); return
    cats = jc.categories(root); f = make_predictor(folder, cats)
    d = jc.load_json(jc.split_paths(root, split)[0]); imdir = jc.split_paths(root, split)[1]
    ims = sorted(d["images"], key=lambda x: x["id"])
    raw = {}; t0 = time.time()
    for i, info in enumerate(ims):
        im = Image.open(os.path.join(imdir, info["file_name"])).convert("RGB"); W, H = im.size
        jobs = [("full", (0, 0, W, H))] + [(f"t{n}", tb) for n in GRIDS for tb in tiles(W, H, n)]
        crops = [im if k == "full" else im.crop(tb) for k, tb in jobs]
        dets = []
        for s in range(0, len(crops), chunk):
            dets += f(crops[s:s + chunk])
        rec = {}
        for (k, (x0, y0, x1, y1)), dt in zip(jobs, dets):
            dt = dt.astype(np.float32).reshape(-1, 6).copy()
            dt[:, [0, 2]] = (dt[:, [0, 2]] + x0).clip(0, W); dt[:, [1, 3]] = (dt[:, [1, 3]] + y0).clip(0, H)
            rec.setdefault(k, []).append(dt)
        raw[info["id"]] = {k: np.concatenate(v) for k, v in rec.items()}
        if i % 200 == 0:
            print(f"{folder} {split} {i}/{len(ims)} {time.time() - t0:.0f}s", flush=True)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pickle.dump(raw, open(path + ".tmp", "wb")); os.replace(path + ".tmp", path)
    print(f"{folder} {split} done in {(time.time() - t0) / 60:.1f} min", flush=True)


# --------------------------------------------------------------------------- merging
def merge(dets, how, thr=0.5):
    if len(dets) == 0:
        return dets
    if how == "nms":
        import torch, torchvision
        t = torch.from_numpy(dets)
        keep = torchvision.ops.batched_nms(t[:, :4].double(), t[:, 4].double(), t[:, 5].long(), thr).numpy()
        return dets[keep]
    from sahi.postprocess.combine import batched_greedy_nmm
    groups = batched_greedy_nmm(dets.astype(np.float64), match_metric="IOS", match_threshold=thr)
    out = []
    for k, members in groups.items():
        g = dets[[k] + list(members)]
        out.append([g[:, 0].min(), g[:, 1].min(), g[:, 2].max(), g[:, 3].max(), g[:, 4].max(), dets[k, 5]])
    return np.array(out, np.float32).reshape(-1, 6)


VARIANTS = [("full", ("full",), None)] + [
    (f"full+{n}x{n} {how}", ("full", f"t{n}"), how) for n in GRIDS for how in ("nms", "nmm")] + [
    (f"{n}x{n} only {how}", (f"t{n}",), how) for n in GRIDS for how in ("nms",)] + [
    (f"full+{n}x{n}<{a} nms", ("full", f"t{n}<{a * a}"), "nms") for n in GRIDS for a in (32, 96)]   # size-aware: tiles add small boxes only


def source(rec, s):
    """'t2<1024' = 2x2-tile detections whose box area is below 1024 px^2."""
    k, _, amax = s.partition("<")
    d = rec[k]
    if amax:
        d = d[(d[:, 2] - d[:, 0]) * (d[:, 3] - d[:, 1]) < float(amax)]
    return d


def eval_one(args):
    folder, split, vname, srcs, how, root = args
    raw = pickle.load(open(os.path.join(OUT, "raw", f"{folder}_{split}.pkl"), "rb"))
    preds = []
    for iid, rec in raw.items():
        dets = np.concatenate([source(rec, s) for s in srcs])
        if how:
            dets = merge(dets, how)
        preds += jc.xyxy_to_coco(iid, dets[:, :4], dets[:, 4], dets[:, 5].astype(int))
    preds = jc.clean_predictions(preds)
    stats, E = jc.coco_eval(jc.sanitized_gt(root, split, os.path.join(WORK, "gt")), preds, quiet=True)
    cats = jc.categories(root); groups, _ = jc.class_frequency_groups(root)
    rows = jc.per_class_from_eval(E, cats)
    g = {f"AP_{k}": float(np.nanmean([r["AP"] for r in rows if groups[r["category_id"]] == k])) for k in ("rare", "common", "frequent")}
    res = {"model": MODELS[folder]["name"], "folder": folder, "split": split, "variant": vname, **stats, **g,
           "n_det": len(preds)}
    print(f"{folder:22s} {split:5s} {vname:18s} AP {stats['AP']*100:5.1f} APs {stats['APs']*100:5.1f} "
          f"APm {stats['APm']*100:5.1f} AR100 {stats['AR100']*100:5.1f}", flush=True)
    return res, {r["name"]: r["AP"] for r in rows}


def evaluate(folders, workers):
    import pandas as pd
    root = jc.find_dataset_root()
    jobs = [(f, s, v, src, how, root) for f in folders for s in ("valid", "test") for v, src, how in VARIANTS
            if os.path.exists(os.path.join(OUT, "raw", f"{f}_{s}.pkl"))]
    with Pool(workers) as p:
        res = p.map(eval_one, jobs, chunksize=1)
    df = pd.DataFrame([r for r, _ in res])
    for k in ("AP", "AP50", "AP75", "APs", "APm", "APl", "AR100", "ARs", "AP_rare", "AP_common", "AP_frequent"):
        df[k] = (df[k] * 100).round(2)
    df.to_csv(os.path.join(OUT, "sahi_results.csv"), index=False)
    pc = pd.DataFrame([{"folder": a[0], "split": a[1], "variant": a[2], **c} for a, (_, c) in zip(jobs, res)])
    pc.to_csv(os.path.join(OUT, "sahi_per_class_AP.csv"), index=False)
    base = df[df.variant == "full"].set_index(["folder", "split"])
    df["dAP"] = [r.AP - base.loc[(r.folder, r.split), "AP"] for r in df.itertuples()]
    df["dAPs"] = [r.APs - base.loc[(r.folder, r.split), "APs"] for r in df.itertuples()]
    with open(os.path.join(OUT, "report.txt"), "w") as fh:
        for s in ("valid", "test"):
            t = df[df.split == s][["model", "variant", "AP", "AP50", "APs", "APm", "APl", "AR100", "ARs", "AP_rare", "dAP", "dAPs"]]
            fh.write(f"=== {s} ===\n{t.to_string(index=False)}\n\n")
    print(open(os.path.join(OUT, "report.txt")).read())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--infer", action="store_true"); ap.add_argument("--evaluate", action="store_true")
    ap.add_argument("--models", nargs="+", default=DEFAULT); ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    jc.WORK = WORK; os.makedirs(OUT, exist_ok=True)
    if a.infer:
        jc.limit_gpu_memory(); root = jc.find_dataset_root()
        os.chdir(os.path.join(WORK, "weights"))
        for f in a.models:
            for s in ("valid", "test"):
                infer(f, root, s)
    if a.evaluate:
        evaluate(a.models, a.workers)


if __name__ == "__main__":
    main()
