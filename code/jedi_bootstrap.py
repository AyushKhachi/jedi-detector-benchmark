"""Paired bootstrap over test images for the three seed runs (repro42, seed43, seed44) of every model.

  python jedi_bootstrap.py [--B 2000] [--workers 32] [--out ~/Jedi/Result/bootstrap]

For every run, pycocotools' per-image matching (COCOeval.evaluate, area 'all', 100 detections) is computed once.
A bootstrap replicate redraws the 2,440 test images with replacement (the same draw for every model and run, so
differences are paired); COCO AP is then recomputed exactly as COCOeval.accumulate does, with each detection and
ground-truth box weighted by the number of times its image was drawn. Replicate 0 uses every image once and
reproduces the stored metrics (checked at start-up).

Output: per_class_ap.npz with AP and AP50 per [replicate, run, model, class] (NaN: class absent from the replicate).
Summaries (CIs, pairwise gaps) are made by jedi_bootstrap_report.py.
"""
import argparse, io, contextlib, os, json, time
from multiprocessing import Pool
import numpy as np
import jedi_common as jc

RUNS = ("repro42", "seed43", "seed44")
REC = np.linspace(0, 1, 101)


def prepare(args):
    """-> per-class arrays for one run: list over classes of (img, tp[T,n], ign[T,n]) sorted by score, npig[class, img]"""
    pred_path, gt_path = args
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    with contextlib.redirect_stdout(io.StringIO()):
        G = COCO(gt_path); D = G.loadRes(jc.load_json(pred_path))
        E = COCOeval(G, D, "bbox")
        E.params.areaRng = [[0, 1e10]]; E.params.areaRngLbl = ["all"]; E.params.maxDets = [jc.MAX_DETS]
        E.evaluate()
    img_ids, cat_ids = E.params.imgIds, E.params.catIds
    pos = {i: k for k, i in enumerate(img_ids)}
    T = len(E.params.iouThrs); out, npig = [], np.zeros((len(cat_ids), len(img_ids)), np.float64)
    for ci, c in enumerate(cat_ids):
        sc, im, tp, ig = [], [], [], []
        for ii, i in enumerate(img_ids):
            e = E.evalImgs[ci * len(img_ids) + ii]
            if e is None: continue
            k = np.argsort(-np.asarray(e["dtScores"]), kind="mergesort")[:jc.MAX_DETS]
            sc.append(np.asarray(e["dtScores"])[k]); im.append(np.full(len(k), ii, np.int32))
            tp.append(e["dtMatches"][:, k] > 0); ig.append(e["dtIgnore"][:, k].astype(bool))
            npig[ci, ii] = int(np.count_nonzero(e["gtIgnore"] == 0))
        if sc:
            sc = np.concatenate(sc); o = np.argsort(-sc, kind="mergesort")
            out.append((np.concatenate(im)[o], np.concatenate(tp, 1)[:, o], np.concatenate(ig, 1)[:, o]))
        else:
            out.append((np.zeros(0, np.int32), np.zeros((T, 0), bool), np.zeros((T, 0), bool)))
    return out, npig


def weighted_ap(cls, npig, w):
    """COCO AP per class (all IoU thresholds, and IoU 0.50) for image weights w"""
    ap = np.full(len(cls), np.nan); ap50 = np.full(len(cls), np.nan)
    for c, (im, tp, ig) in enumerate(cls):
        n = float(npig[c] @ w)
        if n == 0: continue
        dw = w[im] * ~ig                                    # T x n
        tps = np.cumsum(tp * dw, 1); fps = np.cumsum(~tp * dw, 1)
        if tps.shape[1] == 0:
            ap[c] = ap50[c] = 0.0; continue
        rc = tps / n; pr = tps / (tps + fps + np.spacing(1))
        pr = np.maximum.accumulate(pr[:, ::-1], 1)[:, ::-1]
        q = np.zeros((tp.shape[0], len(REC)))
        for t in range(tp.shape[0]):
            k = np.searchsorted(rc[t], REC, side="left"); ok = k < rc.shape[1]
            q[t, ok] = pr[t, k[ok]]
        ap[c] = q.mean(); ap50[c] = q[0].mean()
    return ap, ap50


def run_one(args):
    key, pred_path, gt_path, W = args
    t0 = time.time(); cls, npig = prepare((pred_path, gt_path))
    A = np.empty((len(W), len(cls))); A50 = np.empty_like(A)
    for b, w in enumerate(W):
        A[b], A50[b] = weighted_ap(cls, npig, w)
    print(f"{key}: {len(W)} replicates in {time.time() - t0:.0f} s", flush=True)
    return key, A, A50


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--seeds", default=os.path.expanduser("~/Jedi/Result/seeds"))
    ap.add_argument("--out", default=os.path.expanduser("~/Jedi/Result/bootstrap"))
    ap.add_argument("--unit", choices=("image", "dive"), default="image")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    root = jc.find_dataset_root(); gt_path = jc.sanitized_gt(root, "test", out_dir=a.out)
    n_img = len(jc.load_json(gt_path)["images"])
    rng = np.random.default_rng(20261211)
    if a.unit == "dive":      # resample whole dives (all images of a drawn dive enter with the dive's multiplicity)
        from jedi_leakage import parse
        gt = jc.load_json(gt_path); ids = sorted(i["id"] for i in gt["images"])     # COCOeval image order = sorted ids
        name = {i["id"]: i["file_name"] for i in gt["images"]}
        dive = [parse(name[i])[0] or name[i] for i in ids]; units = sorted(set(dive)); u_of = np.array([units.index(x) for x in dive])
        cnt = rng.multinomial(len(units), np.full(len(units), 1 / len(units)), size=a.B)      # B x n_dives
        W = np.vstack([np.ones(n_img), cnt[:, u_of]]).astype(np.float64)
        print(f"dive bootstrap: {len(units)} dives, {n_img} images", flush=True)
    else:
        W = np.vstack([np.ones(n_img), rng.multinomial(n_img, np.full(n_img, 1 / n_img), size=a.B)]).astype(np.float64)
    models = sorted(d for d in os.listdir(os.path.join(a.seeds, RUNS[0], "models"))
                    if os.path.isfile(os.path.join(a.seeds, RUNS[0], "models", d, "test", "predictions_test.json")))
    jobs = [(f"{r}/{m}", os.path.join(a.seeds, r, "models", m, "test", "predictions_test.json"), gt_path, W)
            for m in models for r in RUNS]
    with Pool(min(a.workers, len(jobs))) as p:
        res = dict((k, (x, y)) for k, x, y in p.imap_unordered(run_one, jobs))
    AP = np.stack([np.stack([res[f"{r}/{m}"][0] for m in models], 1) for r in RUNS], 1)    # B+1, run, model, class
    AP50 = np.stack([np.stack([res[f"{r}/{m}"][1] for m in models], 1) for r in RUNS], 1)
    cats = jc.categories(root); groups, _ = jc.class_frequency_groups(root)
    np.savez_compressed(os.path.join(a.out, "per_class_ap.npz"), AP=AP, AP50=AP50, models=np.array(models), runs=np.array(RUNS),
                        cat_ids=np.array([c["id"] for c in cats]), cat_names=np.array([c["name"] for c in cats]),
                        groups=np.array([groups[c["id"]] for c in cats]), weights_seed=20261211)
    # replicate 0 must reproduce the stored metrics
    worst = 0.0
    for ri, r in enumerate(RUNS):
        for mi, m in enumerate(models):
            s = jc.load_json(os.path.join(a.seeds, r, "models", m, "test", "metrics_test.json"))
            worst = max(worst, abs(np.nanmean(AP[0, ri, mi]) - s["AP"]), abs(np.nanmean(AP50[0, ri, mi]) - s["AP50"]))
    print(f"replicate 0 vs stored AP/AP50: max abs difference {worst:.2e}", flush=True)


if __name__ == "__main__":
    main()
