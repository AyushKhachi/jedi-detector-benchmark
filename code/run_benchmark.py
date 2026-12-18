"""
run_benchmark.py - run ONE J-EDI benchmark model end-to-end on a single (shared) GPU:

    train -> predict valid/test -> unified evaluation -> efficiency -> summary.json + ZIP

Used by the unified HPC notebook (JEDI_All_Models_HPC.ipynb), which calls it once per model in a
separate process, so a crash or out-of-memory error in one model never takes the others down.

Every stage is resumable, so resubmitting the same PBS job continues where the last one stopped:
  * training  - Ultralytics last.pt (resume=True) / train_det.py last.pth (--resume) / RF-DETR last.ckpt
  * predictions and efficiency numbers are cached in the run folder
  * a model whose results/<model>/summary.json exists is skipped (--force re-evaluates it; to retrain,
    delete <work>/runs/<model>)

    python -u run_benchmark.py --model 04_YOLOv8m --work ~/Jedi/work --results ~/Jedi/Result/models
    python -u run_benchmark.py --prepare                 # login node: convert data + download weights
    python -u run_benchmark.py --model 04_YOLOv8m --smoke  # 1 epoch on a 64-image subset (pipeline test)

The training recipes are identical to the Kaggle notebooks (same epochs, image size, optimiser and
*total* batch size; the per-GPU batch is doubled because 1 A100 replaces 2 T4s).
"""
import argparse, glob, json, os, shutil, subprocess, sys, threading, time, traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import jedi_common as jc

MODELS = {m["folder"]: m for m in jc.load_json(os.path.join(HERE, "models.json"))}
# JEDI_UL_OVERRIDES='{"mosaic": 0.0}' -> extra Ultralytics train() arguments (recipe ablations; empty = paper recipe)
UL_OVERRIDES = json.loads(os.environ.get("JEDI_UL_OVERRIDES") or "{}")
KAGGLE_GPUS = 2                     # the Kaggle recipes ran on 2 x T4 -> keep the same total batch
WORKERS = int(os.environ.get("JEDI_WORKERS", 4))


# ------------------------------------------------------------------------------ helpers
class TrainClock:
    """Accumulates training wall time across resumed jobs (written every 30 s, so a killed job loses < 30 s)."""

    def __init__(self, run_dir):
        self.path = os.path.join(run_dir, "train_clock.json")
        os.makedirs(run_dir, exist_ok=True)
        try:                                   # a file-system error can leave the clock empty: start from 0 then
            st = jc.load_json(self.path) if os.path.exists(self.path) else {}
        except ValueError:
            st = {}
        self.prev, self.segments = st.get("hours", 0.0), st.get("segments", 0)
        self._stop = threading.Event()

    def _write(self):
        jc.save_json({"hours": self.prev + (time.time() - self.t0) / 3600, "segments": self.segments + 1}, self.path + ".tmp")
        os.replace(self.path + ".tmp", self.path)

    def _loop(self):
        while not self._stop.wait(30):
            self._write()

    def __enter__(self):
        self.t0 = time.time()
        threading.Thread(target=self._loop, daemon=True).start()
        return self

    def __exit__(self, *exc):
        self._stop.set(); self._write()

    @staticmethod
    def hours(run_dir):
        p = os.path.join(run_dir, "train_clock.json")
        return jc.load_json(p) if os.path.exists(p) else {"hours": float("nan"), "segments": 0}


def cached(path, fn):
    """Run fn() once and cache its JSON-serialisable result in path."""
    if os.path.exists(path):
        print("cached:", path, flush=True)
        return jc.load_json(path)
    res = fn()
    jc.save_json(res, path + ".tmp"); os.replace(path + ".tmp", path)
    return res


def run(cmd, cwd=None):
    print("$", " ".join(map(str, cmd)), flush=True)
    subprocess.run([str(c) for c in cmd], check=True, cwd=cwd)


def weights_dir(work):
    """Downloaded checkpoints live here (Ultralytics and RF-DETR download into the working directory)."""
    d = os.path.join(work, "weights"); os.makedirs(d, exist_ok=True)
    return d


def make_mini_root(root, out, n=(64, 32, 32)):
    """Small subset of the dataset (images that contain boxes) for the --smoke pipeline test."""
    if os.path.exists(os.path.join(out, jc.SPLIT_DIRS["test"], "coco.json")):
        return out
    for s, k in zip(("train", "valid", "test"), n):
        jp, imdir = jc.split_paths(root, s); d = jc.load_json(jp)
        has = {a["image_id"] for a in d["annotations"]}
        ims = sorted([i for i in d["images"] if i["id"] in has], key=lambda x: x["id"])[:k]
        ids = {i["id"] for i in ims}
        d["images"], d["annotations"] = ims, [a for a in d["annotations"] if a["image_id"] in ids]
        od = os.path.join(out, jc.SPLIT_DIRS[s]); os.makedirs(os.path.join(od, "images"), exist_ok=True)
        for i in ims:
            jc._link(os.path.join(imdir, i["file_name"]), os.path.join(od, "images", i["file_name"]))
        jc.save_json(d, os.path.join(od, "coco.json"))
    return out


def ensure_yolo(root):
    yaml_path = os.path.join(jc.WORK, "yolo_data", "data.yaml")
    if not os.path.exists(yaml_path):
        jc.coco_to_yolo(root)
    return yaml_path, [c["id"] for c in jc.categories(root)]


def ensure_yolo_rfs(yaml_path, t, seed=0):
    """Repeat-factor sampling (Gupta et al., LVIS 2019) as a static, oversampled training list.
    r(c) = max(1, sqrt(t / f(c))), f(c) = fraction of training images containing class c; r(image) = max over its
    classes (1 for empty images). Each image appears floor(r) times plus once more with probability frac(r) (fixed seed).
    Repeats are symlinks with distinct names so Ultralytics treats them as separate samples. val/test are unchanged."""
    import math, random, yaml as _y
    base = os.path.dirname(yaml_path); out = os.path.join(base, f"train_rfs_t{t}")
    new_yaml = os.path.join(base, f"data_rfs_t{t}.yaml")
    if os.path.exists(new_yaml):
        return new_yaml
    lab_dir = os.path.join(base, "labels", "train"); img_dir = os.path.join(base, "images", "train")
    imgs = sorted(os.listdir(img_dir)); cls_of = {}
    for im in imgs:
        lp = os.path.join(lab_dir, os.path.splitext(im)[0] + ".txt")
        cls_of[im] = {int(l.split()[0]) for l in open(lp).read().splitlines() if l.strip()} if os.path.exists(lp) else set()
    n = len(imgs); freq = {}
    for cs in cls_of.values():
        for c in cs: freq[c] = freq.get(c, 0) + 1
    rc = {c: max(1.0, math.sqrt(t / (k / n))) for c, k in freq.items()}
    rng = random.Random(seed); stats = {"t": t, "n_images": n, "class_repeat": {int(c): round(r, 3) for c, r in sorted(rc.items())}}
    oi = os.path.join(out, "images"); ol = os.path.join(out, "labels")
    os.makedirs(oi, exist_ok=True); os.makedirs(ol, exist_ok=True); total = 0
    for im in imgs:
        r = max([rc[c] for c in cls_of[im]], default=1.0)
        k = int(math.floor(r)) + (1 if rng.random() < r - math.floor(r) else 0)
        stem, ext = os.path.splitext(im); lp = os.path.join(lab_dir, stem + ".txt")
        for j in range(k):
            name = stem if j == 0 else f"{stem}__rfs{j}"
            os.symlink(os.path.realpath(os.path.join(img_dir, im)), os.path.join(oi, name + ext))
            if os.path.exists(lp): shutil.copy(lp, os.path.join(ol, name + ".txt"))
            total += 1
    stats["n_samples"] = total
    jc.save_json(stats, os.path.join(base, f"rfs_t{t}_stats.json"))
    d = _y.safe_load(open(yaml_path)); d["train"] = os.path.join(f"train_rfs_t{t}", "images")
    _y.safe_dump(d, open(new_yaml, "w"), sort_keys=False)
    print("RFS:", stats, flush=True)
    return new_yaml


def ensure_rf(root):
    out = os.path.join(jc.WORK, "rf_data")
    if not os.path.exists(os.path.join(out, "test", "_annotations.coco.json")):
        jc.coco_to_roboflow_layout(root, out)
    return out


# ------------------------------------------------------------------------ Ultralytics
def run_ultralytics(m, root, out_dir, smoke):
    import pandas as pd, torch
    from ultralytics import YOLO, RTDETR
    Model = RTDETR if m["arch"] == "rtdetr" else YOLO
    EPOCHS, IMGSZ, BATCH, PATIENCE = (1 if smoke else 100), 640, 16, 50
    yaml_path, cat_ids = ensure_yolo(root)
    if m.get("rfs_t"):                                   # long-tail remedy: repeat-factor sampling (training list only)
        yaml_path = ensure_yolo_rfs(yaml_path, m["rfs_t"])
    name = m["folder"]; project = os.path.join(jc.WORK, "runs")
    SAVE_DIR = os.path.join(project, name); BEST = os.path.join(SAVE_DIR, "weights", "best.pt")
    LAST = os.path.join(SAVE_DIR, "weights", "last.pt"); done = os.path.join(SAVE_DIR, "train_done.json")

    def ckpt_state(path):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        return ck.get("epoch", -1), ck.get("optimizer") is not None, ck.get("train_args") or {}

    if not os.path.exists(done) and os.path.exists(LAST):
        ep, has_opt, _ = ckpt_state(LAST)
        if not (ep >= 0 and has_opt) and os.path.exists(BEST):
            # last.pt was already stripped = training finished (job killed before train_done.json was written).
            # Newer Ultralytics would silently start a NEW training on resume=True here, so never resume it.
            print("Training already finished (stripped last.pt) - skipping to evaluation", flush=True)
            jc.save_json({"finished": "detected from stripped last.pt"}, done)
    if not os.path.exists(done):
        with TrainClock(SAVE_DIR):
            try:
                if os.path.exists(LAST) and ckpt_state(LAST)[1]:
                    print("Resuming Ultralytics training from", LAST, flush=True)
                    Model(LAST).train(resume=True)
                else:
                    Model(m["key"]).train(data=yaml_path, epochs=EPOCHS, imgsz=IMGSZ, batch=BATCH, device=0, workers=WORKERS,
                                          seed=jc.SEED, deterministic=True, patience=PATIENCE, project=project, name=name,
                                          exist_ok=True, plots=True, amp=True, val=True, verbose=True,
                                          **UL_OVERRIDES)
            except AssertionError as e:          # killed right after the last epoch: nothing left to resume
                if "nothing to resume" not in str(e) or not os.path.exists(BEST):
                    raise
        jc.save_json({"finished": time.strftime("%Y-%m-%d %H:%M:%S")}, done)
    assert os.path.exists(BEST), "training did not produce best.pt"
    # Ultralytics silently halves the batch after an out-of-memory error in epoch 1 -> record the batch actually used
    batch_used = ckpt_state(BEST)[2].get("batch", BATCH)
    if batch_used != BATCH:
        print(f"WARNING: Ultralytics reduced the batch from {BATCH} to {batch_used} after an OOM error "
              f"(recipe deviation; re-run with more free GPU memory / a higher JEDI_GPU_MEM_GB)", flush=True)

    res_csv = os.path.join(SAVE_DIR, "results.csv")
    hist = pd.read_csv(res_csv); hist.columns = [c.strip() for c in hist.columns]
    hist.to_csv(os.path.join(out_dir, "train_log.csv"), index=False)
    jc.plot_training_curves(res_csv, out_dir, m["name"])
    best_row = hist.loc[hist["metrics/mAP50-95(B)"].idxmax()]

    best = Model(BEST)

    def predict_split(split):
        v = best.val(data=yaml_path, split="val" if split == "valid" else split, imgsz=IMGSZ, batch=16,
                     conf=jc.SCORE_THR_EVAL, iou=0.7, max_det=jc.MAX_DETS, device=0, save_json=True, plots=True,
                     project=project, name=f"{name}_{split}_native", exist_ok=True)
        preds = jc.ultralytics_json_to_coco(os.path.join(str(v.save_dir), "predictions.json"), root, split, cat_ids)
        native = {"mAP50-95": float(v.box.map), "mAP50": float(v.box.map50), "mAP75": float(v.box.map75),
                  "precision": float(v.box.mp), "recall": float(v.box.mr)}
        print(f"{split}: {len(preds)} detections | Ultralytics-native metrics: {native}", flush=True)
        return {"preds": preds, "native": native}

    pv = cached(os.path.join(SAVE_DIR, "preds_valid.json"), lambda: predict_split("valid"))
    pt = cached(os.path.join(SAVE_DIR, "preds_test.json"), lambda: predict_split("test"))

    def efficiency():
        fresh = Model(BEST); net = fresh.model.float().cuda().eval()
        eff = {"params_M": jc.count_params(net), "flops_input": "1x3x480x640"}
        dummy = torch.zeros(1, 3, 480, 640, device="cuda")
        eff["gflops"] = jc.count_gflops(lambda: net(dummy))
        del fresh, net; torch.cuda.empty_cache()
        bench = [np.array(im)[:, :, ::-1].copy() for im in jc.load_benchmark_images(root)]
        from ultralytics.cfg import DEFAULT_CFG_DICT
        eff["gpu_load_before_benchmark"] = jc.gpu_load_snapshot()
        for label, half in (("fp32", False), ("fp16", True)):
            m_ = Model(BEST)
            prec = ({"quantize": 16} if half else {}) if "quantize" in DEFAULT_CFG_DICT else {"half": half}
            eff[label] = jc.benchmark_latency(
                lambda im: m_.predict(im, imgsz=IMGSZ, conf=0.25, iou=0.7, device=0, verbose=False, **prec), bench, label=label)
            del m_; torch.cuda.empty_cache()
        return eff

    eff = cached(os.path.join(SAVE_DIR, "efficiency.json"), efficiency)
    import yaml
    train_info = {"framework": "ultralytics", "weights_init": m["key"], "epochs": EPOCHS, "epochs_run": int(len(hist)),
                  "best_epoch": int(best_row["epoch"]), "imgsz": IMGSZ, "batch": BATCH, "batch_used": batch_used, "gpus": 1, "ul_overrides": UL_OVERRIDES,
                  "train_hours": TrainClock.hours(SAVE_DIR)["hours"], "train_segments": TrainClock.hours(SAVE_DIR)["segments"],
                  "ultralytics_native_test": pt["native"], "ultralytics_native_valid": pv["native"],
                  "prediction_export": "ultralytics val(save_json=True), multi-label NMS",
                  "hyperparameters": yaml.safe_load(open(os.path.join(SAVE_DIR, "args.yaml")))}
    extra = ([os.path.join(SAVE_DIR, f) for f in os.listdir(SAVE_DIR)
              if f != "weights" and not f.startswith("preds_")]
             + [os.path.join(project, f"{name}_{sp}_native") for sp in ("valid", "test")] + [BEST])
    return pv["preds"], pt["preds"], eff, train_info, extra


# ------------------------------------------------------------ torchvision / transformers
def run_det_script(m, root, out_dir, smoke):
    import pandas as pd, torch
    import train_det as td
    key = m["key"]; R = td.RECIPES[key]
    RUN_DIR = os.path.join(jc.WORK, "runs", m["folder"])
    batch = R["batch"] * KAGGLE_GPUS
    if not os.path.exists(os.path.join(RUN_DIR, "train_info.json")):
        cmd = [sys.executable, "-u", os.path.join(HERE, "train_det.py"), "--model", key, "--out", RUN_DIR, "--root", root,
               "--batch", batch, "--workers", WORKERS, "--max-hours", 1000, "--resume"] + (["--epochs", 1] if smoke else [])
        with TrainClock(RUN_DIR):
            run(cmd, cwd=weights_dir(jc.WORK))
    jc.limit_gpu_memory()                              # training ran in a subprocess; cap this process from here on
    TRAIN_INFO = jc.load_json(os.path.join(RUN_DIR, "train_info.json"))
    shutil.copy(os.path.join(RUN_DIR, "train_log.csv"), out_dir)
    jc.plot_training_curves(os.path.join(RUN_DIR, "train_log.csv"), out_dir, m["name"])

    dev = torch.device("cuda", 0)
    cats = jc.categories(root)
    adapter = td.build_adapter(key, cats)
    model = adapter.build()
    model.load_state_dict(torch.load(os.path.join(RUN_DIR, "best.pth"), map_location="cpu"))
    model.to(dev).eval()
    pv = cached(os.path.join(RUN_DIR, "preds_valid.json"), lambda: td.predict_split(adapter, model, root, "valid", dev, workers=WORKERS))
    pt = cached(os.path.join(RUN_DIR, "preds_test.json"), lambda: td.predict_split(adapter, model, root, "test", dev, workers=WORKERS))

    def efficiency():
        eff = {"params_M": jc.count_params(model)}
        fn, eff["flops_input"] = adapter.flops_input(dev)
        eff["gflops"] = jc.count_gflops(lambda: fn(model))
        if adapter.family == "torchvision":
            if hasattr(model, "roi_heads"): model.roi_heads.score_thresh = 0.25
            else: model.score_thresh = 0.25
        bench = jc.load_benchmark_images(root)
        eff["gpu_load_before_benchmark"] = jc.gpu_load_snapshot()
        for label, amp in (("fp32", False), ("fp16", True)):
            eff[label] = jc.benchmark_latency(lambda im: td.predict_pil(adapter, model, im, dev, amp=amp), bench, label=label)
        return eff

    eff = cached(os.path.join(RUN_DIR, "efficiency.json"), efficiency)
    clock = TrainClock.hours(RUN_DIR)
    train_info = {**TRAIN_INFO, "framework": adapter.family, "gpus": 1, "wall_hours_incl_setup": clock["hours"],
                  "train_segments": clock["segments"], "checkpoint": getattr(adapter, "ckpt", key)}
    extra = [os.path.join(RUN_DIR, f) for f in os.listdir(RUN_DIR)
             if f not in ("last.pth", "last.pth.tmp") and not f.startswith(("preds_", "efficiency"))]
    return pv, pt, eff, train_info, extra


# -------------------------------------------------------------------------- RF-DETR
def run_rfdetr(m, root, out_dir, smoke):
    import pandas as pd, torch, rfdetr
    from PIL import Image
    EPOCHS, BATCH, ACCUM, LR, RES = (1 if smoke else 50), 4 * KAGGLE_GPUS, 2, 1e-4, 576   # total batch 16 as on Kaggle
    RF_DATA = ensure_rf(root)
    RUN_DIR = os.path.join(jc.WORK, "runs", m["folder"]); os.makedirs(RUN_DIR, exist_ok=True)
    if not os.path.exists(os.path.join(RUN_DIR, "train_info.json")):
        last = os.path.join(RUN_DIR, "last.ckpt")
        cmd = [sys.executable, "-u", os.path.join(HERE, "train_rfdetr.py"), "--model-class", m["key"], "--data", RF_DATA,
               "--out", RUN_DIR, "--epochs", EPOCHS, "--batch", BATCH, "--accum", ACCUM, "--lr", LR,
               "--resolution", RES, "--devices", 1] + (["--resume", last] if os.path.exists(last) else [])
        with TrainClock(RUN_DIR):
            run(cmd, cwd=weights_dir(jc.WORK))
    jc.limit_gpu_memory()
    ckpts = [os.path.join(RUN_DIR, f) for f in ("checkpoint_best_total.pth", "checkpoint_best_ema.pth",
                                                "checkpoint_best_regular.pth", "checkpoint.pth")]
    ckpts = [c for c in ckpts if os.path.exists(c)] or sorted(glob.glob(os.path.join(RUN_DIR, "**", "*best*.pth"), recursive=True))
    assert ckpts, "no RF-DETR checkpoint found"
    BEST = ckpts[0]

    mcsv = sorted(glob.glob(os.path.join(RUN_DIR, "**", "metrics.csv"), recursive=True), key=os.path.getmtime)
    best_epoch = None
    if mcsv:
        log_df = pd.concat([pd.read_csv(f) for f in mcsv], ignore_index=True)   # oldest first; resumed runs append
        if "epoch" in log_df:
            log_df = log_df.groupby("epoch").mean(numeric_only=True).reset_index()
        log_df = log_df[[c for c in log_df.columns if pd.api.types.is_numeric_dtype(log_df[c])]]
        vcols = [c for c in ("val/mAP_50_95", "val/ema_mAP_50_95") if c in log_df]   # best_total = best of regular/EMA
        if vcols and "epoch" in log_df and log_df[vcols].notna().any().any():
            best_epoch = int(log_df.loc[log_df[vcols].max(axis=1).idxmax(), "epoch"]) + 1   # metrics.csv epochs are 0-based
        log_df.to_csv(os.path.join(out_dir, "train_log.csv"), index=False)
        jc.plot_training_curves(os.path.join(out_dir, "train_log.csv"), out_dir, m["name"])

    RFCls = getattr(rfdetr, m["key"])
    best = RFCls(pretrain_weights=BEST, resolution=RES)
    CATS = jc.categories(root)

    def raw_predict(split, bs=8):
        d = jc.load_json(jc.split_paths(root, split)[0]); imdir = jc.split_paths(root, split)[1]
        ims = sorted(d["images"], key=lambda x: x["id"]); out = []
        for i in range(0, len(ims), bs):
            chunk = ims[i:i + bs]
            pil = [Image.open(os.path.join(imdir, x["file_name"])).convert("RGB") for x in chunk]
            dets = best.predict(pil, threshold=jc.SCORE_THR_EVAL)
            dets = dets if isinstance(dets, list) else [dets]
            for info, dt in zip(chunk, dets):
                out.append((info["id"], np.asarray(dt.xyxy), np.asarray(dt.confidence), np.asarray(dt.class_id)))
        return out

    def to_coco(raw, offset):
        valid_ids = {c["id"] for c in CATS}; preds = []
        for iid, bx, sc, cl in raw:
            cid = cl.astype(int) + offset; keep = np.isin(cid, list(valid_ids))
            preds += jc.xyxy_to_coco(iid, bx[keep], sc[keep], cid[keep])
        return preds

    def predict_both():
        raw_valid, raw_test = raw_predict("valid"), raw_predict("test")
        gt_valid = jc.sanitized_gt(root, "valid")
        off_scores = {off: jc.coco_eval(gt_valid, jc.clean_predictions(to_coco(raw_valid, off)), quiet=True)[0]["AP50"]
                      for off in (0, 1, -1)}
        off = max(off_scores, key=off_scores.get)
        print("val AP50 per label offset:", off_scores, "-> using offset", off, flush=True)
        return {"valid": to_coco(raw_valid, off), "test": to_coco(raw_test, off), "label_offset": off}

    P = cached(os.path.join(RUN_DIR, "preds_valid_test.json"), predict_both)

    def efficiency():
        net = None
        for path in ("model.model", "model", "model.model.model"):
            o = best
            try:
                for p in path.split("."): o = getattr(o, p)
            except AttributeError:
                continue
            if isinstance(o, torch.nn.Module): net = o; break
        eff = {"params_M": jc.count_params(net) if net is not None else float("nan"), "flops_input": f"1x3x{RES}x{RES}"}
        if net is not None:
            net.eval(); dummy = torch.zeros(1, 3, RES, RES, device=next(net.parameters()).device)
            eff["gflops"] = jc.count_gflops(lambda: net(dummy))
        bench = jc.load_benchmark_images(root)
        eff["gpu_load_before_benchmark"] = jc.gpu_load_snapshot()
        eff["fp32"] = jc.benchmark_latency(lambda im: best.predict(im, threshold=0.25), bench, label="fp32")
        try:
            m16 = RFCls(pretrain_weights=BEST, resolution=RES)
            if hasattr(m16, "optimize_for_inference"): m16.optimize_for_inference(dtype=torch.float16)
            else: m16.inference(dtype=torch.float16)      # rfdetr >= 1.11 renamed optimize_for_inference -> inference
            eff["fp16"] = jc.benchmark_latency(lambda im: m16.predict(im, threshold=0.25), bench, label="fp16")
        except Exception as e:
            print("FP16 benchmark skipped:", repr(e))
        return eff

    eff = cached(os.path.join(RUN_DIR, "efficiency.json"), efficiency)
    clock = TrainClock.hours(RUN_DIR)
    info_p = os.path.join(RUN_DIR, "train_info.json")
    train_info = {**(jc.load_json(info_p) if os.path.exists(info_p) else {}), "framework": "rfdetr", "gpus": 1,
                  "wall_hours_incl_setup": clock["hours"], "train_segments": clock["segments"],
                  "best_checkpoint": os.path.basename(BEST), "label_offset": P["label_offset"], "best_epoch": best_epoch}
    if clock["segments"] > 1:                          # train_rfdetr.py only timed the last segment
        train_info["train_hours"] = clock["hours"]
    extra = [os.path.join(RUN_DIR, f) for f in os.listdir(RUN_DIR)
             if (f == os.path.basename(BEST)) or not (f.endswith((".pth", ".ckpt")) or f.startswith(("preds_", "efficiency")))]
    return P["valid"], P["test"], eff, train_info, extra


FAMILY = {"ul": ("ultralytics", run_ultralytics), "tv": ("torchvision", run_det_script),
          "hf": ("transformers", run_det_script), "rf": ("rfdetr", run_rfdetr)}


# ------------------------------------------------------------------------------ main
def run_model(folder, results_dir, smoke=False, force=False):
    m = MODELS[folder]
    out_dir = os.path.join(results_dir, folder)
    if os.path.exists(os.path.join(out_dir, "summary.json")) and not force:
        print(f"[skip] {folder}: {out_dir}/summary.json already exists", flush=True)
        return out_dir
    os.makedirs(out_dir, exist_ok=True)
    jc.seed_everything()
    if m["kind"] == "ul":
        jc.limit_gpu_memory()                          # in-process training
    root = jc.find_dataset_root()
    if smoke:
        root = make_mini_root(root, os.path.join(jc.WORK, "mini_root"))
    os.chdir(weights_dir(jc.WORK))                     # pretrained checkpoints download here
    family, fn = FAMILY[m["kind"]]
    t0 = time.time()
    preds_valid, preds_test, eff, train_info, extra = fn(m, root, out_dir, smoke)
    results = {}
    for split, preds in (("valid", preds_valid), ("test", preds_test)):
        results[split], _ = jc.evaluate_all(root, split, preds, out_dir, m["name"])
    train_info["hardware"] = "1 x NVIDIA A100-SXM4-80GB (shared node, RU cluster)"
    jc.write_summary(out_dir, m["name"], family, results["test"], results["valid"], eff, train_info,
                     extra={"smoke_test": smoke, "pipeline_hours_this_job": (time.time() - t0) / 3600})
    jc.package_results(out_dir, "results_" + folder, extra_paths=extra, zip_dir=results_dir)
    return out_dir


def prepare(results_dir):
    """Login-node preparation: dataset conversions + pretrained weights (so GPU time is not spent downloading)."""
    root = jc.find_dataset_root()
    print("dataset:", root)
    for s in jc.SPLIT_DIRS: jc.sanitized_gt(root, s)
    ensure_yolo(root); ensure_rf(root)
    work_full = jc.WORK
    jc.WORK = work_full + "_smoke"                   # same conversions for the smoke-test work dir
    mini = make_mini_root(root, os.path.join(jc.WORK, "mini_root"))
    for s in jc.SPLIT_DIRS: jc.sanitized_gt(mini, s)
    ensure_yolo(mini); ensure_rf(mini)
    jc.WORK = work_full
    os.chdir(weights_dir(jc.WORK))
    cats = jc.categories(root)
    for m in MODELS.values():
        try:
            if m["kind"] == "ul":
                from ultralytics import YOLO, RTDETR
                (RTDETR if m["arch"] == "rtdetr" else YOLO)(m["key"])
            elif m["kind"] in ("tv", "hf"):
                import train_det as td
                td.build_adapter(m["key"], cats).build()
            elif m["kind"] == "rf":
                import rfdetr
                getattr(rfdetr, m["key"])()
            print("[ok] weights for", m["folder"], flush=True)
        except Exception as e:
            print("[warn] could not pre-download", m["folder"], repr(e), flush=True)
    try:
        from ultralytics import YOLO
        YOLO("yolo26n.pt")                            # used by Ultralytics' AMP check
        from ultralytics.utils.checks import check_font
        check_font("Arial.ttf"); check_font("Arial.Unicode.ttf")
    except Exception as e:
        print("[warn]", repr(e))
    print("prepare done. weights in", weights_dir(jc.WORK))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", help="model folder name, e.g. 04_YOLOv8m")
    ap.add_argument("--work", default=os.environ.get("JEDI_WORK", os.path.expanduser("~/Jedi/work")))
    ap.add_argument("--results", default=os.environ.get("JEDI_RESULTS", os.path.expanduser("~/Jedi/Result/models")))
    ap.add_argument("--smoke", action="store_true", help="1 epoch on a 64/32/32-image subset")
    ap.add_argument("--force", action="store_true",
                    help="re-evaluate a model that already has summary.json (training, predictions and efficiency are "
                         "reused from <work>/runs/<model>; delete that folder to retrain from scratch)")
    ap.add_argument("--prepare", action="store_true")
    a = ap.parse_args()
    work, results = os.path.abspath(a.work), os.path.abspath(a.results)
    if a.smoke:
        work, results = work + "_smoke", results + "_smoke"
    jc.WORK = work; os.makedirs(work, exist_ok=True); os.makedirs(results, exist_ok=True)
    os.environ["JEDI_WORK"] = work                    # train_det.py / train_rfdetr.py subprocesses use the same work dir
    if a.prepare:
        return prepare(results)
    assert a.model in MODELS, f"unknown model {a.model}; choose from {list(MODELS)}"
    try:
        run_model(a.model, results, smoke=a.smoke, force=a.force)
    except Exception:
        traceback.print_exc(); sys.exit(1)


if __name__ == "__main__":
    main()
