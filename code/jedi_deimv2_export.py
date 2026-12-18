"""DEIMv2-M on J-EDI: export predictions of a finished DEIMv2 training run and evaluate them with the unified pipeline.

  python jedi_deimv2_export.py --seed 42 [--latency] [--limit N --cpu]   (N > 0: quick check on N images, no outputs)

Run directory  ~/Jedi/work_deimv2/runs/seed<S>   (train.py --output-dir, config configs/deimv2/jedi_m.yml)
Results        ~/Jedi/Result/review2/seed<S>/23_DEIMv2-M   (same layout as the other review models)

* Checkpoint: DEIMv2 keeps the best EMA weights of the augmented stage (best_stg1.pth) and of the no-augmentation stage
  (best_stg2.pth). Both are evaluated on the validation split with our pipeline and the one with the higher validation
  AP is used; the test split is never used for selection.
* Inference follows the DEIMv2 eval transform: resize to 640 x 640 (aspect ratio not kept), ImageNet normalisation;
  the DEIMv2 post-processor returns the top-300 (query, class) pairs with boxes in original pixels; labels are
  0-based (train json = J-EDI ids - 1), so J-EDI category id = label + 1. jc.evaluate_all then keeps the 100
  highest-scoring detections per image (score >= 0.001), as for every other model.
"""
import argparse, csv, glob, json, os, re, shutil, sys, time
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.expanduser("~/Jedi/ext/DEIMv2")
CFG = os.path.join(REPO, "configs/deimv2/jedi_m.yml")
FOLDER, NAME, FAMILY = "23_DEIMv2-M", "DEIMv2-M", "transformers"
SIZE = 640

os.environ.setdefault("JEDI_DATA_ROOT", os.path.expanduser("~/Jedi/Dataset/JediOrganismDetectionDataset"))
os.environ.setdefault("JEDI_WORK", os.path.expanduser("~/Jedi/work_deimv2"))
os.environ.setdefault("MPLBACKEND", "Agg")
sys.path.insert(0, HERE)
import jedi_common as jc  # noqa: E402


def build(ckpt, device):
    """Fresh DEIMv2 model in deploy mode with the EMA weights of ckpt. Returns (model, postprocessor)."""
    cwd = os.getcwd(); os.chdir(REPO); sys.path.insert(0, REPO)
    try:
        from engine.core import YAMLConfig
        cfg = YAMLConfig(CFG)
        model, post = cfg.model, cfg.postprocessor
    finally:
        os.chdir(cwd)
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    state = ck["ema"]["module"] if "ema" in ck else ck["model"]
    model.load_state_dict(state)
    return model.deploy().to(device).eval(), post.deploy().to(device).eval()


class OnnxNet(torch.nn.Module):
    """Network only (no post-processing): images -> (pred_logits, pred_boxes), as exported for TensorRT."""
    def __init__(self, model):
        super().__init__(); self.m = model

    def forward(self, x):
        o = self.m(x); return o["pred_logits"], o["pred_boxes"]


def export_onnx(model, path, batch=1):
    with torch.no_grad():
        torch.onnx.export(OnnxNet(model).eval(), torch.rand(batch, 3, SIZE, SIZE, device=next(model.parameters()).device), path,
                          input_names=["images"], output_names=["pred_logits", "pred_boxes"], opset_version=17, dynamo=False)


def transform():
    import torchvision.transforms as T
    return T.Compose([T.Resize((SIZE, SIZE)), T.ToTensor(),
                      T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])


class Images(torch.utils.data.Dataset):
    def __init__(self, infos, imdir):
        self.infos, self.imdir, self.tf = infos, imdir, transform()

    def __len__(self):
        return len(self.infos)

    def __getitem__(self, i):
        from PIL import Image
        info = self.infos[i]
        im = Image.open(os.path.join(self.imdir, info["file_name"])).convert("RGB")
        return self.tf(im), torch.tensor([im.width, im.height], dtype=torch.float32), info["id"]


@torch.no_grad()
def infer(model, post, x, sizes, amp=False):
    with torch.autocast("cuda", dtype=torch.float16, enabled=amp and x.is_cuda):
        labels, boxes, scores = post(model(x), sizes)
    return labels.cpu().numpy() + 1, boxes.float().cpu().numpy(), scores.float().cpu().numpy()


def predict_split(model, post, root, split, device, limit=0, batch=16, workers=3):
    js, imdir = jc.split_paths(root, split)
    infos = sorted(jc.load_json(js)["images"], key=lambda x: x["id"])
    if limit: infos = infos[:limit]
    dl = torch.utils.data.DataLoader(Images(infos, imdir), batch_size=batch, num_workers=workers)
    preds = []
    for x, sizes, ids in dl:
        cats, boxes, scores = infer(model, post, x.to(device), sizes.to(device))
        for k, iid in enumerate(ids.tolist()):
            preds += jc.xyxy_to_coco(iid, boxes[k], scores[k], cats[k])
    return preds


def cached(path, fn):
    if os.path.exists(path):
        return jc.load_json(path)
    r = fn(); jc.save_json(r, path); return r


def train_log(run_dir, out_csv):
    """DEIMv2 log.txt (one JSON line per epoch) -> train_log.csv; returns the rows."""
    rows = []
    for line in open(os.path.join(run_dir, "log.txt")):
        d = json.loads(line)
        ev = d.get("test_coco_eval_bbox", [np.nan] * 2)
        rows.append({"epoch": int(d["epoch"]) + 1, "train_loss": d.get("train_loss"), "lr": d.get("train_lr"),
                     "val_AP": ev[0], "val_AP50": ev[1]})
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    return rows


def train_hours(seed):
    """Sum of DEIMv2's 'Training time h:mm:ss' over all job segments of this seed (resumed jobs included)."""
    tot, segs = 0.0, 0
    for f in glob.glob(os.path.join(HERE, f"deimv2_s{seed}.o*")):
        for h, m, s in re.findall(r"Training time (\d+):(\d+):(\d+)", open(f, errors="ignore").read()):
            tot += int(h) + int(m) / 60 + int(s) / 3600; segs += 1
    return (tot if segs else None), segs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--run-dir", default=None)
    ap.add_argument("--latency", action="store_true", help="also time end-to-end latency (needs an idle GPU)")
    ap.add_argument("--limit", type=int, default=0, help="quick check on the first N images; writes nothing")
    ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args()
    device = torch.device("cpu") if a.cpu or not torch.cuda.is_available() else torch.device("cuda", 0)
    run_dir = a.run_dir or os.path.expanduser(f"~/Jedi/work_deimv2/runs/seed{a.seed}")
    res_root = os.path.expanduser(f"~/Jedi/Result/review2/seed{a.seed}")
    out_dir = os.path.join(res_root, FOLDER)
    root = jc.find_dataset_root()
    if device.type == "cuda": jc.limit_gpu_memory()
    cands = [c for c in ("best_stg1.pth", "best_stg2.pth") if os.path.exists(os.path.join(run_dir, c))]
    assert cands, f"no best_stg*.pth in {run_dir}"

    if a.limit:                                   # quick check: AP on the first N valid images, nothing written
        gt = jc.load_json(jc.sanitized_gt(root, "valid"))
        keep = {i["id"] for i in sorted(gt["images"], key=lambda x: x["id"])[:a.limit]}
        gt["images"] = [i for i in gt["images"] if i["id"] in keep]
        gt["annotations"] = [x for x in gt["annotations"] if x["image_id"] in keep]
        sub = os.path.join(jc.WORK, "gt", f"valid_first{a.limit}.json"); jc.save_json(gt, sub)
        for c in cands:
            m, p = build(os.path.join(run_dir, c), device)
            t0 = time.time(); preds = predict_split(m, p, root, "valid", device, limit=a.limit, batch=4, workers=0)
            st, _ = jc.coco_eval(sub, jc.clean_predictions(preds), quiet=True)
            cs = sorted({q["category_id"] for q in preds})
            print(f"{c}: {len(preds)} dets on {a.limit} imgs in {time.time() - t0:.1f}s | cat ids {cs[0]}..{cs[-1]} | "
                  f"AP {st['AP'] * 100:.1f} AP50 {st['AP50'] * 100:.1f}")
        return

    os.makedirs(out_dir, exist_ok=True)
    # 1. checkpoint selection on validation AP
    sel = {}
    for c in cands:
        m, p = build(os.path.join(run_dir, c), device)
        pv = cached(os.path.join(run_dir, f"preds_valid_{c[:-4]}.json"), lambda: predict_split(m, p, root, "valid", device))
        st, _ = jc.coco_eval(jc.sanitized_gt(root, "valid"), jc.clean_predictions(pv), quiet=True)
        sel[c] = st["AP"]; print(f"{c}: valid AP {st['AP'] * 100:.2f}", flush=True)
        del m, p; torch.cuda.empty_cache()
    best = max(sel, key=sel.get)
    print("selected", best, flush=True)
    model, post = build(os.path.join(run_dir, best), device)
    pv = jc.load_json(os.path.join(run_dir, f"preds_valid_{best[:-4]}.json"))
    pt = cached(os.path.join(run_dir, f"preds_test_{best[:-4]}.json"), lambda: predict_split(model, post, root, "test", device))

    # 2. training log / info
    rows = train_log(run_dir, os.path.join(out_dir, "train_log.csv"))
    jc.plot_training_curves(os.path.join(out_dir, "train_log.csv"), out_dir, NAME)
    hours, segs = train_hours(a.seed)
    stage2 = best == "best_stg2.pth"
    stop = 72                                    # jedi_m.yml collate_fn.stop_epoch (0-based epochs >= 72: no aug)
    pool = [r for r in rows if (r["epoch"] - 1 >= stop) == stage2 and not np.isnan(r["val_AP"])]
    be = max(pool, key=lambda r: r["val_AP"]) if pool else {}
    train_info = {"model": "deimv2_dinov3_m", "framework": "DEIMv2 (official repo)", "config": "configs/deimv2/jedi_m.yml",
                  "init": "Intellindust/DEIMv2_DINOv3_M_COCO (COCO), class heads re-initialised",
                  "recipe": {"epochs": 80, "batch": 16, "opt": "adamw", "lr": 2.5e-4, "backbone_lr": 1.25e-5, "wd": 1e-4,
                             "flat_epoch": 44, "no_aug_epoch": 8, "warmup_iter": 500, "aug_policy_epochs": [4, 44, 72],
                             "mixup_epochs": [4, 44], "copyblend_epochs": [4, 72], "matcher_change_epoch": 64,
                             "ema": 0.9999, "amp": True},
                  "seed": a.seed, "epochs_run": len(rows), "checkpoint": best, "valid_AP_candidates": sel,
                  "best_epoch": be.get("epoch"), "best_val_AP_deimv2_eval": be.get("val_AP"),
                  "train_hours": hours, "train_segments": segs, "gpus": 1,
                  "hardware": "1 x NVIDIA A100-SXM4-80GB (shared node, RU cluster)"}

    # 3. efficiency (params / GFLOPs always; latency only with --latency)
    eff = {"params_M": jc.count_params(model)}
    x0 = torch.zeros(1, 3, SIZE, SIZE, device=device)
    eff["flops_input"] = [1, 3, SIZE, SIZE]
    eff["gflops"] = jc.count_gflops(lambda: model(x0))
    if a.latency and device.type == "cuda":
        bench = jc.load_benchmark_images(root); tf = transform()

        def e2e(im, amp):
            x = tf(im).unsqueeze(0).to(device)
            return infer(model, post, x, torch.tensor([[im.width, im.height]], dtype=torch.float32, device=device), amp)
        eff["gpu_load_before_benchmark"] = jc.gpu_load_snapshot()
        for label, amp in (("fp32", False), ("fp16", True)):
            eff[label] = jc.benchmark_latency(lambda im: e2e(im, amp), bench, label=label)
    jc.save_json(eff, os.path.join(run_dir, "efficiency.json"))

    # 4. unified evaluation + summary + artifacts
    results = {}
    for split, preds in (("valid", pv), ("test", pt)):
        results[split], _ = jc.evaluate_all(root, split, preds, out_dir, NAME)
    jc.write_summary(out_dir, NAME, FAMILY, results["test"], results["valid"], eff, train_info,
                     extra={"smoke_test": False})
    art = os.path.join(run_dir, "best.pth")
    ck = torch.load(os.path.join(run_dir, best), map_location="cpu", weights_only=False)
    torch.save({"model": ck["ema"]["module"] if "ema" in ck else ck["model"]}, art)
    jc.package_results(out_dir, "results_" + FOLDER, zip_dir=res_root,
                       extra_paths=[art, os.path.join(run_dir, "log.txt"), CFG, os.path.join(run_dir, "efficiency.json")])
    print(json.dumps({k: round(results["test"][k] * 100, 2) for k in ("AP", "AP50", "APs", "AP_rare", "AP_common", "AP_frequent")}))


if __name__ == "__main__":
    main()
