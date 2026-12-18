"""Review-3 inference experiments (no retraining). Results go to ~/Jedi/Result/rev3/<task>/.

  python jedi_rev3_gpu.py masked   # overlay-masked vs original test images, 4 leading models x 3 runs
  python jedi_rev3_gpu.py norcal   # NorCal-style frequency rescaling of the class scores before the top-k cut
  python jedi_rev3_gpu.py probe    # frozen-backbone features on ground-truth crops + class-balanced linear probe
  python jedi_rev3_gpu.py trtbatch # TensorRT FP16 throughput at batch 1/8/32 (static engines)
  python jedi_rev3_gpu.py rfmixed  # RF-DETR-M TensorRT engines with selected layers kept in FP32

The three main runs live in ~/Jedi/work_seeds/{repro42,seed43,seed44}/runs/<folder>; the reference run (used for the
TensorRT work only) in ~/Jedi/work/runs/<folder>.
"""
import argparse, glob, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
import torch
import jedi_common as jc

RUNS = ("repro42", "seed43", "seed44")
SEEDS_WORK = os.path.expanduser("~/Jedi/work_seeds")
REF_WORK = os.path.expanduser("~/Jedi/work")
OUT = os.path.expanduser("~/Jedi/Result/rev3")
MASKED = os.path.expanduser("~/Jedi/work_rev3/masked/coco_test_data/images")
MODELS = {m["folder"]: m for m in jc.load_json(os.path.join(HERE, "models.json"))}
LEAD = ["09_YOLO26m", "10_RT-DETR-L", "15_D-FINE-M-tuned", "13_RF-DETR-M"]
W_SCORE = {"w": None}          # per-class score multipliers used by the NorCal hooks (None = off)


# ----------------------------------------------------------------------------------------------- predictors
def make_predictor(folder, cats, run_dir):
    """f(list of PIL) -> list of [N,6] (x1,y1,x2,y2,score,category_id); hooks apply W_SCORE before the top-k cut."""
    m = MODELS[folder]; cat_ids = np.array([c["id"] for c in cats])
    if m["kind"] == "ul":
        from ultralytics import YOLO, RTDETR
        from ultralytics.nn.modules import head
        if not getattr(head.Detect, "_rev3", False):
            orig = head.Detect.get_topk_index

            def patched(self, scores, max_det):
                w = W_SCORE["w"]
                if w is not None:
                    scores = scores * torch.as_tensor(w["ul"], device=scores.device, dtype=scores.dtype)
                return orig(self, scores, max_det)
            head.Detect.get_topk_index = patched
            orig_inf = head.Detect._inference

            def patched_inf(self, x):                      # NMS path (end2end=False): rescale class probabilities before NMS
                y = orig_inf(self, x); w = W_SCORE["w"]
                if w is not None and not self.end2end:
                    y = y.clone(); y[:, 4:4 + self.nc] *= torch.as_tensor(w["ul"], device=y.device, dtype=y.dtype)[:, None]
                return y
            head.Detect._inference = patched_inf; head.Detect._rev3 = True
        net = (RTDETR if m["arch"] == "rtdetr" else YOLO)(os.path.join(run_dir, "weights", "best.pt"))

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
        net.load_state_dict(torch.load(os.path.join(run_dir, "best.pth"), map_location="cpu")); net.to(dev).eval()

        def hook(mod, inp, out):
            w = W_SCORE["w"]
            if w is not None:
                p = torch.sigmoid(out.logits.float()) * torch.as_tensor(w["hf"], device=out.logits.device)
                out.logits = torch.logit(p.clamp(1e-12, 1 - 1e-6))
            return out
        net.register_forward_hook(hook)

        def f(pils):
            b = adapter.collate([(p, np.zeros((0, 4), np.float32), np.zeros(0, np.int64), {"id": 0}) for p in pils], train=False)
            return [np.c_[bx, sc, ct] for bx, sc, ct in adapter.infer(net, b, dev)]
        return f
    if m["kind"] == "rf":
        import rfdetr
        from rfdetr.models import postprocess as pp
        if not getattr(pp.PostProcess, "_rev3", False):
            orig = pp.PostProcess.forward

            def patched(self, outputs, target_sizes, score_threshold=None):
                w = W_SCORE["w"]
                if w is not None:
                    lg = outputs["pred_logits"]; k = lg.shape[-1]
                    p = torch.sigmoid(lg.float()) * torch.as_tensor(w["rf"][:k], device=lg.device)
                    outputs = dict(outputs); outputs["pred_logits"] = torch.logit(p.clamp(1e-12, 1 - 1e-6))
                return orig(self, outputs, target_sizes, score_threshold)
            pp.PostProcess.forward = patched; pp.PostProcess._rev3 = True
        off = jc.load_json(os.path.join(run_dir, "preds_valid_test.json"))["label_offset"]
        net = getattr(rfdetr, m["key"])(pretrain_weights=os.path.join(run_dir, "checkpoint_best_total.pth"), resolution=576)

        def f(pils):
            dets = net.predict(pils, threshold=jc.SCORE_THR_EVAL)
            dets = dets if isinstance(dets, list) else [dets]
            return [np.c_[np.asarray(d.xyxy).reshape(-1, 4), np.asarray(d.confidence), np.asarray(d.class_id).astype(int) + off]
                    for d in dets]
        f.label_offset = off
        return f
    if m["kind"] == "deimv2":                              # run_dir = ~/Jedi/work_deimv2/runs/seed<S> (best.pth from the export)
        import jedi_deimv2_export as dx
        dev = torch.device("cuda", 0); net, post = dx.build(os.path.join(run_dir, "best.pth"), dev); tf = dx.transform()

        @torch.no_grad()
        def f(pils):
            x = torch.stack([tf(p) for p in pils]).to(dev)
            sizes = torch.tensor([[p.width, p.height] for p in pils], dtype=torch.float32, device=dev)
            out = net(x); w = W_SCORE["w"]
            if w is not None:                              # labels are 0-based J-EDI ids - 1, i.e. the "hf" order
                p = torch.sigmoid(out["pred_logits"].float()) * torch.as_tensor(w["hf"], device=dev)
                out = dict(out); out["pred_logits"] = torch.logit(p.clamp(1e-12, 1 - 1e-6))
            labels, boxes, scores = post(out, sizes)
            return [np.c_[b.float().cpu().numpy(), s.float().cpu().numpy(), l.cpu().numpy() + 1]
                    for l, b, s in zip(labels, boxes, scores)]
        return f
    raise ValueError(folder)


def predict_dir(f, ims, imdir, chunk=16):
    from PIL import Image
    preds = []
    for s in range(0, len(ims), chunk):
        part = ims[s:s + chunk]
        dets = f([Image.open(os.path.join(imdir, i["file_name"])).convert("RGB") for i in part])
        for info, d in zip(part, dets):
            d = np.asarray(d, np.float64).reshape(-1, 6)
            preds += jc.xyxy_to_coco(info["id"], d[:, :4], d[:, 4], d[:, 5].astype(int))
    return jc.clean_predictions(preds)


def run_dir_of(run, folder):
    return os.path.join(SEEDS_WORK, run, "runs", folder)


# ----------------------------------------------------------------------------------------------- tasks
def task_masked(root, models):
    out = os.path.join(OUT, "masked"); os.makedirs(out, exist_ok=True)
    cats = jc.categories(root); js, imdir = jc.split_paths(root, "test")
    ims = sorted(jc.load_json(js)["images"], key=lambda x: x["id"])
    for run in RUNS:
        for fo in models:
            todo = [(v, d) for v, d in (("orig", imdir), ("masked", MASKED))
                    if not os.path.exists(os.path.join(out, f"{run}_{fo}_{v}.json"))]
            if not todo: continue
            os.chdir(os.path.join(SEEDS_WORK, run, "weights")); f = make_predictor(fo, cats, run_dir_of(run, fo))
            for v, d in todo:
                t0 = time.time(); p = predict_dir(f, ims, d)
                jc.save_json(p, os.path.join(out, f"{run}_{fo}_{v}.json"))
                print(f"masked {run} {fo} {v}: {len(p)} dets {time.time() - t0:.0f}s", flush=True)
            del f; torch.cuda.empty_cache()


def class_weights(root, gamma, folder, off=None):
    """multipliers (n_min / n_c)^gamma per class index of each framework (1 for indices that are not categories)"""
    cats = jc.categories(root); ids = [c["id"] for c in cats]
    n = {c["id"]: 0 for c in cats}
    for a in jc.load_json(jc.split_paths(root, "train")[0])["annotations"]:
        n[a["category_id"]] += 1
    nmin = min(n.values()); w = {c: (nmin / n[c]) ** gamma for c in ids}
    ul = np.array([w[c] for c in ids], np.float32)
    rf = np.ones(max(ids) + 2, np.float32)
    if off is not None:
        for i in range(len(rf)):
            if (i + off) in w: rf[i] = w[i + off]
    return {"ul": ul, "hf": ul, "rf": rf}


def task_norcal(root, models, gammas):
    out = os.path.join(OUT, "norcal"); os.makedirs(out, exist_ok=True); cats = jc.categories(root)
    for run in RUNS:
        for fo in models:
            os.chdir(os.path.join(SEEDS_WORK, run, "weights")); f = None
            for split in ("valid", "test"):
                js, imdir = jc.split_paths(root, split); ims = sorted(jc.load_json(js)["images"], key=lambda x: x["id"])
                for g in gammas:
                    p = os.path.join(out, f"{run}_{fo}_{split}_g{g:.2f}.json")
                    if os.path.exists(p): continue
                    if f is None: f = make_predictor(fo, cats, run_dir_of(run, fo))
                    W_SCORE["w"] = class_weights(root, g, fo, getattr(f, "label_offset", None)) if g > 0 else None
                    t0 = time.time(); jc.save_json(predict_dir(f, ims, imdir), p); W_SCORE["w"] = None
                    print(f"norcal {run} {fo} {split} gamma {g:.2f}: {time.time() - t0:.0f}s", flush=True)
            del f; torch.cuda.empty_cache()


def gt_crops(root, split, ctx=0.1):
    from PIL import Image
    js, imdir = jc.split_paths(root, split); d = jc.load_json(js); ims = {i["id"]: i for i in d["images"]}
    for a in d["annotations"]:
        im = ims[a["image_id"]]; x, y, w, h = a["bbox"]
        x0, y0 = max(0, x - ctx * w), max(0, y - ctx * h); x1, y1 = min(im["width"], x + w * (1 + ctx)), min(im["height"], y + h * (1 + ctx))
        yield os.path.join(imdir, im["file_name"]), (x0, y0, max(x1, x0 + 2), max(y1, y0 + 2)), a["category_id"]


def task_probe(root):
    from PIL import Image
    import torchvision, torchvision.transforms as T
    out = os.path.join(OUT, "probe"); os.makedirs(out, exist_ok=True); dev = torch.device("cuda", 0)
    tf = T.Compose([T.Resize((224, 224)), T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    tf01 = T.Compose([T.Resize((224, 224)), T.ToTensor()])           # YOLO expects 0..1 without normalisation

    def dinov2():
        from transformers import AutoModel
        m = AutoModel.from_pretrained("facebook/dinov2-small").to(dev).eval()
        return lambda x: m(pixel_values=x).pooler_output, tf

    def resnet50():
        m = torchvision.models.resnet50(weights="IMAGENET1K_V2"); m.fc = torch.nn.Identity(); m = m.to(dev).eval()
        return m, tf

    def hgnetv2():
        from transformers import DFineForObjectDetection
        m = DFineForObjectDetection.from_pretrained("ustc-community/dfine-medium-coco").model.backbone.to(dev).eval()

        def fwd(x):
            fm = m(x, torch.ones(x.shape[0], x.shape[2], x.shape[3], dtype=torch.long, device=x.device))
            last = fm[-1][0] if isinstance(fm[-1], (tuple, list)) else fm[-1]
            return last.mean((2, 3))
        return fwd, tf

    def yolo26m():
        from ultralytics import YOLO
        seq = YOLO(os.path.join(REF_WORK, "weights", "yolo26m.pt")).model.model.to(dev).float().eval()
        layers = [l for l in seq][:11]
        assert all(l.f == -1 for l in layers), [l.f for l in layers]

        def fwd(x):
            for l in layers: x = l(x)
            return x.mean((2, 3))
        return fwd, tf01

    def deimv2():                       # ViT-Tiny+ (distilled from DINOv3-S) + STAs of the COCO DEIMv2-M checkpoint
        import jedi_deimv2_export as dx
        cwd = os.getcwd(); os.chdir(dx.REPO); sys.path.insert(0, dx.REPO)
        from engine.core import YAMLConfig
        m = YAMLConfig(dx.CFG).model; os.chdir(cwd)
        sd = torch.load(os.path.expanduser("~/Jedi/work_deimv2/ckpt/deimv2_dinov3_m_coco_hf.pth"), map_location="cpu")["model"]
        m.backbone.load_state_dict({k[9:]: v for k, v in sd.items() if k.startswith("backbone.")}, strict=True)
        bb = m.backbone.to(dev).eval()
        return lambda x: bb(x)[-1].mean((2, 3)), tf

    feats = {}
    for name, build in (("DINOv2 ViT-S/14", dinov2), ("ResNet-50 (IN-1k)", resnet50), ("HGNetv2-B2 (D-FINE-M, COCO)", hgnetv2),
                        ("YOLO26m backbone (COCO)", yolo26m), ("ViT-Tiny+ DINOv3-distilled (DEIMv2-M, COCO)", deimv2)):
        p = os.path.join(out, f"feat_{name.split()[0]}.npz")
        if not os.path.exists(p):
            fwd, t = build(); res = {}
            for split in ("train", "test"):
                X, Y, batch = [], [], []
                crops = list(gt_crops(root, split))
                for k, (path, box, c) in enumerate(crops):
                    batch.append(t(Image.open(path).convert("RGB").crop(box))); Y.append(c)
                    if len(batch) == 128 or k == len(crops) - 1:
                        with torch.inference_mode():
                            X.append(fwd(torch.stack(batch).to(dev)).float().cpu().numpy())
                        batch = []
                res[split + "_X"], res[split + "_y"] = np.concatenate(X), np.array(Y)
            np.savez_compressed(p, **res); print("probe features", name, res["train_X"].shape, flush=True)
            torch.cuda.empty_cache()
        feats[name] = p
    jc.save_json(feats, os.path.join(out, "features.json"))


# ------------------------------------------------------------------------------------------- TensorRT
def task_trtbatch(root, models, batches=(8, 32)):
    from jedi_trt import TRTEngine, time_fn, build_trt_from_onnx, TRT_WORK
    out = os.path.join(OUT, "trtbatch"); os.makedirs(out, exist_ok=True)
    os.chdir(os.path.join(REF_WORK, "weights")); cats = jc.categories(root)
    for fo in models:
        p = os.path.join(out, f"{fo}.json")
        res = jc.load_json(p) if os.path.exists(p) else {"folder": fo, "model": MODELS[fo]["name"]}
        m = MODELS[fo]; d = os.path.join(TRT_WORK, fo, "batch"); os.makedirs(d, exist_ok=True)
        for B in batches:
            if str(B) in res: continue
            eng = os.path.join(d, f"fp16_b{B}.engine")
            try:
                if not os.path.exists(eng):
                    if m["kind"] == "ul":
                        from ultralytics import YOLO, RTDETR
                        pt = os.path.join(REF_WORK, "runs", fo, "weights", "best.pt")
                        o = (RTDETR if m["arch"] == "rtdetr" else YOLO)(pt).export(format="engine", half=True, imgsz=640, batch=B,
                                                                                    device=0, workspace=8, simplify=True, verbose=False)
                        os.replace(o, eng)
                    elif m["kind"] == "rf":
                        import rfdetr
                        r = getattr(rfdetr, m["key"])(pretrain_weights=os.path.join(REF_WORK, "runs", fo, "checkpoint_best_total.pth"), resolution=576)
                        od = os.path.join(d, f"rf_b{B}"); os.makedirs(od, exist_ok=True)
                        r.export(output_dir=od, format="tensorrt", fp16=True, batch_size=B, verbose=False)
                        os.replace((glob.glob(os.path.join(od, "*.trt")) + glob.glob(os.path.join(od, "*.engine")))[0], eng)
                    elif m["kind"] == "deimv2":
                        import jedi_deimv2_export as dx
                        model, _ = dx.build(os.path.join(REF_WORK, "runs", fo, "best.pth"), torch.device("cuda", 0))
                        from jedi_trt import dv2_keep_fp32
                        onnx = os.path.join(d, f"model_b{B}.onnx"); dx.export_onnx(model, onnx, batch=B)
                        build_trt_from_onnx(onnx, eng, True, keep_fp32=dv2_keep_fp32)
                    else:
                        import train_det as td
                        adapter = td.build_adapter(m["key"], cats); model = adapter.build()
                        model.load_state_dict(torch.load(os.path.join(REF_WORK, "runs", fo, "best.pth"), map_location="cpu"))
                        model = model.cuda().eval()

                        class Net(torch.nn.Module):
                            def __init__(self, mdl): super().__init__(); self.m = mdl
                            def forward(self, x):
                                o = self.m(pixel_values=x); return o.logits, o.pred_boxes
                        onnx = os.path.join(d, f"model_b{B}.onnx")
                        with torch.no_grad():
                            torch.onnx.export(Net(model).eval(), torch.rand(B, 3, 640, 640, device="cuda"), onnx, input_names=["pixel_values"],
                                              output_names=["logits", "pred_boxes"], opset_version=17, dynamo=False)
                        build_trt_from_onnx(onnx, eng, True)
                e = TRTEngine(eng); t = time_fn(e, f"{fo} TRT fp16 batch {B}")
                res[str(B)] = {"median_ms": t["median_ms"], "p95_ms": t["p95_ms"], "images_per_s": 1000 * B / t["median_ms"], "io": e.io}
                del e; torch.cuda.empty_cache(); jc.save_json(res, p)
            except Exception:
                import traceback; traceback.print_exc()


def task_rfmixed(root):
    import tensorrt as trt
    import rfdetr
    from PIL import Image
    from jedi_trt import TRTEngine, time_fn, TRT_WORK
    out = os.path.join(OUT, "rfmixed"); os.makedirs(out, exist_ok=True); F = "13_RF-DETR-M"
    onnx = os.path.join(TRT_WORK, F, "fp32", "rfdetr-medium.onnx"); run = os.path.join(REF_WORK, "runs", F)
    off = jc.load_json(os.path.join(run, "preds_valid_test.json"))["label_offset"]
    d = jc.load_json(jc.split_paths(root, "test")[0]); imdir = jc.split_paths(root, "test")[1]
    ims = sorted(d["images"], key=lambda x: x["id"]); gt = jc.sanitized_gt(root, "test", os.path.join(REF_WORK, "gt"))

    def build(path, keep):
        lg = trt.Logger(trt.Logger.WARNING); b = trt.Builder(lg); net = b.create_network(0); ps = trt.OnnxParser(net, lg)
        assert ps.parse(open(onnx, "rb").read())
        cfg = b.create_builder_config(); cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 8 << 30)
        cfg.set_flag(trt.BuilderFlag.FP16); cfg.set_flag(trt.BuilderFlag.OBEY_PRECISION_CONSTRAINTS); n_fp32 = 0
        for i in range(net.num_layers):
            L = net.get_layer(i)
            if L.type in (trt.LayerType.SHAPE, trt.LayerType.CONSTANT, trt.LayerType.SHUFFLE, trt.LayerType.GATHER,
                          trt.LayerType.SLICE, trt.LayerType.CONCATENATION, trt.LayerType.CAST):
                continue
            if any(L.get_output(j).dtype not in (trt.float32, trt.float16) for j in range(L.num_outputs)):
                continue
            if keep(L):
                L.precision = trt.float32; n_fp32 += 1
                for j in range(L.num_outputs):
                    if L.get_output(j).dtype in (trt.float32, trt.float16): L.set_output_type(j, trt.float32)
        open(path, "wb").write(bytes(b.build_serialized_network(net, cfg))); return n_fp32, net.num_layers

    LT = trt.LayerType
    variants = {
        "norm_softmax_reduce_fp32": lambda L: L.type in (LT.NORMALIZATION, LT.SOFTMAX, LT.REDUCE)
                                    or (L.type == LT.UNARY and str(L.name).lower().find("sqrt") >= 0),
        "decoder_fp32": lambda L: any(s in str(L.name).lower() for s in ("transformer", "decoder", "bbox_embed", "class_embed", "enc_out")),
        "backbone_fp32": lambda L: "backbone" in str(L.name).lower(),
    }

    class EngineNet(torch.nn.Module):
        def __init__(self, path): super().__init__(); self.e = TRTEngine(path)
        def forward(self, x):
            self.e.bufs["input"].copy_(x.float()); self.e()
            return self.e.bufs["dets"].clone(), self.e.bufs["labels"].clone()

    m = rfdetr.RFDETRMedium(pretrain_weights=os.path.join(run, "checkpoint_best_total.pth"), resolution=576)
    res = jc.load_json(os.path.join(out, "rfmixed.json")) if os.path.exists(os.path.join(out, "rfmixed.json")) else {}
    for name, keep in variants.items():
        if name in res: continue
        eng = os.path.join(out, f"{name}.engine")
        try:
            nf, nl = build(eng, keep)
            e = TRTEngine(eng); t = time_fn(e, f"rf {name}"); del e
            m.model.model = EngineNet(eng); preds = []
            for info in ims:
                dt = m.predict(Image.open(os.path.join(imdir, info["file_name"])).convert("RGB"), threshold=jc.SCORE_THR_EVAL)
                preds += jc.xyxy_to_coco(info["id"], np.asarray(dt.xyxy), np.asarray(dt.confidence), np.asarray(dt.class_id).astype(int) + off)
            st, _ = jc.coco_eval(gt, jc.clean_predictions(preds), quiet=True)
            res[name] = {"fp32_layers": nf, "layers": nl, "median_ms": t["median_ms"], "AP": st["AP"], "AP50": st["AP50"], "APs": st["APs"]}
            print(f"rfmixed {name}: {nf}/{nl} layers fp32, {t['median_ms']:.2f} ms, AP {st['AP']*100:.2f}", flush=True)
            jc.save_json(res, os.path.join(out, "rfmixed.json")); torch.cuda.empty_cache()
        except Exception:
            import traceback; traceback.print_exc()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("tasks", nargs="+")
    ap.add_argument("--models", nargs="*", default=None)
    a = ap.parse_args(); jc.WORK = REF_WORK; root = jc.find_dataset_root(); jc.limit_gpu_memory()
    for t in a.tasks:
        if t == "masked": task_masked(root, a.models or LEAD)
        elif t == "norcal": task_norcal(root, a.models or ["09_YOLO26m", "15_D-FINE-M-tuned", "13_RF-DETR-M"], (0.0, 0.25, 0.5, 0.75, 1.0))
        elif t == "probe": task_probe(root)
        elif t == "trtbatch": task_trtbatch(root, a.models or ["04_YOLOv8m", "06_YOLOv10m", "09_YOLO26m", "19_YOLO26l", "20_YOLO26x",
                                                                 "10_RT-DETR-L", "15_D-FINE-M-tuned", "13_RF-DETR-M"])
        elif t == "rfmixed": task_rfmixed(root)
        else: raise SystemExit(f"unknown task {t}")


if __name__ == "__main__":
    main()
