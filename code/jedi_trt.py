"""
jedi_trt.py - TensorRT deployment latency for the Pareto-front detectors (+ RT-DETR-L), reference-run checkpoints.

For every model, on one quiet A100 (batch 1, fixed input shape):
  * graph latency (network only, input already on the GPU): PyTorch eager FP32, PyTorch eager FP16 (autocast),
    TensorRT FP32 and TensorRT FP16 engines, timed with CUDA events in several rounds (least disturbed round kept);
  * Ultralytics models also: end-to-end latency of the FP16 engine (pre-process + engine + post-process) on the same
    200 test images used in the paper, and test-set COCO AP of the FP16 engine vs the PyTorch checkpoint run through
    the same validator settings (square 640 letterbox, batch 1), to show FP16 does not cost accuracy.

    python jedi_trt.py [--models 04_YOLOv8m 06_YOLOv10m 09_YOLO26m 10_RT-DETR-L 13_RF-DETR-M]
"""
import argparse, glob, json, os, shutil, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import torch
import jedi_common as jc

WORK = os.path.expanduser("~/Jedi/work")
TRT_WORK = os.path.expanduser("~/Jedi/work_trt")
OUT = os.path.expanduser("~/Jedi/Result/tensorrt")
MODELS = {m["folder"]: m for m in jc.load_json(os.path.join(HERE, "models.json"))}
DEFAULT = ["04_YOLOv8m", "06_YOLOv10m", "09_YOLO26m", "10_RT-DETR-L", "13_RF-DETR-M"]
ROUNDS, ITERS, WARMUP, GAP = 5, 500, 100, 10


def time_fn(fn, label):
    """Median / mean / p95 latency (ms) of fn() measured with CUDA events; best of ROUNDS rounds."""
    for _ in range(WARMUP):
        fn()
    torch.cuda.synchronize(); rounds = []
    for r in range(ROUNDS):
        if r: time.sleep(GAP)
        ts = []
        for _ in range(ITERS):
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); fn(); b.record(); b.synchronize(); ts.append(a.elapsed_time(b))
        ts = np.array(ts)
        rounds.append({"median_ms": float(np.median(ts)), "mean_ms": float(ts.mean()), "p95_ms": float(np.percentile(ts, 95))})
    best = min(rounds, key=lambda d: d["median_ms"])
    print(f"  [{label}] median {best['median_ms']:.2f} ms (round medians " +
          " ".join(f"{d['median_ms']:.2f}" for d in rounds) + ")", flush=True)
    return {**best, "fps": 1000 / best["mean_ms"], "rounds": rounds}


class TRTEngine:
    """Minimal TensorRT 10 runner with torch-allocated I/O buffers (handles Ultralytics' metadata header)."""

    def __init__(self, path):
        import tensorrt as trt
        self.logger = trt.Logger(trt.Logger.WARNING); rt = trt.Runtime(self.logger)
        blob = open(path, "rb").read(); eng = None
        try:
            meta_len = int.from_bytes(blob[:4], "little")
            json.loads(blob[4:4 + meta_len].decode("utf-8"))            # Ultralytics: <len><json metadata><engine>
            eng = rt.deserialize_cuda_engine(blob[4 + meta_len:])
        except Exception:
            pass
        self.engine = eng or rt.deserialize_cuda_engine(blob)
        assert self.engine is not None, f"could not deserialise {path}"
        self.ctx = self.engine.create_execution_context(); self.stream = torch.cuda.Stream(); self.bufs = {}
        for i in range(self.engine.num_io_tensors):
            n = self.engine.get_tensor_name(i); shape = tuple(self.ctx.get_tensor_shape(n))
            dt = torch.from_numpy(np.empty(0, dtype=trt.nptype(self.engine.get_tensor_dtype(n)))).dtype
            mode = self.engine.get_tensor_mode(n)
            t = (torch.rand(shape, device="cuda") if mode == trt.TensorIOMode.INPUT else torch.empty(shape, device="cuda")).to(dt)
            self.bufs[n] = t; self.ctx.set_tensor_address(n, t.data_ptr())
        self.io = {n: (tuple(t.shape), str(t.dtype)) for n, t in self.bufs.items()}

    def __call__(self):
        # the engine runs on its own stream: wait for work queued on the current (default) stream first, e.g. the
        # copy of the next image into the input buffer; without this the engine could read a partly written input.
        self.stream.wait_stream(torch.cuda.current_stream())
        self.ctx.execute_async_v3(self.stream.cuda_stream); self.stream.synchronize()


def torch_graph(net, shape):
    x = torch.rand(shape, device="cuda")

    def fp32():
        with torch.inference_mode():
            net(x)

    def fp16():
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            net(x)
    return fp32, fp16


def ultralytics_model(folder):
    from ultralytics import YOLO, RTDETR
    m = MODELS[folder]; Cls = RTDETR if m["arch"] == "rtdetr" else YOLO
    d = os.path.join(TRT_WORK, folder); os.makedirs(d, exist_ok=True)
    return Cls, d


def ul_val_ap(Cls, weights, root, yaml_path, cat_ids, tag, d, **kw):
    v = Cls(weights).val(data=yaml_path, split="test", imgsz=640, batch=1, conf=jc.SCORE_THR_EVAL, iou=0.7,
                         max_det=jc.MAX_DETS, device=0, save_json=True, plots=False, rect=False,
                         project=d, name=f"val_{tag}", exist_ok=True, verbose=False, **kw)
    preds = jc.clean_predictions(jc.ultralytics_json_to_coco(os.path.join(str(v.save_dir), "predictions.json"), root, "test", cat_ids))
    stats, _ = jc.coco_eval(jc.sanitized_gt(root, "test", os.path.join(WORK, "gt")), preds, quiet=True)
    print(f"  [{tag}] test AP {stats['AP']*100:.2f} AP50 {stats['AP50']*100:.2f}", flush=True)
    return {k: stats[k] for k in ("AP", "AP50", "APs")}


def run_ul(folder, root, res):
    Cls, d = ultralytics_model(folder)
    src = os.path.join(WORK, "runs", folder, "weights", "best.pt"); pt = os.path.join(d, "best.pt")
    if not os.path.exists(pt): shutil.copy(src, pt)
    yaml_path = os.path.join(WORK, "yolo_data", "data.yaml"); cat_ids = [c["id"] for c in jc.categories(root)]
    shape = (1, 3, 640, 640); res["input"] = "1x3x640x640"
    engines = {}
    for prec, half in (("fp32", False), ("fp16", True)):
        e = os.path.join(d, f"best_{prec}.engine")
        if not os.path.exists(e):
            out = Cls(pt).export(format="engine", half=half, imgsz=640, batch=1, device=0, workspace=8, simplify=True, verbose=False)
            shutil.move(out, e)
        engines[prec] = e
    net = Cls(pt).model.float().cuda().eval()
    f32, f16 = torch_graph(net, shape)
    res["graph"] = {"torch_fp32": time_fn(f32, "torch fp32"), "torch_fp16": time_fn(f16, "torch fp16 autocast")}
    del net; torch.cuda.empty_cache()
    for prec, e in engines.items():
        eng = TRTEngine(e); res.setdefault("io", {})[prec] = eng.io
        res["graph"][f"trt_{prec}"] = time_fn(eng, f"TensorRT {prec}"); del eng; torch.cuda.empty_cache()
    # end-to-end (same protocol as the paper: 200 test images, batch 1, conf 0.25)
    bench = [np.array(im)[:, :, ::-1].copy() for im in jc.load_benchmark_images(root)]
    os.environ["JEDI_LAT_ROUNDS"] = "5"
    m16 = Cls(engines["fp16"])
    res["end_to_end_trt_fp16"] = jc.benchmark_latency(
        lambda im: m16.predict(im, imgsz=640, conf=0.25, iou=0.7, device=0, verbose=False, half=True), bench, label="e2e trt fp16")
    del m16
    mpt = Cls(pt)
    res["end_to_end_torch_fp32_square"] = jc.benchmark_latency(
        lambda im: mpt.predict(im, imgsz=640, conf=0.25, iou=0.7, device=0, verbose=False), bench, label="e2e torch fp32")
    del mpt; torch.cuda.empty_cache()
    res["accuracy_test"] = {"torch_fp32": ul_val_ap(Cls, pt, root, yaml_path, cat_ids, "torch_fp32", d),
                            "trt_fp16": ul_val_ap(Cls, engines["fp16"], root, yaml_path, cat_ids, "trt_fp16", d, half=True)}


def run_rf(folder, root, res):
    import rfdetr
    m = MODELS[folder]; d = os.path.join(TRT_WORK, folder); os.makedirs(d, exist_ok=True)
    best = os.path.join(WORK, "runs", folder, "checkpoint_best_total.pth"); RES = 576
    res["input"] = f"1x3x{RES}x{RES}"
    engines = {}
    for prec, fp16 in (("fp32", False), ("fp16", True)):
        pd_ = os.path.join(d, prec); os.makedirs(pd_, exist_ok=True)
        found = glob.glob(os.path.join(pd_, "*.trt")) + glob.glob(os.path.join(pd_, "*.engine"))
        if not found:
            r = getattr(rfdetr, m["key"])(pretrain_weights=best, resolution=RES)
            r.export(output_dir=pd_, format="tensorrt", fp16=fp16, batch_size=1, verbose=False)
            found = glob.glob(os.path.join(pd_, "*.trt")) + glob.glob(os.path.join(pd_, "*.engine"))
        assert found, f"no engine written in {pd_}: {os.listdir(pd_)}"
        engines[prec] = found[0]
    r = getattr(rfdetr, m["key"])(pretrain_weights=best, resolution=RES); net = None
    for path in ("model.model", "model", "model.model.model"):
        o = r
        try:
            for p in path.split("."): o = getattr(o, p)
        except AttributeError:
            continue
        if isinstance(o, torch.nn.Module): net = o; break
    net = net.cuda().eval()
    f32, f16 = torch_graph(net, (1, 3, RES, RES))
    res["graph"] = {"torch_fp32": time_fn(f32, "torch fp32"), "torch_fp16": time_fn(f16, "torch fp16 autocast")}
    del net, r; torch.cuda.empty_cache()
    for prec, e in engines.items():
        eng = TRTEngine(e); res.setdefault("io", {})[prec] = eng.io
        res["graph"][f"trt_{prec}"] = time_fn(eng, f"TensorRT {prec}"); del eng; torch.cuda.empty_cache()


def build_trt_from_onnx(onnx_path, engine_path, fp16, tf32=True, keep_fp32=None):
    """tf32=False clears TensorRT's default TF32 flag (needed for DEIMv2-M: its DINOv3 ViT loses ~25 AP with TF32);
    keep_fp32(layer) -> True pins that layer to FP32 in an FP16 engine (OBEY_PRECISION_CONSTRAINTS)."""
    import tensorrt as trt
    logger = trt.Logger(trt.Logger.WARNING); b = trt.Builder(logger)
    net = b.create_network(0); parser = trt.OnnxParser(net, logger)
    with open(onnx_path, "rb") as f:
        if not parser.parse(f.read()):
            raise RuntimeError("ONNX parse failed: " + "; ".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    cfg = b.create_builder_config(); cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 8 << 30)
    if fp16: cfg.set_flag(trt.BuilderFlag.FP16)
    if not tf32: cfg.clear_flag(trt.BuilderFlag.TF32)
    if keep_fp32 is not None:
        cfg.set_flag(trt.BuilderFlag.OBEY_PRECISION_CONSTRAINTS); skip = (trt.LayerType.SHAPE, trt.LayerType.CONSTANT,
            trt.LayerType.SHUFFLE, trt.LayerType.GATHER, trt.LayerType.SLICE, trt.LayerType.CONCATENATION, trt.LayerType.CAST)
        for i in range(net.num_layers):
            L = net.get_layer(i)
            if L.type in skip or any(L.get_output(j).dtype not in (trt.float32, trt.float16) for j in range(L.num_outputs)):
                continue
            if keep_fp32(L):
                L.precision = trt.float32
                for j in range(L.num_outputs): L.set_output_type(j, trt.float32)
    ser = b.build_serialized_network(net, cfg)
    assert ser is not None, "engine build failed"
    open(engine_path, "wb").write(bytes(ser))


def run_hf(folder, root, res):
    """D-FINE-M (Transformers): ONNX export of the network (pixel_values -> logits, pred_boxes), TensorRT engines,
    graph timing, and test AP with the engine in place of the network (same pre/post-processing as the benchmark)."""
    import train_det as td
    m = MODELS[folder]; d = os.path.join(TRT_WORK, folder); os.makedirs(d, exist_ok=True)
    cats = jc.categories(root); adapter = td.build_adapter(m["key"], cats); model = adapter.build()
    model.load_state_dict(torch.load(os.path.join(WORK, "runs", folder, "best.pth"), map_location="cpu"))
    model = model.cuda().eval(); RES = 640; shape = (1, 3, RES, RES); res["input"] = f"1x3x{RES}x{RES}"

    class Net(torch.nn.Module):
        def __init__(self, mdl): super().__init__(); self.m = mdl
        def forward(self, x):
            o = self.m(pixel_values=x); return o.logits, o.pred_boxes
    net = Net(model).eval()
    onnx_path = os.path.join(d, "model.onnx")
    if not os.path.exists(onnx_path):
        with torch.no_grad():
            torch.onnx.export(net, torch.rand(shape, device="cuda"), onnx_path, input_names=["pixel_values"],
                              output_names=["logits", "pred_boxes"], opset_version=17, dynamo=False)
    engines = {}
    for prec in ("fp32", "fp16"):
        e = os.path.join(d, f"model_{prec}.engine")
        if not os.path.exists(e): build_trt_from_onnx(onnx_path, e, prec == "fp16")
        engines[prec] = e
    f32, f16 = torch_graph(net, shape)
    res["graph"] = {"torch_fp32": time_fn(f32, "torch fp32"), "torch_fp16": time_fn(f16, "torch fp16 autocast")}
    for prec, e in engines.items():
        eng = TRTEngine(e); res.setdefault("io", {})[prec] = eng.io
        res["graph"][f"trt_{prec}"] = time_fn(eng, f"TensorRT {prec}"); del eng; torch.cuda.empty_cache()

    class Out:  # what post_process_object_detection needs
        def __init__(self, lg, bx): self.logits, self.pred_boxes = lg, bx

    class EngModel:
        def __init__(self, path): self.e = TRTEngine(path)
        def eval(self): return self
        def __call__(self, pixel_values, **kw):
            assert tuple(pixel_values.shape) == shape, pixel_values.shape
            self.e.bufs["pixel_values"].copy_(pixel_values.to(self.e.bufs["pixel_values"].dtype)); self.e()
            return Out(self.e.bufs["logits"].clone().float(), self.e.bufs["pred_boxes"].clone().float())
    gt = jc.sanitized_gt(root, "test", os.path.join(WORK, "gt")); dev = torch.device("cuda", 0); acc = {}
    for tag, mdl in (("torch_fp32", model), ("trt_fp32", EngModel(engines["fp32"])), ("trt_fp16", EngModel(engines["fp16"]))):
        preds = jc.clean_predictions(td.predict_split(adapter, mdl, root, "test", dev, batch=1, workers=2))
        st, _ = jc.coco_eval(gt, preds, quiet=True); acc[tag] = {k: st[k] for k in ("AP", "AP50", "APs")}
        print(f"  [{tag}] test AP {st['AP']*100:.2f}", flush=True)
    res["accuracy_test"] = acc


def dv2_keep_fp32(L):
    """DEIMv2-M FP16 engines: keep normalisation, softmax, reductions and Pow/Sqrt/Erf in FP32 (FP16 layernorm after
    self-attention overflows; a plain FP16 engine reaches only 18.5 test AP, this one 56.8 vs 56.9 in PyTorch)."""
    import tensorrt as trt
    LT = trt.LayerType
    return L.type in (LT.NORMALIZATION, LT.SOFTMAX, LT.REDUCE) or any(t in str(L.name) for t in ("Pow", "Sqrt", "Erf"))


def run_deimv2(folder, root, res):
    """DEIMv2-M (official repo): ONNX export of the deployed network (images -> pred_logits, pred_boxes), TensorRT engines,
    graph timing, and test AP with the engine in place of the network (DEIMv2 pre- and post-processing unchanged)."""
    import jedi_deimv2_export as dx
    from PIL import Image
    d = os.path.join(TRT_WORK, folder); os.makedirs(d, exist_ok=True); dev = torch.device("cuda", 0)
    model, post = dx.build(os.path.join(WORK, "runs", folder, "best.pth"), dev)
    shape = (1, 3, dx.SIZE, dx.SIZE); res["input"] = f"1x3x{dx.SIZE}x{dx.SIZE}"
    onnx_path = os.path.join(d, "model.onnx")
    if not os.path.exists(onnx_path): dx.export_onnx(model, onnx_path)
    engines = {}
    for prec in ("fp32", "fp16"):
        e = os.path.join(d, f"model_{prec}.engine")
        if not os.path.exists(e): build_trt_from_onnx(onnx_path, e, prec == "fp16", keep_fp32=dv2_keep_fp32 if prec == "fp16" else None)
        engines[prec] = e
    net = dx.OnnxNet(model).eval(); f32, f16 = torch_graph(net, shape)
    res["graph"] = {"torch_fp32": time_fn(f32, "torch fp32"), "torch_fp16": time_fn(f16, "torch fp16 autocast")}
    for prec, e in engines.items():
        eng = TRTEngine(e); res.setdefault("io", {})[prec] = eng.io
        res["graph"][f"trt_{prec}"] = time_fn(eng, f"TensorRT {prec}"); del eng; torch.cuda.empty_cache()

    class EngNet:
        def __init__(self, path): self.e = TRTEngine(path)
        def __call__(self, x):
            self.e.bufs["images"].copy_(x.to(self.e.bufs["images"].dtype)); self.e()
            return {"pred_logits": self.e.bufs["pred_logits"].clone().float(), "pred_boxes": self.e.bufs["pred_boxes"].clone().float()}
    js, imdir = jc.split_paths(root, "test"); ims = sorted(jc.load_json(js)["images"], key=lambda x: x["id"])
    gt = jc.sanitized_gt(root, "test", os.path.join(WORK, "gt")); tf = dx.transform(); acc = {}
    for tag, mdl in (("torch_fp32", model), ("trt_fp32", EngNet(engines["fp32"])), ("trt_fp16", EngNet(engines["fp16"]))):
        preds = []
        with torch.no_grad():
            for info in ims:
                im = Image.open(os.path.join(imdir, info["file_name"])).convert("RGB")
                lab, box, sc = post(mdl(tf(im).unsqueeze(0).to(dev)), torch.tensor([[im.width, im.height]], dtype=torch.float32, device=dev))
                preds += jc.xyxy_to_coco(info["id"], box[0].float().cpu().numpy(), sc[0].float().cpu().numpy(), lab[0].cpu().numpy() + 1)
        st, _ = jc.coco_eval(gt, jc.clean_predictions(preds), quiet=True); acc[tag] = {k: st[k] for k in ("AP", "AP50", "APs")}
        print(f"  [{tag}] test AP {st['AP']*100:.2f}", flush=True)
    res["accuracy_test"] = acc


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--models", nargs="+", default=DEFAULT); a = ap.parse_args()
    jc.WORK = WORK; os.makedirs(OUT, exist_ok=True); root = jc.find_dataset_root()
    os.chdir(os.path.join(WORK, "weights"))
    import tensorrt
    for f in a.models:
        p = os.path.join(OUT, f"{f}.json")
        if os.path.exists(p):
            print("cached", p); continue
        print(f"=== {f} ===", flush=True)
        res = {"model": MODELS[f]["name"], "folder": f, "tensorrt": tensorrt.__version__, "torch": torch.__version__,
               "gpu": torch.cuda.get_device_name(0), "gpu_load_before": jc.gpu_load_snapshot()}
        try:
            {"rf": run_rf, "hf": run_hf, "deimv2": run_deimv2}.get(MODELS[f]["kind"], run_ul)(f, root, res)
            jc.save_json(res, p)
        except Exception:
            import traceback; traceback.print_exc()
    rows = []
    for f in a.models:
        p = os.path.join(OUT, f"{f}.json")
        if not os.path.exists(p): continue
        r = jc.load_json(p); g = r["graph"]
        row = {"model": r["model"], "input": r["input"], **{f"{k}_ms": round(v["median_ms"], 2) for k, v in g.items()},
               "speedup_trt16_vs_torch32": round(g["torch_fp32"]["median_ms"] / g["trt_fp16"]["median_ms"], 2)}
        if "accuracy_test" in r and "trt_fp16" in r["accuracy_test"]:
            row["AP_trt_fp16"] = round(r["accuracy_test"]["trt_fp16"]["AP"] * 100, 2)
            if "torch_fp32" in r["accuracy_test"]: row["AP_torch_fp32"] = round(r["accuracy_test"]["torch_fp32"]["AP"] * 100, 2)
        if "end_to_end_trt_fp16" in r:
            row["e2e_trt_fp16_ms"] = round(r["end_to_end_trt_fp16"]["latency_ms_mean"], 2)
            row["e2e_torch_fp32_ms"] = round(r["end_to_end_torch_fp32_square"]["latency_ms_mean"], 2)
            row["AP_torch_fp32"] = round(r["accuracy_test"]["torch_fp32"]["AP"] * 100, 2)
            row["AP_trt_fp16"] = round(r["accuracy_test"]["trt_fp16"]["AP"] * 100, 2)
        rows.append(row)
    import pandas as pd
    df = pd.DataFrame(rows); df.to_csv(os.path.join(OUT, "tensorrt_latency.csv"), index=False); print(df.to_string(index=False))


if __name__ == "__main__":
    main()
