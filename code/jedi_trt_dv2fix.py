"""DEIMv2-M TensorRT: TF32-free FP32 engine plus FP16 variants (plain / norm+softmax+reduce in FP32 / backbone in FP32).

Polygraphy (job dv2_trtdbg) showed that TensorRT's default TF32 math breaks the DINOv3 ViT-Tiny+ backbone (TRT FP32 test
AP 31.8 vs 56.9 in PyTorch), while an engine built with TF32 cleared matches ONNX Runtime. For each variant this script
reports graph latency (batch 1) and test AP with the engine in place of the network, then times batch 8 and 32 engines
of the fastest FP16 variant whose AP is within 0.5 of PyTorch FP32.
Output: ~/Jedi/Result/tensorrt/dv2fix/dv2fix.json
"""
import os, sys, json
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import jedi_common as jc
from jedi_trt import TRTEngine, time_fn, build_trt_from_onnx, TRT_WORK, WORK, OUT
import jedi_deimv2_export as dx
import tensorrt as trt
from PIL import Image

F = "23_DEIMv2-M"; D = os.path.join(TRT_WORK, F); OD = os.path.join(OUT, "dv2fix"); os.makedirs(OD, exist_ok=True)
JS = os.path.join(OD, "dv2fix.json")
LT = trt.LayerType
VARIANTS = {   # name -> (fp16, keep_fp32)
    "fp32_notf32": (False, None),
    "fp16_plain": (True, None),
    "fp16_norm_fp32": (True, lambda L: L.type in (LT.NORMALIZATION, LT.SOFTMAX, LT.REDUCE)
                       or any(s in str(L.name) for s in ("Pow", "Sqrt", "Erf"))),
    "fp16_backbone_fp32": (True, lambda L: "/backbone/" in str(L.name)),
}


def main():
    jc.WORK = WORK; root = jc.find_dataset_root(); dev = torch.device("cuda", 0)
    os.chdir(os.path.join(WORK, "weights"))
    model, post = dx.build(os.path.join(WORK, "runs", F, "best.pth"), dev)
    onnx = os.path.join(D, "model.onnx"); assert os.path.exists(onnx)
    js, imdir = jc.split_paths(root, "test"); ims = sorted(jc.load_json(js)["images"], key=lambda x: x["id"])
    gt = jc.sanitized_gt(root, "test", os.path.join(WORK, "gt")); tf = dx.transform()
    res = jc.load_json(JS) if os.path.exists(JS) else {"gpu": torch.cuda.get_device_name(0), "tensorrt": trt.__version__}

    def evaluate(fn):
        preds = []
        with torch.no_grad():
            for info in ims:
                im = Image.open(os.path.join(imdir, info["file_name"])).convert("RGB")
                lab, box, sc = post(fn(tf(im).unsqueeze(0).to(dev)), torch.tensor([[im.width, im.height]], dtype=torch.float32, device=dev))
                preds += jc.xyxy_to_coco(info["id"], box[0].float().cpu().numpy(), sc[0].float().cpu().numpy(), lab[0].cpu().numpy() + 1)
        st, _ = jc.coco_eval(gt, jc.clean_predictions(preds), quiet=True)
        return {k: st[k] for k in ("AP", "AP50", "APs")}

    class EngNet:
        def __init__(self, path): self.e = TRTEngine(path)
        def __call__(self, x):
            self.e.bufs["images"].copy_(x.to(self.e.bufs["images"].dtype)); self.e()
            return {"pred_logits": self.e.bufs["pred_logits"].clone().float(), "pred_boxes": self.e.bufs["pred_boxes"].clone().float()}

    if "torch_fp32" not in res:
        res["torch_fp32"] = evaluate(model); print("torch fp32 AP", res["torch_fp32"]["AP"] * 100, flush=True); jc.save_json(res, JS)
    for name, (fp16, keep) in VARIANTS.items():
        if name in res: continue
        eng = os.path.join(D, f"v_{name}.engine")
        try:
            if not os.path.exists(eng): build_trt_from_onnx(onnx, eng, fp16, tf32=False, keep_fp32=keep)
            e = EngNet(eng); t = time_fn(e.e, f"dv2 {name}")
            acc = evaluate(e); del e; torch.cuda.empty_cache()
            res[name] = {"median_ms": t["median_ms"], "p95_ms": t["p95_ms"], **acc}
            print(f"{name}: {t['median_ms']:.2f} ms, AP {acc['AP']*100:.2f}", flush=True); jc.save_json(res, JS)
        except Exception:
            import traceback; traceback.print_exc()
    ref = res["torch_fp32"]["AP"]
    ok = [n for n in VARIANTS if n.startswith("fp16") and n in res and res[n]["AP"] >= ref - 0.005]
    best = min(ok, key=lambda n: res[n]["median_ms"]) if ok else "fp32_notf32"
    res["batch_variant"] = best; print("batch variant", best, flush=True)
    fp16, keep = VARIANTS[best]
    for B in (8, 32):
        k = f"batch{B}"
        if k in res and res[k].get("variant") == best: continue
        eng = os.path.join(D, "batch", f"{best}_b{B}.engine"); ob = os.path.join(D, "batch", f"model_b{B}.onnx")
        try:
            if not os.path.exists(ob): dx.export_onnx(model, ob, batch=B)
            if not os.path.exists(eng): build_trt_from_onnx(ob, eng, fp16, tf32=False, keep_fp32=keep)
            e = TRTEngine(eng); t = time_fn(e, f"dv2 {best} batch {B}"); del e; torch.cuda.empty_cache()
            res[k] = {"variant": best, "median_ms": t["median_ms"], "p95_ms": t["p95_ms"], "images_per_s": 1000 * B / t["median_ms"]}
            print(f"batch {B}: {t['median_ms']:.2f} ms, {1000*B/t['median_ms']:.0f} img/s", flush=True); jc.save_json(res, JS)
        except Exception:
            import traceback; traceback.print_exc()


if __name__ == "__main__":
    main()
