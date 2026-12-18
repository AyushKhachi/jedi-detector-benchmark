"""Re-evaluate test AP of every TensorRT engine that was evaluated through jedi_trt.TRTEngine, after the stream fix
(the engine now waits for the input copy queued on the default stream). Engines are reused; only accuracy is measured.
Output: ~/Jedi/Result/tensorrt/acc_streamfix.json
"""
import glob, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, torch
import jedi_common as jc
from jedi_trt import TRTEngine, WORK, TRT_WORK, OUT
from PIL import Image

P = os.path.join(OUT, "acc_streamfix.json")


def main():
    jc.WORK = WORK; root = jc.find_dataset_root(); os.chdir(os.path.join(WORK, "weights")); dev = torch.device("cuda", 0)
    js, imdir = jc.split_paths(root, "test"); ims = sorted(jc.load_json(js)["images"], key=lambda x: x["id"])
    gt = jc.sanitized_gt(root, "test", os.path.join(WORK, "gt"))
    res = jc.load_json(P) if os.path.exists(P) else {}

    def done(st, key):
        res[key] = {k: st[k] for k in ("AP", "AP50", "APs")}; jc.save_json(res, P)
        print(f"{key}: AP {st['AP']*100:.2f}", flush=True)

    # ---- DEIMv2-M
    import jedi_deimv2_export as dx
    F = "23_DEIMv2-M"; D = os.path.join(TRT_WORK, F)
    model, post = dx.build(os.path.join(WORK, "runs", F, "best.pth"), dev); tf = dx.transform()

    class EngNet:
        def __init__(self, path): self.e = TRTEngine(path)
        def __call__(self, x):
            self.e.bufs["images"].copy_(x.to(self.e.bufs["images"].dtype)); self.e()
            return {"pred_logits": self.e.bufs["pred_logits"].clone().float(), "pred_boxes": self.e.bufs["pred_boxes"].clone().float()}
    for tag, eng in (("dv2_trt_fp32_tf32", "model_fp32"), ("dv2_trt_fp16_tf32", "model_fp16"), ("dv2_fp32_notf32", "v_fp32_notf32"),
                     ("dv2_fp16_plain", "v_fp16_plain"), ("dv2_fp16_norm_fp32", "v_fp16_norm_fp32"), ("dv2_fp16_backbone_fp32", "v_fp16_backbone_fp32")):
        if tag in res or not os.path.exists(os.path.join(D, eng + ".engine")): continue
        mdl = EngNet(os.path.join(D, eng + ".engine")); preds = []
        with torch.no_grad():
            for info in ims:
                im = Image.open(os.path.join(imdir, info["file_name"])).convert("RGB")
                lab, box, sc = post(mdl(tf(im).unsqueeze(0).to(dev)), torch.tensor([[im.width, im.height]], dtype=torch.float32, device=dev))
                preds += jc.xyxy_to_coco(info["id"], box[0].float().cpu().numpy(), sc[0].float().cpu().numpy(), lab[0].cpu().numpy() + 1)
        done(jc.coco_eval(gt, jc.clean_predictions(preds), quiet=True)[0], tag); del mdl; torch.cuda.empty_cache()
    del model; torch.cuda.empty_cache()

    # ---- RF-DETR-M (rfdetr predict(); engine replaces the network)
    import rfdetr
    F = "13_RF-DETR-M"; run = os.path.join(WORK, "runs", F); off = jc.load_json(os.path.join(run, "preds_valid_test.json"))["label_offset"]

    class RFNet(torch.nn.Module):
        def __init__(self, path): super().__init__(); self.e = TRTEngine(path)
        def forward(self, x):
            self.e.bufs["input"].copy_(x.float()); self.e()
            return self.e.bufs["dets"].clone(), self.e.bufs["labels"].clone()
    m = rfdetr.RFDETRMedium(pretrain_weights=os.path.join(run, "checkpoint_best_total.pth"), resolution=576)
    rfeng = {"rf_trt_fp32": glob.glob(os.path.join(TRT_WORK, F, "fp32", "*.trt"))[0],
             "rf_trt_fp16": glob.glob(os.path.join(TRT_WORK, F, "fp16", "*.trt"))[0]}
    for v in ("norm_softmax_reduce_fp32", "decoder_fp32", "backbone_fp32"):
        rfeng[f"rf_mixed_{v}"] = os.path.join(os.path.expanduser("~/Jedi/Result/rev3/rfmixed"), f"{v}.engine")
    for tag, eng in rfeng.items():
        if tag in res: continue
        m.model.model = RFNet(eng); preds = []
        for info in ims:
            dt = m.predict(Image.open(os.path.join(imdir, info["file_name"])).convert("RGB"), threshold=jc.SCORE_THR_EVAL)
            preds += jc.xyxy_to_coco(info["id"], np.asarray(dt.xyxy), np.asarray(dt.confidence), np.asarray(dt.class_id).astype(int) + off)
        done(jc.coco_eval(gt, jc.clean_predictions(preds), quiet=True)[0], tag); torch.cuda.empty_cache()
    del m; torch.cuda.empty_cache()

    # ---- D-FINE-M (Transformers)
    import train_det as td
    from jedi_trt import MODELS
    F = "15_D-FINE-M-tuned"; cats = jc.categories(root); adapter = td.build_adapter(MODELS[F]["key"], cats); shape = (1, 3, 640, 640)

    class Out:
        def __init__(self, lg, bx): self.logits, self.pred_boxes = lg, bx

    class EngModel:
        def __init__(self, path): self.e = TRTEngine(path)
        def eval(self): return self
        def __call__(self, pixel_values, **kw):
            assert tuple(pixel_values.shape) == shape, pixel_values.shape
            self.e.bufs["pixel_values"].copy_(pixel_values.to(self.e.bufs["pixel_values"].dtype)); self.e()
            return Out(self.e.bufs["logits"].clone().float(), self.e.bufs["pred_boxes"].clone().float())
    for prec in ("fp32", "fp16"):
        tag = f"dfine_trt_{prec}"
        if tag in res: continue
        preds = jc.clean_predictions(td.predict_split(adapter, EngModel(os.path.join(TRT_WORK, F, f"model_{prec}.engine")), root, "test", dev, batch=1, workers=2))
        done(jc.coco_eval(gt, preds, quiet=True)[0], tag); torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
