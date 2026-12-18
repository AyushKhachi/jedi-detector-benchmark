"""Test-set AP of the RF-DETR-M TensorRT FP16 engine vs the PyTorch model, both through rfdetr's own predict()
pre/post-processing (the engine replaces the network only). Batch 1, score threshold 0.001."""
import glob, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, torch
import jedi_common as jc
from jedi_trt import TRTEngine, WORK, TRT_WORK, OUT

jc.WORK = WORK; root = jc.find_dataset_root(); os.chdir(os.path.join(WORK, "weights"))
import rfdetr
from PIL import Image
F = "13_RF-DETR-M"; run = os.path.join(WORK, "runs", F)
off = jc.load_json(os.path.join(run, "preds_valid_test.json"))["label_offset"]
d = jc.load_json(jc.split_paths(root, "test")[0]); imdir = jc.split_paths(root, "test")[1]
ims = sorted(d["images"], key=lambda x: x["id"]); gt = jc.sanitized_gt(root, "test", os.path.join(WORK, "gt"))


class EngineNet(torch.nn.Module):
    def __init__(self, path):
        super().__init__(); self.e = TRTEngine(path)

    def forward(self, x):
        self.e.bufs["input"].copy_(x.float()); self.e()
        return self.e.bufs["dets"].clone(), self.e.bufs["labels"].clone()


def evaluate(m, tag):
    preds = []
    for info in ims:
        dt = m.predict(Image.open(os.path.join(imdir, info["file_name"])).convert("RGB"), threshold=jc.SCORE_THR_EVAL)
        preds += jc.xyxy_to_coco(info["id"], np.asarray(dt.xyxy), np.asarray(dt.confidence), np.asarray(dt.class_id).astype(int) + off)
    stats, _ = jc.coco_eval(gt, jc.clean_predictions(preds), quiet=True)
    print(f"[{tag}] test AP {stats['AP']*100:.2f} AP50 {stats['AP50']*100:.2f} APs {stats['APs']*100:.2f}", flush=True)
    return {k: stats[k] for k in ("AP", "AP50", "APs")}


res = {}
m = rfdetr.RFDETRMedium(pretrain_weights=os.path.join(run, "checkpoint_best_total.pth"), resolution=576)
res["torch_fp32"] = evaluate(m, "torch fp32")
for prec in ("fp32", "fp16"):
    eng = glob.glob(os.path.join(TRT_WORK, F, prec, "*.trt"))[0]
    m.model.model = EngineNet(eng)
    res[f"trt_{prec}"] = evaluate(m, f"TensorRT {prec}")
p = os.path.join(OUT, f"{F}.json"); r = jc.load_json(p); r["accuracy_test"] = res; jc.save_json(r, p)
