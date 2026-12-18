"""Zero-shot open-vocabulary detection on the J-EDI test split (no training).

Models: Grounding DINO (tiny, base) and OWLv2 (base, ensemble), all from the Hugging Face cache.
Each image is prompted with the 20 category names. Per query, a score for every category is formed
(Grounding DINO: max sigmoid over the tokens of the category phrase; OWLv2: sigmoid of the class logit),
and the top 100 (query, category) pairs per image are kept. Evaluated with the benchmark's COCO protocol,
class-aware and class-agnostic (class-agnostic NMS at IoU 0.7, as in the class-agnostic analysis).

Output: ~/Jedi/Result/rev3/zeroshot/{model}_test.json (predictions) and zeroshot.json (metrics).
"""
import os, sys, json, time, argparse
import numpy as np, torch
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import jedi_common as jc
from jedi_review2_analysis import agnostic, coco_stats

OUT = os.path.expanduser("~/Jedi/Result/rev3/zeroshot")
PROMPT = {"coral/sea-anemone": "coral or sea anemone", "squat-lobster": "squat lobster", "sea-cucumber": "sea cucumber",
          "comb-jelly": "comb jelly", "sea-spider": "sea spider", "machine": "machine"}
MODELS = {"gdino-tiny": "IDEA-Research/grounding-dino-tiny", "gdino-base": "IDEA-Research/grounding-dino-base",
          "owlv2-base": "google/owlv2-base-patch16-ensemble",
          "megalodon": "FathomNet/megalodon-2024-yolov11"}     # single-class 'object' detector (YOLO11x): class-agnostic only
TOPK = 100


def phrases(cats):
    return [PROMPT.get(c["name"], c["name"].replace("-", " ")) for c in cats]


@torch.no_grad()
def run_gdino(repo, cats, ims, imdir, dev):
    from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
    proc = AutoProcessor.from_pretrained(repo); model = AutoModelForZeroShotObjectDetection.from_pretrained(repo).to(dev).eval()
    ph = phrases(cats); text = ". ".join(ph) + "."
    spans, pos = [], 0
    for p in ph:
        spans.append((pos, pos + len(p))); pos += len(p) + 2
    enc = proc.tokenizer(text, return_offsets_mapping=True)
    tok2cat = np.full(len(enc["input_ids"]), -1)
    for t, (a, b) in enumerate(enc["offset_mapping"]):
        if b <= a: continue
        for k, (s, e) in enumerate(spans):
            if a >= s and b <= e: tok2cat[t] = k
    assert all((tok2cat == k).any() for k in range(len(cats))), "category without tokens"
    P = []
    for n, im in enumerate(ims):
        img = Image.open(os.path.join(imdir, im["file_name"])).convert("RGB"); W, H = img.size
        inp = proc(images=img, text=text, return_tensors="pt").to(dev)
        out = model(**inp)
        lg = out.logits[0].sigmoid().float().cpu().numpy()                 # [Q, tokens]
        tc = np.full(lg.shape[1], -1); tc[:min(len(tok2cat), lg.shape[1])] = tok2cat[:lg.shape[1]]
        S = np.stack([lg[:, tc == k].max(1) for k in range(len(cats))], 1)   # [Q, C]
        bx = out.pred_boxes[0].float().cpu().numpy()                        # cx cy w h, normalised
        P += topk(im["id"], S, bx, W, H, W, H, cats)
        if n % 500 == 0: print(repo, n, flush=True)
    return P


@torch.no_grad()
def run_owl(repo, cats, ims, imdir, dev):
    from transformers import Owlv2Processor, Owlv2ForObjectDetection
    proc = Owlv2Processor.from_pretrained(repo); model = Owlv2ForObjectDetection.from_pretrained(repo).to(dev).eval()
    queries = [["a photo of a " + p for p in phrases(cats)]]
    P = []
    for n, im in enumerate(ims):
        img = Image.open(os.path.join(imdir, im["file_name"])).convert("RGB"); W, H = img.size
        inp = proc(text=queries, images=img, return_tensors="pt").to(dev)
        out = model(**inp)
        S = out.logits[0].sigmoid().float().cpu().numpy()                    # [Q, C]
        bx = out.pred_boxes[0].float().cpu().numpy()
        side = max(W, H)                                                     # OWLv2 pads to a square (bottom/right)
        P += topk(im["id"], S, bx, side, side, W, H, cats)
        if n % 500 == 0: print(repo, n, flush=True)
    return P


def topk(iid, S, bx, sw, sh, W, H, cats):
    flat = np.argsort(-S, axis=None)[:TOPK]; q, c = np.unravel_index(flat, S.shape); out = []
    for qi, ci in zip(q, c):
        cx, cy, w, h = bx[qi]; x0 = max(0., (cx - w / 2) * sw); y0 = max(0., (cy - h / 2) * sh)
        x1 = min(float(W), (cx + w / 2) * sw); y1 = min(float(H), (cy + h / 2) * sh)
        if x1 - x0 < 1 or y1 - y0 < 1: continue
        out.append({"image_id": iid, "category_id": cats[ci]["id"], "bbox": [x0, y0, x1 - x0, y1 - y0], "score": float(S[qi, ci])})
    return out


def run_megalodon(repo, cats, ims, imdir, dev):
    """FathomNet Megalodon: Ultralytics YOLO11x, one class. Same inference settings as our Ultralytics models
    (640 px, conf 0.001, IoU 0.7, up to 300 boxes); every box gets a placeholder category (only agnostic AP is used)."""
    from huggingface_hub import hf_hub_download
    from ultralytics import YOLO
    from PIL import Image
    net = YOLO(hf_hub_download(repo, "mbari-megalodon-yolo11x.pt")); out = []
    for k in range(0, len(ims), 16):
        chunk = ims[k:k + 16]
        pils = [Image.open(os.path.join(imdir, i["file_name"])).convert("RGB") for i in chunk]
        for info, r in zip(chunk, net.predict(pils, imgsz=640, conf=jc.SCORE_THR_EVAL, iou=0.7, max_det=300,
                                              device=0 if dev == "cuda" else "cpu", verbose=False)):
            b = r.boxes; xyxy = b.xyxy.cpu().numpy(); sc = b.conf.cpu().numpy()
            out += jc.xyxy_to_coco(info["id"], xyxy, sc, np.full(len(sc), cats[0]["id"]))
    return out


def evaluate(root, P):
    gpath = jc.sanitized_gt(root, "test", os.path.join(os.path.expanduser("~/Jedi/work"), "gt")); G = jc.load_json(gpath)
    st, _ = jc.coco_eval(gpath, jc.clean_predictions(P), quiet=True)
    g1, d1 = agnostic(G, P); s1 = coco_stats(g1, d1)
    return {"AP": 100 * st["AP"], "AP50": 100 * st["AP50"], "APs": 100 * st["APs"], "APm": 100 * st["APm"], "APl": 100 * st["APl"],
            "agnostic_AP": 100 * s1[0], "agnostic_AP50": 100 * s1[1], "agnostic_AR100": 100 * s1[8]}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("models", nargs="*", default=list(MODELS)); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(); os.makedirs(OUT, exist_ok=True)
    root = jc.find_dataset_root(); cats = jc.categories(root)
    gj, imdir = jc.split_paths(root, "test"); ims = jc.load_json(gj)["images"]
    if a.limit: ims = ims[:a.limit]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    mpath = os.path.join(OUT, "zeroshot.json"); M = jc.load_json(mpath) if os.path.exists(mpath) else {}
    for m in a.models:
        t0 = time.time(); fn = run_gdino if m.startswith("gdino") else run_megalodon if m == "megalodon" else run_owl
        P = fn(MODELS[m], cats, ims, imdir, dev); dt = time.time() - t0
        jc.save_json(P, os.path.join(OUT, f"{m}_test.json"))
        if a.limit: print(m, len(P), "dets", f"{dt:.0f}s"); continue
        ev = evaluate(root, P)
        if m == "megalodon": ev = {k: v for k, v in ev.items() if k.startswith("agnostic")}   # class-aware AP undefined
        M[m] = {**ev, "repo": MODELS[m], "seconds": dt, "images": len(ims)}
        print(m, {k: round(v, 2) if isinstance(v, float) else v for k, v in M[m].items()}, flush=True)
        jc.save_json(M, mpath)


if __name__ == "__main__":
    main()
