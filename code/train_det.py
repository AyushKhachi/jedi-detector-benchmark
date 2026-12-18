"""
train_det.py - multi-GPU (DDP) fine-tuning of torchvision and Hugging Face detectors on J-EDI.

  torchrun --nproc_per_node=2 train_det.py --model fasterrcnn --out /kaggle/working/run

Models: fasterrcnn | retinanet | fcos  (torchvision, COCO-pretrained, SGD recipe)
        fasterrcnn_tuned | retinanet_tuned | fcos_tuned  (same checkpoints, 36 ep, strong augmentation, EMA)
        deformable_detr | dfine_m      (transformers, COCO-pretrained, AdamW recipe)
        deformable_detr_tuned | dfine_m_tuned  (same checkpoints, tuned recipes: strong augmentation, EMA, sqrt lr scaling)

The module is also imported by the notebook for inference (build_adapter / predict_split).
"""
import argparse, os, sys, time, math, json, random, datetime, copy
from collections import defaultdict

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import Dataset, DataLoader, DistributedSampler
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import jedi_common as jc

TV_MODELS = {
    "fasterrcnn": ("fasterrcnn_resnet50_fpn_v2", "FasterRCNN_ResNet50_FPN_V2_Weights"),
    "retinanet": ("retinanet_resnet50_fpn_v2", "RetinaNet_ResNet50_FPN_V2_Weights"),
    "fcos": ("fcos_resnet50_fpn", "FCOS_ResNet50_FPN_Weights"),
    "fasterrcnn_tuned": ("fasterrcnn_resnet50_fpn_v2", "FasterRCNN_ResNet50_FPN_V2_Weights"),
    "retinanet_tuned": ("retinanet_resnet50_fpn_v2", "RetinaNet_ResNet50_FPN_V2_Weights"),
    "fcos_tuned": ("fcos_resnet50_fpn", "FCOS_ResNet50_FPN_Weights"),
}
HF_MODELS = {
    "deformable_detr": "SenseTime/deformable-detr",
    "dfine_m": "ustc-community/dfine-medium-coco",
    "deformable_detr_tuned": "SenseTime/deformable-detr",
    "dfine_m_tuned": "ustc-community/dfine-medium-coco",
    "dfine_m_o365_tuned": "ustc-community/dfine-medium-obj2coco",   # pretraining ablation: IN-1k -> O365 -> COCO
}
# Default recipes. lr is given for ref_bs and linearly scaled to the actual total batch size.
RECIPES = {
    "fasterrcnn": dict(epochs=24, batch=4, opt="sgd", lr=0.02, ref_bs=16, wd=1e-4, milestones=(16, 22), clip=0.0, warmup=500),
    "retinanet": dict(epochs=24, batch=4, opt="sgd", lr=0.01, ref_bs=16, wd=1e-4, milestones=(16, 22), clip=0.0, warmup=500),
    "fcos": dict(epochs=24, batch=4, opt="sgd", lr=0.01, ref_bs=16, wd=1e-4, milestones=(16, 22), clip=0.0, warmup=500),
    "deformable_detr": dict(epochs=50, batch=4, opt="adamw", lr=2e-4, ref_bs=32, wd=1e-4, milestones=(40,), clip=0.1, warmup=300),
    "dfine_m": dict(epochs=50, batch=8, opt="adamw", lr=2e-4, ref_bs=32, wd=1e-4, milestones=(40,), clip=0.1, warmup=500),
    # Tuned baselines (not the shared recipe): the shared recipe under-trains Deformable DETR (val AP still rising at
    # epoch 50 with lr 5e-5) and lets D-FINE overfit (val AP peaks ~epoch 10-25 with flip-only augmentation).
    # aug="strong": photometric distort + zoom-out + random crop + flip, switched off for the last no_aug_last epochs
    # (D-FINE's stop_epoch); ema: evaluate / save an exponential moving average of the weights; lr_scale="sqrt".
    "deformable_detr_tuned": dict(epochs=100, batch=4, opt="adamw", lr=2e-4, ref_bs=32, wd=1e-4, milestones=(80,), clip=0.1,
                                  warmup=500, lr_scale="sqrt", aug="strong", no_aug_last=0, ema=0.9999),
    "dfine_m_tuned": dict(epochs=80, batch=8, opt="adamw", lr=2e-4, ref_bs=32, wd=1e-4, milestones=(72,), clip=0.1,
                          warmup=500, lr_scale="sqrt", aug="strong", no_aug_last=8, ema=0.9999),
    "dfine_m_o365_tuned": dict(epochs=80, batch=8, opt="adamw", lr=2e-4, ref_bs=32, wd=1e-4, milestones=(72,), clip=0.1,
                               warmup=500, lr_scale="sqrt", aug="strong", no_aug_last=8, ema=0.9999),
    # CNN counterparts of the tuned DETR recipes: 3x schedule (36 ep), same strong augmentation and EMA. lr keeps the
    # linear scaling rule, the standard for SGD (sqrt scaling is the rule for the AdamW-trained DETRs).
    "fasterrcnn_tuned": dict(epochs=36, batch=4, opt="sgd", lr=0.02, ref_bs=16, wd=1e-4, milestones=(28, 33), clip=0.0,
                             warmup=500, aug="strong", no_aug_last=0, ema=0.9999),
    "retinanet_tuned": dict(epochs=36, batch=4, opt="sgd", lr=0.01, ref_bs=16, wd=1e-4, milestones=(28, 33), clip=0.0,
                            warmup=500, aug="strong", no_aug_last=0, ema=0.9999),
    "fcos_tuned": dict(epochs=36, batch=4, opt="sgd", lr=0.01, ref_bs=16, wd=1e-4, milestones=(28, 33), clip=0.0,
                       warmup=500, aug="strong", no_aug_last=0, ema=0.9999),
}
# Same effective input scale for every model: long side 640 (images are 480x360 / 480x270).
TV_TRAIN_MIN_SIZES = (352, 384, 416, 448, 480)   # multi-scale training; eval uses the last (480)
TV_MAX_SIZE = 640


# --------------------------------------------------------------------------- data
class CocoDet(Dataset):
    def __init__(self, root, split, train=False, strong=False):
        jp, self.img_dir = jc.split_paths(root, split)
        d = jc.load_json(jp)
        self.images = sorted(d["images"], key=lambda x: x["id"])
        self.anns = defaultdict(list)
        for a in d["annotations"]:
            self.anns[a["image_id"]].append(a)
        self.train, self.strong = train, strong

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        info = self.images[i]
        img = Image.open(os.path.join(self.img_dir, info["file_name"])).convert("RGB")
        anns = self.anns[info["id"]]
        boxes = np.array([a["bbox"] for a in anns], np.float32).reshape(-1, 4)
        boxes[:, 2:] += boxes[:, :2]                                   # xywh -> xyxy
        labels = np.array([a["category_id"] for a in anns], np.int64)
        if self.train and self.strong:
            img, boxes, labels = strong_augment(img, boxes, labels)
        if self.train and random.random() < 0.5:                       # horizontal flip
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
            boxes[:, [0, 2]] = img.width - boxes[:, [2, 0]]
        return img, boxes, labels, info


def strong_augment(img, boxes, labels, min_side=2.0):
    """D-FINE / RT-DETR style training augmentation on PIL + xyxy boxes: photometric distort (p=0.5),
    zoom-out onto a mean-colour canvas up to 1.5x (p=0.5), random crop of 50-100 % per side keeping the boxes whose
    centre lies inside (p=0.8). Boxes smaller than min_side px are dropped."""
    import torchvision.transforms as T
    if random.random() < 0.5:
        img = T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.03)(img)
    if random.random() < 0.5:
        s = random.uniform(1.0, 1.5); W, H = int(img.width * s), int(img.height * s)
        x0, y0 = random.randint(0, W - img.width), random.randint(0, H - img.height)
        mean = tuple(int(v) for v in np.asarray(img).reshape(-1, 3).mean(0))
        canvas = Image.new("RGB", (W, H), mean); canvas.paste(img, (x0, y0)); img = canvas
        boxes = boxes + np.array([x0, y0, x0, y0], np.float32)
    if random.random() < 0.8 and len(boxes):
        for _ in range(10):
            w, h = int(img.width * random.uniform(0.5, 1.0)), int(img.height * random.uniform(0.5, 1.0))
            x0, y0 = random.randint(0, img.width - w), random.randint(0, img.height - h)
            c = (boxes[:, :2] + boxes[:, 2:]) / 2
            keep = (c[:, 0] > x0) & (c[:, 0] < x0 + w) & (c[:, 1] > y0) & (c[:, 1] < y0 + h)
            if keep.any():
                img = img.crop((x0, y0, x0 + w, y0 + h))
                boxes = (boxes[keep] - np.array([x0, y0, x0, y0], np.float32)).clip(0, [w, h, w, h]).astype(np.float32)
                labels = labels[keep]
                break
    ok = ((boxes[:, 2] - boxes[:, 0]) >= min_side) & ((boxes[:, 3] - boxes[:, 1]) >= min_side)
    return img, boxes[ok].reshape(-1, 4), labels[ok]


class ModelEMA:
    """Exponential moving average of the weights with a warm-up ramp (decay * (1 - exp(-updates / tau)))."""

    def __init__(self, model, decay=0.9999, tau=2000):
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.decay, self.tau, self.updates = decay, tau, 0

    @torch.no_grad()
    def update(self, model):
        self.updates += 1
        d = self.decay * (1 - math.exp(-self.updates / self.tau))
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k].detach(), alpha=1 - d)
            else:
                v.copy_(msd[k])


# ----------------------------------------------------------------------- adapters
class TorchvisionAdapter:
    family = "torchvision"

    def __init__(self, key, cats):
        self.key, self.cats = key, cats
        # Faster R-CNN (softmax) reserves label 0 for background -> labels = category ids (1..20), K = 21.
        # RetinaNet / FCOS (sigmoid) have no background slot -> labels = category_id - 1, K = 20.
        self.offset = 0 if key.startswith("fasterrcnn") else 1
        self.num_classes = max(c["id"] for c in cats) + 1 - self.offset

    def build(self):
        import torchvision.models.detection as D
        fn, wn = TV_MODELS[self.key]
        model = getattr(D, fn)(weights=getattr(D, wn).DEFAULT)         # COCO-pretrained
        K = self.num_classes
        if self.key.startswith("fasterrcnn"):
            from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
            model.roi_heads.box_predictor = FastRCNNPredictor(model.roi_heads.box_predictor.cls_score.in_features, K)
            model.roi_heads.score_thresh = jc.SCORE_THR_EVAL
            model.roi_heads.detections_per_img = jc.MAX_DETS
        else:  # RetinaNet / FCOS: re-initialise only the final classification conv
            head = model.head.classification_head
            old = head.cls_logits
            new = torch.nn.Conv2d(old.in_channels, head.num_anchors * K, kernel_size=3, stride=1, padding=1)
            torch.nn.init.normal_(new.weight, std=0.01)
            torch.nn.init.constant_(new.bias, -math.log((1 - 0.01) / 0.01))
            head.cls_logits, head.num_classes = new, K
            model.score_thresh = jc.SCORE_THR_EVAL
            model.detections_per_img = jc.MAX_DETS
        model.transform.min_size = TV_TRAIN_MIN_SIZES
        model.transform.max_size = TV_MAX_SIZE
        return model

    def collate(self, batch, train=True):
        import torchvision.transforms.functional as TF
        imgs, boxes, labels, infos = zip(*batch)
        out = {"images": [TF.to_tensor(i) for i in imgs], "infos": infos}
        if train:
            out["targets"] = [{"boxes": torch.from_numpy(b), "labels": torch.from_numpy(l - self.offset)}
                              for b, l in zip(boxes, labels)]
        return out

    def train_step(self, model, b, device):
        images = [i.to(device, non_blocking=True) for i in b["images"]]
        targets = [{k: v.to(device, non_blocking=True) for k, v in t.items()} for t in b["targets"]]
        ld = model(images, targets)
        return sum(ld.values()), {k: v.detach() for k, v in ld.items()}

    @torch.no_grad()
    def infer(self, model, b, device):
        outs = model([i.to(device, non_blocking=True) for i in b["images"]])
        return [(o["boxes"].float().cpu().numpy(), o["scores"].float().cpu().numpy(),
                 o["labels"].cpu().numpy() + self.offset) for o in outs]

    def flops_input(self, device):
        x = [torch.rand(3, 360, 480, device=device)]                   # typical J-EDI image (resized to 480x640)
        return lambda m: m(x), "480x640 (short 480 / long 640)"


class HFAdapter:
    family = "transformers"

    def __init__(self, key, cats):
        self.key, self.cats = key, cats
        self.ckpt = HF_MODELS[key]
        self.cat_ids = [c["id"] for c in cats]
        self.to_label = {cid: i for i, cid in enumerate(self.cat_ids)}
        self.processor = None

    def _proc(self):
        if self.processor is None:
            from transformers import AutoImageProcessor
            kw = {"size": {"shortest_edge": 480, "longest_edge": 640}} if self.key.startswith("deformable_detr") else {}
            self.processor = AutoImageProcessor.from_pretrained(self.ckpt, **kw)
        return self.processor

    def build(self):
        from transformers import AutoModelForObjectDetection
        self._proc()
        id2label = {i: c["name"] for i, c in enumerate(self.cats)}
        model = AutoModelForObjectDetection.from_pretrained(
            self.ckpt, id2label=id2label, label2id={v: k for k, v in id2label.items()}, ignore_mismatched_sizes=True)
        # The re-initialised classification heads get bias 0 (p=0.5 for every query/class), which makes the
        # initial focal/VFL loss explode. Restore the standard focal-loss prior used by the original papers.
        prior = -math.log((1 - 0.01) / 0.01)
        with torch.no_grad():
            for n, mod in model.named_modules():
                if isinstance(mod, torch.nn.Linear) and mod.out_features == len(self.cats) and mod.bias is not None:
                    mod.bias.fill_(prior)
        return model

    def collate(self, batch, train=True):
        imgs, boxes, labels, infos = zip(*batch)
        kw = {}
        if train:
            kw["annotations"] = [
                {"image_id": int(info["id"]),
                 "annotations": [{"bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                                  "category_id": self.to_label[int(l)], "area": float((x2 - x1) * (y2 - y1)),
                                  "iscrowd": 0} for (x1, y1, x2, y2), l in zip(bx, lb)]}
                for bx, lb, info in zip(boxes, labels, infos)]
        enc = self._proc()(images=list(imgs), return_tensors="pt", **kw)
        return {"enc": enc, "infos": infos, "sizes": [(im.height, im.width) for im in imgs]}

    def _inputs(self, enc, device):
        kw = {"pixel_values": enc["pixel_values"].to(device, non_blocking=True)}
        if "pixel_mask" in enc:
            kw["pixel_mask"] = enc["pixel_mask"].to(device, non_blocking=True)
        return kw

    def train_step(self, model, b, device):
        kw = self._inputs(b["enc"], device)
        kw["labels"] = [{k: (v.to(device) if torch.is_tensor(v) else v) for k, v in t.items()} for t in b["enc"]["labels"]]
        out = model(**kw)
        logs = {k: v.detach() for k, v in (out.loss_dict or {}).items() if torch.is_tensor(v) and v.numel() == 1}
        return out.loss, logs

    @torch.no_grad()
    def infer(self, model, b, device):
        out = model(**self._inputs(b["enc"], device))
        out.logits = out.logits.float(); out.pred_boxes = out.pred_boxes.float()
        res = self._proc().post_process_object_detection(out, threshold=0.0, target_sizes=torch.tensor(b["sizes"], device=device))
        preds = []
        for r, (h, w) in zip(res, b["sizes"]):
            s = r["scores"].float().cpu().numpy(); o = np.argsort(-s)[:jc.MAX_DETS]
            cats = np.array([self.cat_ids[int(l)] for l in r["labels"].cpu().numpy()[o]], dtype=np.int64)
            bx = r["boxes"].float().cpu().numpy()[o]
            bx[:, [0, 2]] = bx[:, [0, 2]].clip(0, w); bx[:, [1, 3]] = bx[:, [1, 3]].clip(0, h)
            preds.append((bx, s[o], cats))
        return preds

    def flops_input(self, device):
        img = Image.new("RGB", (480, 360))
        kw = self._inputs(self._proc()(images=[img], return_tensors="pt"), device)
        return lambda m: m(**kw), "x".join(str(v) for v in kw["pixel_values"].shape[-2:])


def build_adapter(key, cats):
    if key in TV_MODELS:
        return TorchvisionAdapter(key, cats)
    if key in HF_MODELS:
        return HFAdapter(key, cats)
    raise ValueError(key)


# ----------------------------------------------------------------------- inference
@torch.no_grad()
def predict_split(adapter, model, root, split, device, batch=8, workers=2, amp=False):
    """Run the model over a split and return predictions in COCO results format."""
    ds = CocoDet(root, split, train=False)
    dl = DataLoader(ds, batch_size=batch, shuffle=False, num_workers=workers,
                    collate_fn=lambda b: adapter.collate(b, train=False))
    model.eval(); preds = []
    for b in dl:
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            outs = adapter.infer(model, b, device)
        for info, (bx, sc, ct) in zip(b["infos"], outs):
            preds += jc.xyxy_to_coco(info["id"], bx, sc, ct)
    return preds


def predict_pil(adapter, model, img, device, amp=False):
    """Single PIL image -> (boxes, scores, cat_ids). Used for latency benchmarking."""
    b = adapter.collate([(img, np.zeros((0, 4), np.float32), np.zeros(0, np.int64), {"id": 0})], train=False)
    with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
        return adapter.infer(model, b, device)[0]


# ------------------------------------------------------------------------ training
def is_main():
    return not dist.is_initialized() or dist.get_rank() == 0


def log(*a):
    if is_main():
        print(*a, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(RECIPES))
    ap.add_argument("--out", required=True)
    ap.add_argument("--root", default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch", type=int, default=None, help="per-GPU batch size")
    ap.add_argument("--lr", type=float, default=None, help="absolute lr (overrides linear scaling)")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--eval-every", type=int, default=1)
    ap.add_argument("--max-hours", type=float, default=9.5, help="stop training after this wall time")
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--resume", action="store_true", help="continue from <out>/last.pth if it holds a full training state")
    args = ap.parse_args()
    R = dict(RECIPES[args.model])
    for k in ("epochs", "batch"):
        if getattr(args, k) is not None:
            R[k] = getattr(args, k)

    ddp = "RANK" in os.environ and int(os.environ.get("WORLD_SIZE", 1)) > 1
    if ddp:
        dist.init_process_group("nccl", timeout=datetime.timedelta(hours=1))
        local_rank = int(os.environ["LOCAL_RANK"]); torch.cuda.set_device(local_rank)
    else:
        local_rank = 0
    world = dist.get_world_size() if ddp else 1
    device = torch.device("cuda", local_rank)
    jc.seed_everything(jc.SEED + (dist.get_rank() if ddp else 0))
    torch.backends.cudnn.benchmark = True

    jc.limit_gpu_memory()
    root = args.root or jc.find_dataset_root()
    cats = jc.categories(root)
    adapter = build_adapter(args.model, cats)
    model = adapter.build().to(device)
    raw_model = model
    if ddp:
        model = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[local_rank], find_unused_parameters=(adapter.family == "transformers"))

    total_bs = R["batch"] * world
    scale = total_bs / R["ref_bs"]
    lr = args.lr if args.lr is not None else R["lr"] * (math.sqrt(scale) if R.get("lr_scale") == "sqrt" else scale)
    params = [p for p in raw_model.parameters() if p.requires_grad]
    if R["opt"] == "sgd":
        opt = torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=R["wd"])
    else:  # DETR convention: backbone at 0.1x lr
        bb = [p for n, p in raw_model.named_parameters() if p.requires_grad and "backbone" in n]
        rest = [p for n, p in raw_model.named_parameters() if p.requires_grad and "backbone" not in n]
        opt = torch.optim.AdamW([{"params": rest, "lr": lr}, {"params": bb, "lr": lr * 0.1}], lr=lr, weight_decay=R["wd"])

    aug_until = R["epochs"] - R.get("no_aug_last", 0) if R.get("aug") == "strong" else 0   # strong aug for epochs < aug_until
    ds = CocoDet(root, "train", train=True)
    sampler = DistributedSampler(ds, shuffle=True, seed=jc.SEED) if ddp else None

    def make_loader(strong):   # rebuilt when strong augmentation switches off (persistent workers keep a dataset copy)
        ds.strong = strong
        return DataLoader(ds, batch_size=R["batch"], sampler=sampler, shuffle=sampler is None, num_workers=args.workers,
                          collate_fn=lambda b: adapter.collate(b, train=True), drop_last=True, pin_memory=True,
                          persistent_workers=args.workers > 0)
    dl = make_loader(aug_until > 0)
    iters = len(dl); milestones = [m * iters for m in R["milestones"]]

    def lr_lambda(it):
        warm = min(1.0, (it + 1) / R["warmup"]) if R["warmup"] else 1.0
        return warm * (0.1 ** sum(it >= m for m in milestones))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    amp = not args.no_amp
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    ema = ModelEMA(raw_model, R["ema"]) if R.get("ema") else None
    eval_model = (lambda: ema.ema) if ema else (lambda: raw_model)

    os.makedirs(args.out, exist_ok=True)
    log(f"model={args.model} world={world} total_batch={total_bs} lr={lr:.2e} epochs={R['epochs']} iters/epoch={iters} amp={amp}")
    gt_val = jc.sanitized_gt(root, "valid")
    history, best_ap, best_epoch, t_start = [], -1.0, -1, time.time()
    start_epoch, prev_hours = 0, 0.0
    last_path = os.path.join(args.out, "last.pth")
    if args.resume and os.path.exists(last_path):
        st = torch.load(last_path, map_location="cpu", weights_only=False)
        if isinstance(st, dict) and "optimizer" in st:
            raw_model.load_state_dict(st["model"]); opt.load_state_dict(st["optimizer"])
            sched.load_state_dict(st["scheduler"]); scaler.load_state_dict(st["scaler"])
            start_epoch, history = st["epoch"], st["history"]
            if ema is not None and "ema" in st:
                ema.ema.load_state_dict(st["ema"]); ema.updates = st["ema_updates"]
            best_ap, best_epoch, prev_hours = st["best_ap"], st["best_epoch"], st["train_hours"]
            log(f"Resumed from {last_path}: {start_epoch} epochs done, best val AP {best_ap:.4f} @ epoch {best_epoch}")

    for epoch in range(start_epoch, R["epochs"]):
        if sampler is not None:
            sampler.set_epoch(epoch)
        if ds.strong and epoch >= aug_until:
            log(f"epoch {epoch + 1}: strong augmentation off for the last {R['epochs'] - epoch} epochs")
            dl = make_loader(False)
        model.train(); t0 = time.time(); agg = defaultdict(float); n = 0
        for it, b in enumerate(dl):
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                loss, logs = adapter.train_step(model, b, device)
            scaler.scale(loss).backward()
            if R["clip"] > 0:
                scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(params, R["clip"])
            scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step()
            if ema is not None:
                ema.update(raw_model)
            if torch.isfinite(loss):
                agg["train_loss"] += loss.item(); n += 1
                for k, v in logs.items():
                    agg[k] += v.item()
            if it % 100 == 0:
                log(f"ep {epoch + 1}/{R['epochs']} it {it}/{iters} loss {loss.item():.4f} lr {opt.param_groups[0]['lr']:.2e}")
        row = {"epoch": epoch + 1, "lr": opt.param_groups[0]["lr"], **{k: v / max(n, 1) for k, v in agg.items()},
               "epoch_time_min": (time.time() - t0) / 60}

        stop = torch.zeros(1, device=device)
        if is_main():
            if (epoch + 1) % args.eval_every == 0 or epoch + 1 == R["epochs"]:
                preds = predict_split(adapter, eval_model(), root, "valid", device, workers=args.workers)
                st, _ = jc.coco_eval(gt_val, jc.clean_predictions(preds), quiet=True)
                row.update(val_AP=st["AP"], val_AP50=st["AP50"], val_AP75=st["AP75"], val_AR100=st["AR100"])
                if st["AP"] > best_ap:
                    best_ap, best_epoch = st["AP"], epoch + 1
                    torch.save(eval_model().state_dict(), os.path.join(args.out, "best.pth"))
            history.append(row)
            torch.save({"model": raw_model.state_dict(), "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
                        "scaler": scaler.state_dict(), "epoch": epoch + 1, "history": history, "best_ap": best_ap,
                        "best_epoch": best_epoch, "train_hours": prev_hours + (time.time() - t_start) / 3600,
                        **({"ema": ema.ema.state_dict(), "ema_updates": ema.updates} if ema else {})},
                       last_path + ".tmp")
            os.replace(last_path + ".tmp", last_path)          # atomic: a killed job never leaves a broken file
            import pandas as pd
            pd.DataFrame(history).to_csv(os.path.join(args.out, "train_log.csv"), index=False)
            log(f"== epoch {epoch + 1}: " + ", ".join(f"{k}={v:.4f}" for k, v in row.items() if isinstance(v, float)))
            if (time.time() - t_start) / 3600 > args.max_hours:
                log(f"Time budget of {args.max_hours} h reached - stopping after epoch {epoch + 1}")
                stop += 1
        if ddp:
            dist.broadcast(stop, 0)
        if stop.item() > 0:
            break

    if is_main():
        jc.save_json({"model": args.model, "recipe": R, "lr": lr, "total_batch": total_bs, "world_size": world,
                      "epochs_run": len(history), "best_epoch": best_epoch, "best_val_AP": best_ap,
                      "train_hours": prev_hours + (time.time() - t_start) / 3600, "amp": amp,
                      "resumed": start_epoch > 0,
                      "train_min_sizes": TV_TRAIN_MIN_SIZES if adapter.family == "torchvision" else None,
                      "augmentation": "horizontal flip" + (" + multi-scale (short side 352-480)" if adapter.family == "torchvision" else "")
                                      + (f" + photometric distort, zoom-out (<=1.5x), random crop (50-100 %) for epochs 1-{aug_until}"
                                         if aug_until else ""),
                      "ema_decay": R.get("ema"), "lr_scaling": R.get("lr_scale", "linear")},
                     os.path.join(args.out, "train_info.json"))
    if ddp:
        dist.barrier(); dist.destroy_process_group()


if __name__ == "__main__":
    main()
