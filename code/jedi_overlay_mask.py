"""Overlay (burned-in text / watermark) masks per survey vehicle and image size, and masked copies of the test images.

  python jedi_overlay_mask.py [--thr 0.2] [--out ~/Jedi/work_rev3/masked]

Overlay text is thin and bright (white, or coloured for some vehicles) and appears at the same positions in many frames
of a vehicle. For every training image the white top-hat of the per-pixel channel maximum (7x7 opening) marks thin
bright structures; averaged over the training frames of one (vehicle, image size) group it gives the frequency with
which a pixel carries such a structure. Pixels above --thr (dilated by 2 px) form the overlay mask of the group; organisms
move between frames and do not survive the averaging. Test images are then inpainted (OpenCV Telea) inside the mask.
Writes the masked images (same file names), a COCO json copy, the masks (PNG) and overlay_stats.json (mask area per group,
share of test ground-truth boxes that intersect the mask).
"""
import argparse, json, os, re, shutil
from collections import defaultdict
import numpy as np
import cv2
import jedi_common as jc

VEH = re.compile(r"^(\d*[A-Z]+)")


def thin_bright(img):
    m = img.max(axis=2)
    th = cv2.morphologyEx(m, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7)))
    return ((th > 40) & (m > 120)).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--thr", type=float, default=0.2)
    ap.add_argument("--zone", type=float, default=0.05)
    ap.add_argument("--out", default=os.path.expanduser("~/Jedi/work_rev3/masked"))
    a = ap.parse_args()
    root = jc.find_dataset_root()
    acc, cnt = defaultdict(lambda: 0), defaultdict(int)
    js, imdir = jc.split_paths(root, "train")
    for im in jc.load_json(js)["images"]:
        g = (VEH.match(im["file_name"]).group(1), im["height"])
        acc[g] = acc[g] + thin_bright(cv2.imread(os.path.join(imdir, im["file_name"]))); cnt[g] += 1
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    masks = {g: cv2.dilate(((acc[g] / cnt[g]) > a.thr).astype(np.uint8), k) for g in acc}
    # zones where overlay text appears at all (frequency > --zone); inside them, text is also detected per image
    zones = {g: cv2.dilate(((acc[g] / cnt[g]) > a.zone).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
             for g in acc}
    for g in masks:                                  # the (c) JAMSTEC watermark (semi-transparent, low contrast) always
        masks[g][-26:, -125:] = 1                    # sits in the bottom-right corner: inpaint that rectangle in every frame

    def image_mask(g, img):
        """group mask + text-line-shaped clusters of thin bright strokes inside the group's text zones"""
        tb = thin_bright(img).astype(np.uint8)
        lines = cv2.morphologyEx(tb, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 3)))
        n, lab, st, _ = cv2.connectedComponentsWithStats(lines, connectivity=8)
        own = np.zeros_like(tb)
        for i in range(1, n):
            x, y, w, h, area = st[i]
            if 5 <= h <= 24 and w >= 10 and w >= 1.5 * h and zones[g][lab == i].mean() > 0.5:
                own[lab == i] = 1
        return masks[g] | cv2.dilate(own, k)
    out_split = os.path.join(a.out, "coco_test_data"); os.makedirs(os.path.join(out_split, "images"), exist_ok=True)
    os.makedirs(os.path.join(a.out, "masks"), exist_ok=True)
    for (v, h), m in masks.items():
        cv2.imwrite(os.path.join(a.out, "masks", f"{v}_{h}.png"), m * 255)
    js, imdir = jc.split_paths(root, "test"); d = jc.load_json(js)
    shutil.copy(js, os.path.join(out_split, "coco.json"))
    per_image = {}; ims = {im["id"]: im for im in d["images"]}; hit = defaultdict(lambda: [0, 0]); n_unmasked = 0
    for im in d["images"]:
        g = (VEH.match(im["file_name"]).group(1), im["height"]); img = cv2.imread(os.path.join(imdir, im["file_name"]))
        if g in masks and masks[g].shape == img.shape[:2]:
            mk = image_mask(g, img); per_image[im["id"]] = mk
            img = cv2.inpaint(img, mk, 3, cv2.INPAINT_TELEA)
        else:
            n_unmasked += 1
        cv2.imwrite(os.path.join(out_split, "images", im["file_name"]), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    box_hits = {}
    for ann in d["annotations"]:
        im = ims[ann["image_id"]]; g = (VEH.match(im["file_name"]).group(1), im["height"])
        x, y, w, h = [int(round(t)) for t in ann["bbox"]]
        mk = per_image.get(ann["image_id"])
        inter = int(mk[y:y + max(h, 1), x:x + max(w, 1)].any()) if mk is not None else 0
        hit[g[0]][0] += inter; hit[g[0]][1] += 1; box_hits[ann["id"]] = inter
    stats = {"thr": a.thr, "groups": {f"{v}_{h}": {"train_images": cnt[(v, h)], "mask_area_pct": float(100 * masks[(v, h)].mean()),
                                              "zone_area_pct": float(100 * zones[(v, h)].mean())}
                                      for v, h in masks},
             "test_images_without_mask": n_unmasked,
             "per_image_mask_area_pct_mean": float(np.mean([100 * m.mean() for m in per_image.values()])),
             "gt_boxes_touching_mask_pct": {v: 100 * x / n for v, (x, n) in hit.items()},
             "gt_boxes_touching_mask_pct_all": 100 * sum(box_hits.values()) / len(box_hits)}
    jc.save_json(stats, os.path.join(a.out, "overlay_stats.json")); jc.save_json(box_hits, os.path.join(a.out, "gt_box_touches_mask.json"))
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
