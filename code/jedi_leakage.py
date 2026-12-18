"""Train/valid/test leakage check for the J-EDI split.

  python jedi_leakage.py [--out ~/Jedi/Result/leakage]

1. Source overlap from file names (<vehicle><dive><camera/tape>_<time>[_background].jpg): how many dives and videos
   are shared between splits, and how many test images / boxes come from a dive or video that is also in train.
2. Visual near-duplicates: 256-bit difference hash (16x16) of every image, Hamming distance of each valid/test image
   to its nearest train image.
"""
import argparse, collections, json, os, re
import numpy as np
from PIL import Image
import jedi_common as jc

NAME = re.compile(r"^([A-Za-z0-9]*?[A-Za-z])(\d{4})([A-Za-z0-9]+)_(\d+)(_background)?\.jpg$")   # prefix, dive no., camera+tape, time


def parse(fn):
    m = NAME.match(fn)
    return (m.group(1) + m.group(2), m.group(1) + m.group(2) + m.group(3), int(m.group(4))) if m else (None, None, None)


def dhash(path, n=16):
    g = np.asarray(Image.open(path).convert("L").resize((n + 1, n), Image.BILINEAR), dtype=np.int16)
    return np.packbits((g[:, 1:] > g[:, :-1]).ravel())


def nearest(A, B, chunk=256):
    """for each row of A (packed bits): (Hamming distance, index) of the nearest row of B"""
    pop = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint16)
    dist = np.empty(len(A), dtype=np.int32); idx = np.empty(len(A), dtype=np.int64)
    for i in range(0, len(A), chunk):
        d = pop[A[i:i + chunk, None, :] ^ B[None, :, :]].sum(-1)
        idx[i:i + chunk] = d.argmin(1); dist[i:i + chunk] = d.min(1)
    return dist, idx


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default=os.path.expanduser("~/Jedi/Result/leakage"))
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    root = jc.find_dataset_root(); S = {}
    for s in ("train", "valid", "test"):
        cj, imdir = jc.split_paths(root, s); d = jc.load_json(cj)
        nbox = collections.Counter(x["image_id"] for x in d["annotations"])
        cat = {c["id"]: c["name"] for c in d["categories"]}
        cls = collections.defaultdict(set)
        for x in d["annotations"]: cls[x["image_id"]].add(cat[x["category_id"]])
        ims = sorted(d["images"], key=lambda x: x["id"])
        S[s] = dict(files=[i["file_name"] for i in ims], boxes=np.array([nbox[i["id"]] for i in ims]),
                    cls=[cls[i["id"]] for i in ims], src=[parse(i["file_name"]) for i in ims],
                    hash=np.stack([dhash(os.path.join(imdir, i["file_name"])) for i in ims]))
        bad = [f for f, p in zip(S[s]["files"], S[s]["src"]) if p[0] is None]
        print(f"{s}: {len(ims)} images, {len(set(p[0] for p in S[s]['src']))} dives, {len(set(p[1] for p in S[s]['src']))} videos, "
              f"{len(bad)} unparsed names {bad[:3]}", flush=True)
    rep = {}
    tr_dive, tr_vid = {p[0] for p in S["train"]["src"]}, {p[1] for p in S["train"]["src"]}
    for s in ("valid", "test"):
        X = S[s]; n = len(X["files"]); nb = X["boxes"].sum()
        in_dive = np.array([p[0] in tr_dive for p in X["src"]]); in_vid = np.array([p[1] in tr_vid for p in X["src"]])
        dist, idx = nearest(X["hash"], S["train"]["hash"])
        r = {"images": n, "boxes": int(nb),
             "dives": len({p[0] for p in X["src"]}), "dives_also_in_train": len({p[0] for p in X["src"]} & tr_dive),
             "videos": len({p[1] for p in X["src"]}), "videos_also_in_train": len({p[1] for p in X["src"]} & tr_vid),
             "images_from_train_dive_pct": 100 * in_dive.mean(), "boxes_from_train_dive_pct": 100 * X["boxes"][in_dive].sum() / nb,
             "images_from_train_video_pct": 100 * in_vid.mean(), "boxes_from_train_video_pct": 100 * X["boxes"][in_vid].sum() / nb,
             "identical_file_names_in_train": len(set(X["files"]) & set(S["train"]["files"])),
             "dhash_nearest_train": {f"<= {t} of 256 bits": {"images_pct": 100 * (dist <= t).mean(),
                                                           "of_which_same_video_pct": 100 * (in_vid[dist <= t].mean() if (dist <= t).any() else 0)}
                                     for t in (0, 8, 16, 26, 38)},
             "dhash_median_distance": {"same video in train": float(np.median(dist[in_vid])) if in_vid.any() else None,
                                       "video not in train": float(np.median(dist[~in_vid])) if (~in_vid).any() else None}}
        # time gap to the nearest train frame of the same video
        tt = collections.defaultdict(list)
        for p in S["train"]["src"]: tt[p[1]].append(p[2])
        gaps = np.array([min(abs(p[2] - t) for t in tt[p[1]]) for p in X["src"] if p[1] in tt])
        r["time_gap_to_nearest_train_frame_same_video"] = {"median": float(np.median(gaps)), "p10": float(np.percentile(gaps, 10)),
                                                           "p90": float(np.percentile(gaps, 90)), "zero": int((gaps == 0).sum())} if len(gaps) else None
        rep[s] = r
        with open(os.path.join(a.out, f"nearest_train_{s}.csv"), "w", encoding="utf-8") as f:
            f.write("file,boxes,dive_in_train,video_in_train,nearest_train_file,dhash_distance\n")
            for i in np.argsort(dist):
                f.write(f"{X['files'][i]},{X['boxes'][i]},{int(in_dive[i])},{int(in_vid[i])},{S['train']['files'][idx[i]]},{dist[i]}\n")
        np.savez(os.path.join(a.out, f"flags_{s}.npz"), files=np.array(X["files"]), in_dive=in_dive, in_vid=in_vid, dist=dist)
    jc.save_json(rep, os.path.join(a.out, "leakage_report.json"))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
