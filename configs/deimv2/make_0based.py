"""Write J-EDI annotations with 0-based category ids, as DEIMv2 expects (remap_mscoco_category: false).
Usage: python make_0based.py <JediOrganismDetectionDataset> <out_dir>"""
import json, os, sys

root, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
for split in ("train", "valid", "test"):
    d = json.load(open(os.path.join(root, f"coco_{split}_data", "coco.json")))
    for c in d["categories"]:
        c["id"] -= 1
    for a in d["annotations"]:
        a["category_id"] -= 1
    json.dump(d, open(os.path.join(out, f"{split}_0based.json"), "w"))
    print(split, len(d["images"]), "images", len(d["annotations"]), "boxes")
