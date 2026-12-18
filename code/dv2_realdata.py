# polygraphy data loader: 4 preprocessed J-EDI test images for DEIMv2-M (images: 1x3x640x640)
import os, sys
sys.path.insert(0, os.path.expanduser("~/Jedi/HPC_All_Models"))
from PIL import Image
import jedi_common as jc, jedi_deimv2_export as dx
def load_data():
    root = jc.find_dataset_root(); js, imdir = jc.split_paths(root, "test")
    ims = sorted(jc.load_json(js)["images"], key=lambda x: x["id"]); tf = dx.transform()
    for info in ims[::300][:4]:
        yield {"images": tf(Image.open(os.path.join(imdir, info["file_name"])).convert("RGB")).unsqueeze(0).numpy()}
