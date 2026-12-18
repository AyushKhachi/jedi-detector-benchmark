"""RF-DETR fine-tuning entry point (run with torchrun for multi-GPU)."""
import argparse, json, os, sys, time
import rfdetr
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

ap = argparse.ArgumentParser()
ap.add_argument("--model-class", default="RFDETRMedium")
ap.add_argument("--data", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--epochs", type=int, default=50)
ap.add_argument("--batch", type=int, default=4)
ap.add_argument("--accum", type=int, default=2)
ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--resolution", type=int, default=0)
ap.add_argument("--devices", type=int, default=1)
ap.add_argument("--resume", default="", help="Lightning checkpoint to continue from (e.g. <out>/last.ckpt)")
a = ap.parse_args()
try:
    import jedi_common as jc
    jc.limit_gpu_memory()                      # no-op unless JEDI_GPU_MEM_GB is set
except ImportError:
    pass

cls = getattr(rfdetr, a.model_class)
model = cls(resolution=a.resolution) if a.resolution else cls()
t0 = time.time()
model.train(dataset_dir=a.data, epochs=a.epochs, batch_size=a.batch, grad_accum_steps=a.accum, lr=a.lr,
            output_dir=a.out, devices=a.devices, **({"resume": a.resume} if a.resume else {}),
            # the reference run used rfdetr's default (seed=None); JEDI_SEED seeds the seed-variance runs
            **({"seed": int(os.environ["JEDI_SEED"])} if os.environ.get("JEDI_SEED") else {}))
if int(os.environ.get("RANK", 0)) == 0:
    with open(os.path.join(a.out, "train_info.json"), "w") as f:
        json.dump({"model_class": a.model_class, "epochs": a.epochs, "batch_per_gpu": a.batch, "grad_accum": a.accum,
                   "devices": a.devices, "effective_batch": a.batch * a.accum * a.devices, "lr": a.lr,
                   "resolution": a.resolution or "native", "train_hours": (time.time() - t0) / 3600,   # this run only (see resumed_from)
                   "resumed_from": a.resume or None,
                   "rfdetr_version": rfdetr.__version__ if hasattr(rfdetr, "__version__") else None}, f, indent=1)
