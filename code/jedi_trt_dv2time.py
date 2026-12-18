"""Timing-only rerun for DEIMv2-M (engines already built and verified for accuracy), with two anchor engines whose
latency is already published (RF-DETR-M FP16 1.88 ms, YOLO26m FP16 1.78 ms) so that a disturbed GPU is detectable.
GPU utilisation is logged before and after every measurement. Output: ~/Jedi/Result/tensorrt/dv2_timing.json
"""
import glob, os, sys, subprocess
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import torch
import jedi_common as jc
from jedi_trt import TRTEngine, time_fn, torch_graph, TRT_WORK, WORK, OUT
import jedi_deimv2_export as dx


def load():
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "0")
    q = subprocess.run(["nvidia-smi", "-i", vis, "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True).stdout.strip()
    return q


def main():
    """Interleaved rounds: in each of CYCLES cycles every engine is timed for one round of ITERS iterations (median of
    CUDA-event times, same as time_fn); the reported latency is the best round, as in the paper's protocol. Anchors
    with published values (RF-DETR-M 1.88 ms, YOLO26m 1.78 ms FP16) check that the best rounds are undisturbed."""
    import time, numpy as np
    from jedi_trt import ITERS, WARMUP
    CYCLES = int(os.environ.get("DV2_CYCLES", 20))
    jc.WORK = WORK; os.chdir(os.path.join(WORK, "weights")); P = os.path.join(OUT, "dv2_timing.json")
    D = os.path.join(TRT_WORK, "23_DEIMv2-M")
    fns = {}
    for k, path in (("anchor_rf_fp16", glob.glob(os.path.join(TRT_WORK, "13_RF-DETR-M", "fp16", "*.trt"))[0]),
                    ("anchor_yolo26m_fp16", os.path.join(TRT_WORK, "09_YOLO26m", "best_fp16.engine")),
                    ("dv2_trt_fp32", os.path.join(D, "model_fp32.engine")), ("dv2_trt_fp16", os.path.join(D, "model_fp16.engine")),
                    ("dv2_trt_fp16_b8", os.path.join(D, "batch", "fp16_b8.engine")), ("dv2_trt_fp16_b32", os.path.join(D, "batch", "fp16_b32.engine"))):
        fns[k] = TRTEngine(path)
    model, _ = dx.build(os.path.join(WORK, "runs", "23_DEIMv2-M", "best.pth"), torch.device("cuda", 0))
    fns["dv2_torch_fp32"], fns["dv2_torch_fp16"] = torch_graph(dx.OnnxNet(model).eval(), (1, 3, dx.SIZE, dx.SIZE))
    for fn in fns.values():
        for _ in range(WARMUP): fn()
    torch.cuda.synchronize(); rounds = {k: [] for k in fns}
    for c in range(CYCLES):
        for k, fn in fns.items():
            ts = []
            for _ in range(ITERS // 2):
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record(); fn(); b.record(); b.synchronize(); ts.append(a.elapsed_time(b))
            rounds[k].append(float(np.median(ts)))
        print(f"cycle {c}: gpu {load()} | " + " ".join(f"{k}={v[-1]:.2f}" for k, v in rounds.items()), flush=True)
        res = {k: {"best_round_median_ms": min(v), "round_medians": v} for k, v in rounds.items()}; jc.save_json(res, P)
        time.sleep(5)
    for k, v in rounds.items(): print(f"{k}: best {min(v):.2f} ms, median of rounds {np.median(v):.2f}", flush=True)


if __name__ == "__main__":
    main()
