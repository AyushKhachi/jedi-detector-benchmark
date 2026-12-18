# A controlled benchmark of object detectors for deep-sea organism detection (J-EDI)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25391853.svg)](https://doi.org/10.5281/zenodo.25391853)

Code, configurations and results for the paper

> A. Khachi and S. Sharma. *A Controlled Benchmark of Convolutional, YOLO-Family and Transformer-Based Object
> Detectors for Deep-Sea Organism Detection on the J-EDI Dataset.* Submitted to *Ecological Informatics*.

Fourteen detectors (Faster R-CNN, RetinaNet, FCOS, YOLOv8m–YOLO26m, RT-DETR-L, Deformable DETR, D-FINE-M,
RF-DETR-M, DEIMv2-M) are trained and evaluated on the
[J-EDI Organism Detection Dataset](https://www.godac.jamstec.go.jp/jedi/e/dataset/jedi_organism_detection_dataset.html)
(DOI [10.17596/0004035](https://doi.org/10.17596/0004035)) with a common split, evaluation pipeline and hardware,
three training runs per model.

| Model | AP (mean ± SD, 3 runs) |
|---|---|
| DEIMv2-M | 56.9 ± 0.6 |
| RF-DETR-M | 54.0 ± 0.7 |
| RT-DETR-L | 50.4 |
| D-FINE-M | 50.3 |
| YOLO26m | 48.4 ± 1.1 |

The full table is `results/three_runs/summary/table_seed_mean_std.csv`
(with DEIMv2-M: `results/three_runs/comparison/table_seed_mean_std.csv`).

## Repository layout

```
code/                     training, evaluation and analysis scripts + PBS job scripts (run from this folder)
  models.json             model registry: folder id, framework, recipe, epochs, image size, batch
  setup_env.sh            creates the conda env, converts the dataset, downloads pretrained weights
  run_benchmark.py        one model end to end: train -> predict -> evaluate -> efficiency -> summary (resumable)
  train_det.py, train_rfdetr.py, jedi_common.py   shared training / COCO evaluation code
  jedi_compare.py         cross-model tables and figures
  jedi_bootstrap*.py      image- and dive-level paired bootstrap confidence intervals
  jedi_sahi.py            sliced inference (SAHI) experiments
  jedi_trt*.py            TensorRT FP32/FP16 export, accuracy and latency
  jedi_rev3_{gpu,cpu}.py  additional analyses (calibration, masked overlays, probes, batched TensorRT, ...)
  jedi_zeroshot.py        zero-shot detectors (Grounding DINO, OWLv2, Megalodon)
  jedi_deimv2_export.py   converts DEIMv2 outputs to the common prediction format
  *.pbs                   PBS Pro job scripts used on the cluster
configs/deimv2/           DEIMv2-M training config for J-EDI, torchvision>=0.21 compatibility patch, 0-based annotation helper
environment/              conda env, pip freeze, Python version, SHA-256 of every pretrained checkpoint
results/
  three_runs/             per-model metrics of the three training runs (seed42, seed43, seed44) + mean ± SD
  reference_run/          per-model metrics and comparison tables of the single reference run (incl. recipe ablation)
  additional_experiments/ review experiments: model scale, O365 pretraining, repeat-factor sampling, mosaic ablation,
                          bootstrap CIs, SAHI, TensorRT, survey/occurrence metrics, TIDE and confusion rates, etc.
```

Each per-model folder holds `summary.json`, `train_log.csv` and, for `test/` and `valid/`, the COCO metrics
(`metrics_*.json`), per-class metrics and the confusion matrix.

### Where each result in the paper comes from

| Paper section | Files |
|---|---|
| Overall accuracy, frequency groups, object size | `results/three_runs/*/table_seed_mean_std.csv`, `results/three_runs/seed*/` |
| Run-to-run variability | `results/three_runs/summary/seed_variance.csv` |
| Uncertainty from correlated images | `results/additional_experiments/bootstrap_review2*/` |
| Per survey vehicle | `results/additional_experiments/analysis/` |
| Sliced inference | `results/additional_experiments/sahi/`, `rev3/sahiborder/` |
| Per-class accuracy | `rev3/threeruns/per_class_ap_mean_sd.csv`, `rev3/rare/` |
| Error analysis (TIDE, class-agnostic, confusions) | `rev3/threeruns/`, `rev3/coarse/` |
| Occurrence records | `rev3/survey/` |
| Efficiency, TensorRT | `results/reference_run/comparison/table_main.csv`, `additional_experiments/tensorrt/`, `rev3/trtbatch/`, `rev3/rfmixed/` |
| Training recipe ablation | `results/reference_run/comparison/table_ablation_tuning.csv` |
| Model scale, O365, RFS | `additional_experiments/review2_runs/`, `latency_scale/` |
| Zero-shot detection | `rev3/zeroshot/zeroshot.json` |
| Supplementary (masked overlays, NorCal, convergence, feature probe, mosaic) | `rev3/masked/`, `rev3/norcal/`, `rev3/curves/`, `rev3/probe/`, `mosaic_off/` |

(`rev3/...` is short for `results/additional_experiments/rev3/...`.)

## Predictions

The raw test-set predictions (COCO result format) of all 14 models × 3 runs, the zero-shot detectors and the
precision–recall curve arrays are too large for git. They are attached to the GitHub release as
`jedi-benchmark-predictions.zip`. To recompute any metric, unzip it and evaluate against the J-EDI test annotations
with `pycocotools`.

## Reproducing

Tested on Linux, one NVIDIA A100-80GB, CUDA driver 525, PBS Pro.

1. Download the J-EDI dataset and place it as
   `~/Jedi/Dataset/JediOrganismDetectionDataset/{coco_train_data,coco_valid_data,coco_test_data}`.
2. Copy `code/` to `~/Jedi/HPC_All_Models/` and run the one-time setup on a node with internet:
   `cd ~/Jedi/HPC_All_Models && bash setup_env.sh`
   (exact package versions are in `environment/pip_freeze.txt`).
3. Smoke test: `qsub -v JEDI_SMOKE=1 -l walltime=02:00:00 jedi_job.pbs`
4. Train and evaluate: `qsub -v JEDI_MODELS="04+09+13" jedi_job.pbs` (model ids from `models.json`).
   Seeds are set with `JEDI_SEED`. Without PBS, run `python run_benchmark.py --help`.
5. Tables and figures: `qsub compare_job.pbs`.

**DEIMv2-M** is trained with the official code, which is not redistributed here:

```bash
git clone https://github.com/Intellindust-AI-Lab/DEIMv2 && cd DEIMv2
git checkout $(cut -d' ' -f3 ../configs/deimv2/UPSTREAM_COMMIT.txt | head -1)
git apply ../configs/deimv2/torchvision_compat.patch
cp ../configs/deimv2/jedi_m.yml configs/deimv2/
```

Create the 0-based annotation files with
`python configs/deimv2/make_0based.py <JediOrganismDetectionDataset> ~/Jedi/work_deimv2/data`, set the dataset
paths in `jedi_m.yml`, then submit `qsub -v SEED=42 code/deimv2_job.pbs`. Convert the outputs
with `jedi_deimv2_export.py`.

### TensorRT note

`jedi_trt.py` makes the engine's CUDA stream wait for the default stream before execution. An earlier version
lacked this, which corrupted accuracy (not latency) in some runs. DEIMv2-M at FP16 needs its normalisation,
softmax, reduce, Pow, Sqrt and Erf layers kept in FP32 (`dv2_keep_fp32`). Plain FP16 drops it to 18.5 AP
because of overflow in the layer norms.

## Licences

* Code: MIT (`LICENSE`), covering the files in `code/` and `configs/`, with one exception:
  `configs/deimv2/torchvision_compat.patch` modifies [DEIMv2](https://github.com/Intellindust-AI-Lab/DEIMv2)
  and is subject to DEIMv2's licence.
* Results and predictions: CC BY-NC-SA 4.0 (`LICENSE-results`), the same licence as the J-EDI dataset they
  derive from.
* Third-party models keep their own licences. In particular, DEIMv2 and its weights are released for
  **non-commercial use only**. RF-DETR is Apache 2.0, and Ultralytics YOLO models are AGPL-3.0.
  No model weights are distributed here.

## Citation

See `CITATION.cff`. Please also cite the J-EDI dataset (Nishio et al., 2025, DOI 10.17596/0004035).
