# Training

How to run the training profiles and what a run writes. Every config field is
described in [`configuration.md`](configuration.md); scoring a finished run is
described in [`evaluation.md`](evaluation.md).

## Experiment profiles

The primary configs under `configs/torchvision/` and `configs/ultralytics/`
encode a parameter-aligned revised augmented protocol. The separate
`configs/ultralytics/no_augmentation/` profiles preserve the active
no-augmentation arguments recovered from `train1.py`-`train5.py`. The latter
are historical implementation profiles, not reproduced results. See the
[configuration reference](configuration.md) for every field and its
provenance.

The augmented parameters follow the magnitudes described by the paper, while
each framework keeps its native image pipeline: torchvision uses Albumentations
resize/augmentation and Ultralytics uses native Ultralytics augmentation and
image geometry. These runs must therefore be reported as repository results
until a controlled comparison establishes equivalence.

`configs/ultralytics/yolo12{n,m}.yaml` and `yolo26{n,m}.yaml` add four models
this repository introduced after the study (`study_scope:
repository_extension`, marked ‡). They copy the YOLO11 profile of the same size;
YOLO26 applies no NMS because its head is end-to-end. They were trained with
Ultralytics 8.4.9, the version every reported run used.

The five profiles in `configs/torchvision/detector_input_512/` are the
controlled input-size experiment: they differ from the primary torchvision profiles
only in `model.detector_input: image_size`, which makes the detector itself
receive 512×512 instead of torchvision's internal 800/300/320 (see
[Detector input size](reproduction-protocol.md#detector-input-size)).

`configs/torchvision/ssdlite.yaml` is a primary profile like the other nine and
follows the same protocol; only its `study_scope` differs, because SSDLite was
not one of the architectures compared in the paper. The
`configs/torchvision/no_augmentation/` profiles keep each original torchvision
model/training setting and use the same zero-valued augmentation settings as
the Ultralytics no-augmentation profiles while retaining the active
normalization step (`normalize: true`).

Before a full run, exercise the installation, recovered split, and training
wiring with the one-epoch smoke profiles:

```powershell
python scripts/train.py --config configs/smoke/faster_rcnn.yaml
python scripts/train.py --config configs/smoke/yolov8n.yaml
```

These profiles use batch size two, zero workers, and disabled cache. They are
operational checks over the configured recovered split, carry
`artifacts.result_status: smoke`, are not paper reproduction results, and
cannot be promoted by `finalize_reproduction.py`. Run directories are
immutable; choose a new output directory or deliberately remove/archive the
previous local smoke output before repeating a run.

## Running a profile

Every training run is driven by one configuration file; there are no
command-line overrides for experiment parameters.

```powershell
python scripts/train.py --config configs/torchvision/faster_rcnn.yaml
python scripts/train.py --config configs/ultralytics/yolov8n.yaml
```

`--config` is the only argument. The file selects the framework adapter
(`model.framework`), the dataset view, the training and augmentation settings,
the seed and device under `execution`, and the run directory under
`artifacts.output_dir`. Change the run directory in the config, not on the
command line.

Run directories are immutable: `artifacts.output_dir` must not already exist,
so a run can never silently overwrite a previous experiment. Before starting,
the runner writes `metadata.json` with the resolved config and its checksum,
the launch command, the git revision, and the Python version; a failed run
keeps that metadata with its error instead of deleting the directory.

Training writes a grouped run directory under `runs/reproduced/`: `config.yaml`,
`logs/console.log`, `logs/training_log.csv`, `logs/best_epoch.json`,
`checkpoints/best.pt`, `checkpoints/last.pt`, and PNG curves under `plots/`,
for both torchvision and Ultralytics models. Per-epoch torchvision checkpoints
are omitted unless `checkpoint.retain_each_epoch: true` is set. These files
record the actual repository run and do not by themselves establish a
published-result reproduction.

Checkpoint selection differs by framework and is recorded per run.
Torchvision profiles select `checkpoints/best.pt` with the explicit
`checkpoint.metric`/`checkpoint.mode` policy (for example `val_map_50_95` with
`mode: max`) and log the chosen epoch in `logs/best_epoch.json`. Ultralytics
profiles keep the framework's own `best.pt` policy, which the configs mark as
`framework_default` provenance. Ultralytics runs also retain their native
`framework/` outputs (`args.yaml`, `results.csv`, `weights/`) unchanged.

A completed run is a candidate, not a result. `artifacts.result_status` is
`reproduction_candidate` for the primary profiles and `smoke` for the
one-epoch profiles above; only promotion (`scripts/promote_run.py`, which
calls `scripts/finalize_reproduction.py`) turns a candidate into a result, and
only after its evidence is verified. Evaluate the resulting
run with `scripts/evaluate.py` ([`evaluation.md`](evaluation.md)); it takes the run
directory directly, so no checkpoint path is copied by hand.

## Learning curves

Validation mAP of the fourteen primary runs, redrawn from each run's tracked
`logs/training_log.csv` with `scripts/make_figures.py training`:

![Validation mAP@50 and mAP@50:95 against epoch for the fourteen models, one panel each, with the selected best epoch marked. Most of the gain comes in the first 100 epochs; SSDLite stays lowest.](figures/validation_map.png)

![Training and validation loss against epoch for the fourteen models, one panel each. Validation loss levels off for every model and rises slightly for SSD; SSD, YOLO12m, YOLO11m and YOLOv8m end with the widest gap to the training loss.](figures/training_loss.png)

The best epoch is chosen on validation mAP (torchvision) or Ultralytics' own
fitness, not on loss. Losses are defined differently by each framework and
model, so compare them within a panel only. Validation mAP is also not
comparable between the two frameworks here: torchvision runs score detections
above the configured confidence, Ultralytics runs use its native validation.

The PNGs under `runs/reproduced/<run>/plots/` were drawn by an earlier version
that labelled all 500 epochs, so their epoch axis is unreadable. They are kept
because each run's `metadata.json` records their SHA-256.
