# Evaluation

How a finished run is scored, compared, and promoted. The headline tables are
in the [README](../README.md#reproduced-results); the outputs are under
[`results/reproduced/`](../results/reproduced/).

## Scoring a run

`scripts/evaluate.py` scores a finished training run. It reads the run's own
`config.yaml` and `checkpoints/best.pt`, so the framework, image size,
thresholds, and split manifest are never repeated on the command line; the
same command works for torchvision and Ultralytics runs.

```powershell
python scripts/evaluate.py `
  --run runs/reproduced/yolov8n `
  --dataset original_dataset
```

| Argument | Meaning | Default |
|---|---|---|
| `--run` | training run directory (`config.yaml` + `checkpoints/best.pt`) | required |
| `--dataset` | extracted official dataset download root | required |
| `--split` | `train`, `val`, `test`, or `all` | `all` |
| `--tasks` | `detection`, `counting`, or `both` | `both` |
| `--detection-backend` | `config`, `repository_ap_101`, `pycocotools_coco_eval` | `config` |
| `--ap-confidence` | export confidence for AP; counting keeps the configured one | config value |
| `--native-score-threshold` | lower a torchvision detector's own score gate (deviation) | detector default |
| `--ultralytics-native` | score with the framework's own `model.val` | off |
| `--output-dir` | results directory | `results/reproduced/<run name>` |

By default every split in the manifest is scored, each into its own
subdirectory. The command predicts the images of a split, writes the canonical
records it used, then evaluates them:

```text
<output-dir>/
├── summary.md              # every split and task in one table
├── summary.json            # the same numbers, machine-readable
├── train/
├── val/
└── test/
    ├── detection.json      # mAP@50, mAP@50:95, backend
    ├── counting.json       # aggregate and per-image-mean counting metrics
    ├── per_image.csv
    ├── metadata.json       # resolved config, command, git, input checksums
    ├── console.log
    ├── plots/{count_scatter.png,count_error_histogram.png}
    └── records/{predictions.json,targets.json}
```

Read `summary.md` first: it holds both tables for every split, so the per-split
directories only need opening for the per-image rows, the plots, or the records.
Each split writes one `metadata.json` shared by both tasks and one
`console.log`.

Splits are scored separately rather than pooled into one figure. A single
number over train, val, and test would be dominated by the training images and
could not be reported as a benchmark result. Pass `--split test` to score only
the test split. A split named in `--split` but absent from the run's manifest
is an error, not a silent skip.

`records/` is kept so a score can be re-audited without re-running inference.
`detection/` reports mAP@50 and mAP@50:95; `counting/` reports the aggregate
counting metrics, the sorted `per_image.csv`, and the `count_scatter.png` and
`count_error_histogram.png` plots. `--tasks detection` or `--tasks counting`
writes only that report.

`--output-dir` defaults to `results/reproduced/` plus the run directory's name,
so the run above writes to `results/reproduced/yolov8n/`. The directory must be
empty, so re-scoring a run needs an explicit `--output-dir`; that keeps a
previous score from being overwritten in place.

## Confidence and the score range AP sees

The shipped profiles export detections at `postprocess.confidence_threshold`
(0.5). Average precision is defined over the whole score range, so scoring only
the detections above the operating point truncates the recall tail and
penalises models unequally. `--ap-confidence` exports down to a lower
confidence for AP while counting still filters at the configured threshold:

```powershell
python scripts/evaluate.py `
  --run runs/reproduced/ssdlite `
  --dataset original_dataset `
  --split test `
  --ap-confidence 0.001
```

This is exact rather than approximate. NMS processes detections in descending
score order, so a detection below the operating point can never suppress one
above it, and re-filtering the wider export at the configured threshold
reproduces the narrow export detection for detection. It was verified on both
frameworks over the test split (92/92 images identical), and counting metrics
are unchanged to every digit.

The measured effect on AP is large, so the two numbers must not be mixed in one
table:

| run | mAP@50 at conf > 0.5 | mAP@50 full range |
|---|---|---|
| yolov8n | 0.9524 | 0.9670 |
| ssdlite | 0.5418 | 0.8304 |

torchvision detectors additionally apply their own score gate before the
repository sees an output (FCOS at 0.2, Faster R-CNN and RetinaNet at 0.05, SSD
at 0.01, SSDLite at 0.001). `--native-score-threshold` lowers it so the tail is
really available. That changes model behaviour, so the run records
`deviations: ["native detector score threshold lowered for full-range AP"]` and
the value in each split's `metadata.json`. Published-comparison runs keep the
detector defaults.

For a table that compares models across frameworks, force one AP backend with
`--detection-backend repository_ap_101` so every row shares one metric
definition, and keep the `pycocotools_coco_eval` figure as the separate
historical-method number for the torchvision profiles. The two backends agree
to four decimal places on the records measured so far, so this is about making
the claim auditable rather than about correcting a discrepancy. Both the
selected and the configured backend are recorded in `detection.json` and in the
split's `metadata.json`.

Counting matches predictions to targets with a one-to-one greedy
highest-IoU rule at `evaluation.counting_iou_threshold`, falling back to
`postprocess.iou_threshold` when it is not set, and filters detections at
`postprocess.confidence_threshold` explicitly. The headline `metrics` are
aggregated from dataset totals (a micro-average); `metrics_macro` holds the
mean over the per-image rows in `per_image.csv`. The two differ, and which one
an external publication used is not recorded here.

Ground truth comes from the official COCO annotations for both frameworks, but
the two prediction pipelines do not share a coordinate space: the torchvision
adapter returns boxes in the resized `training.image_size` space while the
Ultralytics adapter returns original image pixels. Targets are mapped into the
space of the framework that produced the predictions rather than assuming the
pipelines are identical. The AP backend follows `evaluation.backend` in the run
config (`repository_ap_101`, or `pycocotools_coco_eval` for the
historical-method torchvision profiles) and the counting IoU threshold follows
`postprocess.iou_threshold`.

## Ultralytics native validation

`--ultralytics-native` replaces repository scoring with the preserved paper
validation path, Ultralytics `model.val`, using the run's `dataset.yaml`:

```powershell
python scripts/evaluate.py `
  --run runs/reproduced/yolov8n `
  --dataset original_dataset `
  --split test `
  --tasks detection `
  --ultralytics-native `
  --output-dir results/reproduced/yolov8n-native
```

This is a different measurement, not a faster route to the same number. It
writes `native_metrics.json` under the backend name `ultralytics_native_val`,
which must not be mixed with canonical-record AP. It is rejected for a
torchvision run, and `model.val` has no counting equivalent, so it requires
`--tasks detection`. The run passes the configured
`postprocess.confidence_threshold`, `postprocess.iou_threshold`,
`evaluation.max_detections`, image size, batch size, and device explicitly, and
`evaluation_metadata.json` records the input checksums, the resolved config,
and the exact validation arguments.

Torchvision profiles that target the historical method use the
`pycocotools.coco_eval` detection backend, separate validation/final filtering,
and the recorded first-epoch warm-up.

The common run layout is:

```text
runs/reproduced/<run>/
├── metadata.json
├── config.yaml
├── checkpoints/{best.pt,last.pt}
├── logs/{console.log,training_log.csv,best_epoch.json}
├── plots/{training_loss.png,validation_metrics.png}
├── evaluation/      # promotion evidence: dataset/pretrained/evaluation + staged outputs
└── framework/       # Ultralytics only: native args/results/weights

results/reproduced/<eval-output-dir>/   # records/ stays local; everything else is tracked
├── summary.{md,json}
└── <split>/
    ├── detection.json
    ├── counting.json
    ├── per_image.csv
    ├── metadata.json
    ├── console.log
    ├── plots/{count_scatter.png,count_error_histogram.png}
    └── records/{predictions.json,targets.json}
```

## Comparing models

`scripts/compare_models.py` reads the evaluated model directories under one
results root and writes `model_comparison_<split>.{md,json}` there:

```powershell
python scripts/compare_models.py --split test
```

| Argument | Meaning | Default |
|---|---|---|
| `--results-root` | root holding one directory per evaluated model | `results/reproduced` |
| `--split` | `train`, `val`, or `test`; splits are never pooled | `test` |
| `--model` | restrict the table to one model; repeatable | every model found |
| `--variant` | read `<model>-<variant>` where it exists, e.g. `detector512` | none |

The table is refused rather than rendered when the models disagree on the AP
backend, the scored image count, or the counting IoU/confidence thresholds,
because rows measured under different definitions cannot be compared. Directories
holding an alternative scoring of a run, such as a `--ultralytics-native` output,
are not folded in, and neither are variant runs unless `--variant` names them.
Each model's recorded deviations become a footnote, and every row carries its
`study_scope`: `paper_model`, `supplementary_unreported`, or
`repository_extension`.

`scripts/predict.py` remains available for predicting a single image outside
evaluation; it requires an explicit completed checkpoint.

## Promoting a run to a verified result

A completed, scored run is still a candidate. Promotion attaches evidence and is
what turns `result_status` into `reproduced_verified`:

```powershell
python scripts/promote_run.py `
  --run runs/reproduced/yolov8n `
  --dataset original_dataset
```

`promote_run.py` assembles the evidence and promotes in one step;
`scripts/collect_evidence.py` writes the same documents without promoting, so
they can be reviewed first, and `scripts/finalize_reproduction.py` remains the
explicit promotion command that takes each document by path.

Collection derives every field from a file and refuses to guess. It writes
`<run>/evaluation/{dataset,pretrained,evaluation}.json` and stages
`<run>/evaluation/<split>_predictions.json` and `<run>/evaluation/metrics.json`,
because promotion evidence must live inside the run directory it describes:

| document | contents | source |
|---|---|---|
| `dataset.json` | DOI, record version, annotation SHA-256, split-manifest SHA-256 | the extracted download and the run's manifest |
| `pretrained.json` | base-weight identifier, official source URL, real SHA-256 | [`weights/provenance.yaml`](../weights/provenance.yaml) plus the local artifact |
| `evaluation.json` | per-split metrics, thresholds, AP backend, deviations | the run's evaluation output |

The base weight is located by the filename the registry records, in the Torch
Hub cache for torchvision or the working directory for Ultralytics. If it is not
there, collection fails and names the official URL rather than promoting a run
with an unverifiable base artifact. Where the filename encodes a digest prefix,
as torchvision's do, the located file is checked against it.

Promotion then re-hashes every recorded output, including the checkpoints, and
refuses if anything has moved or changed.

Long-running commands display `tqdm` progress bars and stage messages on the
terminal's `stderr` stream. Torchvision bars expose batch loss, running loss,
learning rate, image counts, skipped images, and CUDA memory when available;
validation bars expose processed images and detections. Training and evaluation
also append durable stage messages to the relevant `console.log`; progress-bar
redraws are terminal-only, so structured JSON on `stdout` stays parseable.
Ultralytics native progress output remains owned by Ultralytics.

## Run evidence

All fourteen runs, and the five runs of the input-size experiment, have
been promoted to `result_status: reproduced_verified` in
their `runs/reproduced/<run>/metadata.json`, which means each one carries the
resolved config, launch command, code revision and dirty state, environment,
dataset DOI/version with annotation and split-manifest digests, base-weight
identifier/source URL/digest, evaluation settings, deviations, and re-verified
SHA-256 digests for its checkpoints, predictions, and metrics. That is a
verified *repository* reproduction: it says the numbers trace to executed runs
with complete evidence, not that they match the paper's published values, which
this repository does not restate or compare against.

## Detector input

*Detector input* is the size the backbone actually received in these runs.
Every config resizes images to 512×512 first; the torchvision detectors then
resize again inside their own transform, to torchvision's defaults (800×800
for Faster R-CNN, RetinaNet and FCOS; 300×300 for SSD; 320×320 for SSDLite).
This is also how the published study ran: its author confirms that the
torchvision detectors were used unmodified. See
[Detector input size](reproduction-protocol.md#detector-input-size).

## Parameters and GFLOPs

*Params* and *GFLOPs* describe each model as it was run: parameters of the
released checkpoint, and FLOPs per image at the detector input it actually
received (the *detector input* column), so the torchvision rows are counted at
800×800, 300×300 or 320×320. FLOPs are 2 × multiply-accumulates without
post-processing (NMS), counted with `torchinfo` for torchvision and
Ultralytics' own `model_info` for Ultralytics, and cross-checked with
`torch.utils.flop_counter`
([`results/reproduced/model_complexity.json`](../results/reproduced/model_complexity.json),
which also holds every model at a common 512×512 input). Both follow the
frameworks' published conventions, which the counts reproduce: Ultralytics
models are counted after BatchNorm fusion, as Ultralytics runs them and reports
them, and the torchvision backbones' frozen BatchNorm holds no parameters.
Faster R-CNN's count is the upper bound with the full 1,000 RPN proposals;
real images yield fewer proposals and slightly fewer FLOPs. The Ultralytics
counter (thop) does not charge the matrix products inside attention, which
Ultralytics' published figures share: for RT-DETR-L and YOLO12 the
`torch.utils.flop_counter` cross-check is 2–10% higher (in the JSON).

## Regenerating the README tables and figures

The README tables are generated rather than typed; `scripts/reproduce_all.py`
runs the first two steps:

```powershell
python scripts/compare_models.py --split test
python scripts/measure_complexity.py --run runs/reproduced/yolo11m   # repeat --run per run
python scripts/make_figures.py comparison
python scripts/make_figures.py counting
python scripts/make_figures.py training                                # curves in training.md
python scripts/make_tables.py results                                  # the README results table
```
