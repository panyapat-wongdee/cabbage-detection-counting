# Cabbage Detection and Counting

[![CI](https://github.com/panyapat-wongdee/cabbage-detection-counting/actions/workflows/ci.yml/badge.svg)](https://github.com/panyapat-wongdee/cabbage-detection-counting/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Paper DOI](https://img.shields.io/badge/paper-10.1109%2FKST65016.2025.11003298-informational.svg)](https://doi.org/10.1109/KST65016.2025.11003298)
[![Checkpoints](https://img.shields.io/badge/checkpoints-v1.0.0-success.svg)](https://github.com/panyapat-wongdee/cabbage-detection-counting/releases/tag/reproduced-checkpoints-v1.0.0)

Source code and reproducibility materials for **A Comparative Study of Deep
Learning Models for Cabbage Detection and Counting in Drone Imagery**
([KST 2025](https://doi.org/10.1109/KST65016.2025.11003298)).

Counting cabbages from drone images is a detection problem with a different
question at the end: not "how well are boxes ranked?" but "how many plants are
in this field?". This repository trains fourteen detectors on the same UAV
dataset, scores them on both questions separately, and publishes the evidence
and the trained checkpoints.

**Main findings on the 92-image test split (3,419 cabbages):**

- **The best detector is not the best counter.** YOLO12m has the highest
  mAP@50:95 (0.7340); FCOS has the highest counting F1 (0.9562).
- **Small models count well.** YOLO11n reaches a counting F1 of 0.9525 with
  2.58 M parameters and 4.0 GFLOPs, against 32.06 M and 251.0 for FCOS.
- **mAP hides counting errors.** RT-DETR-L misses the fewest cabbages (FNR
  0.0205) but over-counts by 13.0%; YOLO26m's total is the closest to the truth
  (+2.3%).

Each model was trained once, so differences of a few thousandths are not
meaningful; see [Limitations](#limitations).

<p align="center">
  <img src="docs/figures/counting_example.jpg" width="820"
       alt="The same drone image of a cabbage field scored by two models side by side. Left, YOLO12m: 45 true positives, 4 false positives, no missed cabbage. Right, FCOS: 44 true positives, 3 false positives, 1 missed cabbage. Every false positive of both models lies on a plant cut by the image border. Blue boxes are correct detections, orange boxes false positives, dashed violet boxes annotated cabbages the model missed.">
</p>

*One test image scored by the models with (a) the highest mAP@50:95, YOLO12m‡,
and (b) the highest counting F1, FCOS, exactly as the counting metric matches
them: each prediction above confidence 0.5 is matched one-to-one to an
annotated cabbage at IoU ≥ 0.5. The image was chosen as typical for both
models (per-image F1 0.957 for each, within 0.008 of that model's median over
the test split). Every false positive of both models lies on a plant cut by
the image border. A single image illustrates the metric; the table below ranks
the models. Image from
Yokoyama, Matsui & Tanaka, [doi:10.17632/5cp2dyjczk.2](https://doi.org/10.17632/5cp2dyjczk.2),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); boxes, labels and
legend added by this repository. Regenerate with `scripts/make_figures.py detection`.*

**Contents:** [Quick start](#quick-start-use-a-released-checkpoint) ·
[Results](#reproduced-results) ·
[Input-size experiment](#controlled-experiment-detector-input-size) ·
[Reproducing the study](#reproducing-the-study) · [Dataset](#dataset) ·
[Training and evaluation](#training-and-evaluation) ·
[Installation](#installation) · [Limitations](#limitations) ·
[Citation](#citation) · [License](#license)

## Quick start: use a released checkpoint

The best checkpoint of every run is attached to the
[`reproduced-checkpoints-v1.0.0`](https://github.com/panyapat-wongdee/cabbage-detection-counting/releases/tag/reproduced-checkpoints-v1.0.0)
release (*Reproduced checkpoints v1.0.0: fourteen detection models and five input-size variants*), one archive per run with its licence and notices. Download one, check it against
`SHA256SUMS`, unpack it, and predict an image:

```powershell
python -m pip install -e ".[training]"

python scripts/predict.py `
  --config configs/ultralytics/yolo11n.yaml `
  --checkpoint yolo11n/augmented/best.pt `
  --source path/to/image.png `
  --output predictions.json
```

The configs select the first NVIDIA GPU (`cuda:0`). On a machine without one,
add `--device cpu`.

The output is one JSON record per image with a box, score, and class for every
detection above the config's confidence threshold (0.5). Ultralytics boxes are
in original image pixels; torchvision boxes (`configs/torchvision/*.yaml`) are
in the resized `training.image_size` space. Choose a model from the table
below: FCOS and YOLO11n give the best counting balance, and YOLO26n is the
smallest download (5.4 MB).

How the archives are built from the verified runs and uploaded is the
maintainer procedure in [`docs/releases/publishing.md`](docs/releases/publishing.md).

## Reproduced results

Fourteen models were trained and scored on equal footing.
Nine of them are the paper-scope models: Faster R-CNN, SSD, RetinaNet, FCOS, YOLOv8n, YOLOv8m,
YOLO11n, YOLO11m, and RT-DETR-L. SSDLite† is a repository model that did not
appear in the paper (`study_scope: supplementary_unreported`), and YOLO12‡ and
YOLO26‡ were added after the study (`repository_extension`).

Every number below was measured by this repository, at code revision `b0ee13d`
with a clean working tree; the publication itself is referenced citation-only,
and none of its tables are copied or compared against here. Sorted by
mAP@50:95; bold marks the best value in each accuracy column (highest mAP and
F1, lowest FDR and FNR, count error closest to zero):

| model | framework | detector input | Params (M) | GFLOPs | mAP@50 | mAP@50:95 | count error | FDR | FNR | F1 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| YOLO12m‡ | ultralytics | 512×512 | 20.11 | 43.0 | 0.9685 | **0.7340** | +0.0591 | 0.0840 | 0.0298 | 0.9423 |
| YOLO26m‡ | ultralytics | 512×512 | 20.35 | 43.4 | 0.9687 | 0.7289 | **+0.0228** | 0.0649 | 0.0436 | 0.9456 |
| RT-DETR-L | ultralytics | 512×512 | 31.99 | 67.4 | 0.9721 | 0.7157 | +0.1302 | 0.1333 | **0.0205** | 0.9197 |
| YOLO11m | ultralytics | 512×512 | 20.03 | 43.3 | 0.9723 | 0.7156 | +0.0538 | 0.0774 | 0.0278 | 0.9467 |
| FCOS* | torchvision | 800×800 | 32.06 | 251.0 | 0.9732 | 0.7133 | +0.0366 | 0.0607 | 0.0263 | **0.9562** |
| YOLO12n‡ | ultralytics | 512×512 | 2.56 | 4.0 | 0.9679 | 0.7047 | +0.0366 | 0.0674 | 0.0333 | 0.9493 |
| YOLO11n | ultralytics | 512×512 | 2.58 | 4.0 | 0.9703 | 0.6956 | +0.0316 | 0.0621 | 0.0325 | 0.9525 |
| Faster R-CNN* | torchvision | 800×800 | 41.30 | 267.9 | **0.9739** | 0.6811 | +0.0339 | 0.0645 | 0.0328 | 0.9511 |
| YOLO26n‡ | ultralytics | 512×512 | 2.38 | 3.3 | 0.9586 | 0.6780 | -0.0407 | 0.0613 | 0.0994 | 0.9192 |
| RetinaNet* | torchvision | 800×800 | 32.17 | 253.9 | 0.9607 | 0.6779 | +0.0825 | 0.1181 | 0.0453 | 0.9169 |
| YOLOv8m | ultralytics | 512×512 | 25.84 | 50.4 | 0.9700 | 0.6676 | +0.0684 | 0.0903 | 0.0281 | 0.9398 |
| YOLOv8n | ultralytics | 512×512 | 3.01 | 5.2 | 0.9670 | 0.5999 | +0.0442 | 0.0770 | 0.0363 | 0.9429 |
| SSD* | torchvision | 300×300 | 23.75 | 60.9 | 0.9497 | 0.5920 | -0.0573 | 0.0422 | 0.0971 | 0.9295 |
| SSDLite*† | torchvision | 320×320 | 2.21 | 0.8 | 0.8304 | 0.4781 | -0.4466 | **0.0217** | 0.4586 | 0.6970 |

\* the torchvision rows lowered the detector's own score gate so AP covers the
full score range; that deviation is recorded in each split's `metadata.json`.
Counting metrics are micro-averaged over the split at IoU 0.5 and confidence
0.5; `count error` is signed, so a positive value is an over-count.

† SSDLite was not one of the architectures compared in the paper, so its row
must not be read as a published comparison. It is the clearest case for
reporting counting separately: it misses 46% of the cabbages (FNR 0.4586) while
being the *most* precise model on the ones it does report (FDR 0.0217).

‡ YOLO12 and YOLO26 were never part of the study. Their profiles copy the
YOLO11 profile of the same size setting for setting. RT-DETR-L and YOLO26 are
end-to-end detectors and apply no NMS; every other model applies NMS.

*Detector input* is the size the backbone actually received: the torchvision
detectors resize again inside their own transform, so the main table compares
models at different input sizes (see
[Detector input size](docs/reproduction-protocol.md#detector-input-size)).
*Params* and *GFLOPs* describe each model as it was run; the counting
conventions are in
[Parameters and GFLOPs](docs/evaluation.md#parameters-and-gflops).

![Two scatter plots. (a) mAP@50:95 against GFLOPs at each model's own detector input on a log scale, bubble area proportional to parameters: the medium YOLO models, YOLO12m highest, reach the top mAP at about 43 GFLOPs, while Faster R-CNN, RetinaNet and FCOS spend 250 to 270 GFLOPs for similar or lower accuracy. (b) mAP@50:95 against counting F1: FCOS has the highest F1, and RT-DETR-L, YOLO26n and RetinaNet have the lowest F1 apart from SSDLite.](docs/figures/model_comparison_test.png)

*(a) Detection accuracy against computation, with each model at the GFLOPs of
its own run as in the table (the torchvision detectors at 800×800, 300×300 or
320×320), bubble area proportional to parameters; bubbles are translucent where
the medium YOLO models overlap. (b) Detection accuracy against counting F1.
SSDLite lies outside both plotted ranges. Circles are torchvision, triangles
Ultralytics; hollow marks † and tinted marks ‡. Vector version:
[`model_comparison_test.svg`](docs/figures/model_comparison_test.svg).*

![Four scatter plots of predicted against annotated cabbages per test image. FCOS and YOLO26m follow the diagonal, with totals 3.7% and 2.3% too high. RT-DETR-L lies above it on 83 of 92 images, 13.0% too high in total. SSDLite falls far below it, most of all on images with more than 70 cabbages, 44.7% too low in total.](docs/figures/count_agreement_test.png)

*Predicted against annotated cabbages for each of the 92 test images; the
dashed line is a perfect count. Shown are the best counting F1 (FCOS), the
closest total (YOLO26m‡), and the largest over-count and under-count (RT-DETR-L,
SSDLite†). On the seven images with more than 70 cabbages, SSDLite reports only
22% as many as are annotated. Regenerate with `scripts/make_figures.py counting`.*

All per-split tables, per-image rows, plots, and provenance are under
[`results/reproduced/`](results/reproduced/); train and validation splits are
reported there separately and are never pooled with test. Every run is
`reproduced_verified`: its numbers trace to an executed run with complete,
hashed evidence. That is not a claim that they match the paper's values. See
[Promoting a run](docs/evaluation.md#promoting-a-run-to-a-verified-result).

## Controlled experiment: detector input size

The torchvision rows above use each detector's own internal resize, so the
table compares architectures at different input sizes. The five
`configs/torchvision/detector_input_512/` profiles repeat those runs with a
single change: the detector keeps the configured 512×512 input. (SSD at 512 is
SSD300 with its 300-pixel anchor steps cleared, not the SSD512 architecture.)
Every other setting, the split, and the scoring are identical:

| model | detector input | GFLOPs at that input | mAP@50 | mAP@50:95 | count error | FDR | FNR | F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| FCOS* | 800×800 (torchvision default) | 251.0 | 0.9732 | 0.7133 | +0.0366 | 0.0607 | 0.0263 | 0.9562 |
| FCOS* | 512×512 (configured image_size) | 102.7 | 0.9723 | 0.6789 | +0.0322 | 0.0655 | 0.0354 | 0.9493 |
| Faster R-CNN* | 800×800 (torchvision default) | 267.9 | 0.9739 | 0.6811 | +0.0339 | 0.0645 | 0.0328 | 0.9511 |
| Faster R-CNN* | 512×512 (configured image_size) | 126.2 | 0.9712 | 0.6495 | +0.0067 | 0.0526 | 0.0462 | 0.9506 |
| RetinaNet* | 800×800 (torchvision default) | 253.9 | 0.9607 | 0.6779 | +0.0825 | 0.1181 | 0.0453 | 0.9169 |
| RetinaNet* | 512×512 (configured image_size) | 103.9 | 0.9547 | 0.6378 | +0.0927 | 0.1298 | 0.0491 | 0.9087 |
| SSD* | 300×300 (torchvision default) | 60.9 | 0.9497 | 0.5920 | -0.0573 | 0.0422 | 0.0971 | 0.9295 |
| SSD* | 512×512 (configured image_size) | 175.3 | 0.8954 | 0.6131 | -0.0980 | 0.0302 | 0.1252 | 0.9199 |
| SSDLite*† | 320×320 (torchvision default) | 0.8 | 0.8304 | 0.4781 | -0.4466 | 0.0217 | 0.4586 | 0.6970 |
| SSDLite*† | 512×512 (configured image_size) | 2.1 | 0.7108 | 0.4352 | -0.5180 | 0.0158 | 0.5256 | 0.6402 |

- **Faster R-CNN, RetinaNet, FCOS (800 → 512):** mAP@50:95 falls by 0.032–0.040
  at 41–47% of the compute, while counting F1 moves by at most 0.008.
- **SSD (300 → 512):** mAP@50:95 rises by 0.021 but mAP@50 falls by 0.054 and
  FNR rises from 0.097 to 0.125, at 2.9× the compute.
- **SSDLite (320 → 512):** worse on every metric except FDR, which falls from
  0.022 to 0.016 as the model reports even fewer cabbages; FNR rises from 0.46
  to 0.53. Its low recall is therefore not explained by the smaller input.

With all fourteen models at a common 512×512 input, the medium YOLO models lead
mAP@50:95 (YOLO12m 0.7340, YOLO26m 0.7289); the best torchvision model, FCOS,
ranks seventh at 0.6789, behind RT-DETR-L and the small YOLO11n and YOLO12n as
well. Its counting lead does not survive the smaller input either: at 512×512
YOLO11n has the highest counting F1 (0.9525), ahead of Faster R-CNN (0.9506)
and FCOS (0.9493). That table is generated as
[`results/reproduced/model_comparison_test_detector512.md`](results/reproduced/model_comparison_test_detector512.md):

```powershell
python scripts/compare_models.py --split test --variant detector512
python scripts/make_tables.py input-size                               # the table above
```

These runs are a repository experiment, not a reproduction of the paper. Their
checkpoints are released beside the others as `<model>-detector512` archives
and must be used with their `detector_input_512` configs.

## Reproducing the study

One command re-runs every experiment from a clean checkout: it trains,
evaluates, and promotes all nineteen runs, then builds the cross-model tables
and the parameter and FLOP counts.

```powershell
python scripts/reproduce_all.py --dataset original_dataset --dry-run   # print the plan
python scripts/reproduce_all.py --dataset original_dataset
```

It needs the official dataset download under `original_dataset/` (see
[Dataset](#dataset)), the exact research environment in `requirements.txt`
plus the package (`python -m pip install -r requirements.txt` then
`python -m pip install -e ".[training,analysis,dev]"`), and a CUDA GPU. The
Ultralytics YOLO view under `prepared/` is built on the first run, and the
pretrained weights are downloaded by torchvision and Ultralytics from their
official sources. The runs take many GPU hours; the script can be stopped and
started again, skipping promoted runs and resuming an interrupted one at
evaluation or promotion. It refuses to start while tracked files have
uncommitted changes, because every run records the commit it trained at.

Every run is scored with one AP backend (`cabbage_detection.ap_101`) on the
recovered fold (320 train / 46 validation / 92 test images), so the rows share
one metric definition. Detection (mAP@50, mAP@50:95) and counting (count
error, FDR, FNR, F1 at IoU 0.5 and confidence 0.5) are reported separately.

## Dataset

The dataset is external and the dataset is not included here. Download
**Version 2** from the [official Mendeley Data record](https://data.mendeley.com/datasets/5cp2dyjczk/2),
follow its CC BY 4.0 attribution requirements, and keep the unmodified
extracted hierarchy outside Git. The dataset article is *An instance
segmentation dataset of cabbages over the whole growing season for UAV
imagery*, DOI `10.1016/j.dib.2024.110699`; the separate dataset record is *An
annotated image dataset of cabbages for instance segmentation*, DOI
`10.17632/5cp2dyjczk.2`. Details are documented in [`docs/dataset.md`](docs/dataset.md).

### Split

All 458 images and 17,621 annotated cabbages of Version 2 are used, in one
fixed split, [`splits/fold1_recovered.csv`](splits/fold1_recovered.csv):

| split | images | share | annotated cabbages | cabbages per image |
|---|---:|---:|---:|---:|
| train | 320 | 69.9% | 12,397 | 38.7 |
| validation | 46 | 10.0% | 1,805 | 39.2 |
| test | 92 | 20.1% | 3,419 | 37.2 |
| **total** | **458** | 100% | **17,621** | 38.5 |

The split was recovered from the original study's fold-1 data rather than
regenerated, so the reproduced runs use the same image membership; it is not an
official split published with the dataset, and how that membership was
originally drawn is not recorded. Every split contains images from all three
fields (Kaizu, Sunomata, Yoro) and all eight capture months, every image
contains at least one annotated cabbage, and image sides range from 515 to
1000 pixels before the 512×512 resize. The validation split selects
checkpoints; the test split is scored only for reporting.

Validate the official local download and build the ignored Ultralytics view in
one step:

```powershell
python scripts/prepare_dataset.py `
  --format all `
  --dataset-root original_dataset `
  --manifest splits/fold1_recovered.csv `
  --output prepared/fold1_yolo `
  --link-mode hardlink
```

The combined command validates the official COCO source consumed by
torchvision, then materializes only the YOLO view. The manifest records image
identifiers only; it does not redistribute image or annotation bytes. Use `--format validate` for validation
only or `--format yolo --output ...` for the narrow conversion operation.

## Training and evaluation

One configuration file drives each training run, and one command scores it:

```powershell
python scripts/train.py --config configs/ultralytics/yolov8n.yaml
python scripts/evaluate.py --run runs/reproduced/yolov8n --dataset original_dataset
python scripts/compare_models.py --split test
```

The primary configs under `configs/torchvision/` and `configs/ultralytics/`
encode a parameter-aligned revised augmented protocol; the `no_augmentation`
profiles beside them preserve the recovered no-augmentation settings and are
not reproduced results. Run directories are immutable, so a run never
overwrites an earlier one.

| topic | document |
|---|---|
| profiles, smoke checks, run directories, checkpoint selection | [`docs/training.md`](docs/training.md) |
| metrics, AP score range, native validation, comparison, promotion | [`docs/evaluation.md`](docs/evaluation.md) |
| every config field and its provenance | [`docs/configuration.md`](docs/configuration.md) |
| implemented protocol and its deviations | [`docs/reproduction-protocol.md`](docs/reproduction-protocol.md) |
| everything else | [documentation index](docs/README.md) |

## Installation

Python 3.11 or newer is supported. Install the experiment/runtime dependencies,
the package, and development tests from the repository root:

```powershell
python -m pip install -e ".[training,dev]"
pytest -q
```

On Windows, add `--prefer-binary` if pip starts compiling a dependency from
source and fails for lack of a C++ compiler. A new release of a transitive
dependency (for example `stringzilla`, pulled in by Albumentations) can reach
PyPI before its Windows wheel does; `--prefer-binary` selects the newest
version that already has one.

The combined `training` extra installs the torchvision and Ultralytics
adapter dependencies together. It is a convenience union of the two
framework extras; the narrow installs below remain available when only one
adapter is needed.

All entry points under `scripts/` bootstrap the repository's `src/` directory
when they are run from the project root, so `PYTHONPATH` does not need to be
set before each command. Installing the package editable remains recommended
for reusable environments and console entry points.

Install framework extras only when running a framework adapter:

```powershell
python -m pip install -e ".[torchvision,dev]"
python -m pip install -e ".[ultralytics,dev]"
```

Add the `analysis` extra (`torchinfo`) to re-measure parameters and GFLOPs
with `scripts/measure_complexity.py`.

`requirements.txt` remains the exact CUDA research environment lock. It is
separate from the lightweight contribution install and should be used on a
reproduction machine with the matching CUDA wheel index. See
[`docs/reproducibility.md`](docs/reproducibility.md) for environment notes.

## What lives where

The repository tracks the evidence; the weights are release assets.

| artifact | size | location |
|---|---|---|
| evaluation metrics, per-image rows, plots, per-split provenance | 5.9 MB | Git, under [`results/reproduced/`](results/reproduced/) |
| run metadata, config, training logs, curves, promotion evidence | 6.1 MB | Git, under `runs/reproduced/<run>/` |
| best checkpoints of all nineteen runs | 2.4 GB | `reproduced-checkpoints-v1.0.0` release assets |
| `checkpoints/last.pt`, Ultralytics `framework/`, prediction record dumps | — | not published; regenerable from a checkpoint |

Evidence stays in Git because a release asset can be replaced while Git history
cannot, and a `reproduced_verified` claim has to be checkable after the fact.
The checkpoints are too large for Git (eight exceed GitHub's 100 MB per-file
limit) and are identified by the SHA-256 digests the tracked metadata records,
so a download can be verified against them.

```text
src/cabbage_detection/   reusable configuration, data, evaluation, metrics, and figure code
configs/                 framework-specific experiment YAML files
scripts/                 repository-root CLI entry points
tests/                   lightweight CPU-only tests
runs/reproduced/         training run evidence (metadata, logs, plots, promotion documents; checkpoints stay local)
results/reproduced/      evaluation outputs from actual repository runs (records/ stays local)
docs/                    dataset, licensing, reproducibility, and release notes
docs/figures/            README figures, regenerated by scripts/make_figures.py
```

## Limitations

- The external dataset is not bundled and must be obtained separately; the one
  example image in `docs/figures/` is an attributed CC BY 4.0 adaptation.
- Reproduction requires framework versions, model weights, and compute not needed by the lightweight tests.
- Historical experiment files are private provenance inputs and are not part of the public tree.
- Paper content remains external; the reproduced numbers come from executed repository runs
  and are not presented as a verified reproduction of the published values.
- The raw `records/` prediction dumps are not tracked in Git; their SHA-256 checksums are.
- Every model was trained once, with one seed, on one split (fold 1: 320 / 46 /
  92 images). No run was repeated, so run-to-run variance is unmeasured and
  differences of a few thousandths in mAP or F1 are not evidence of a better
  model.
- The torchvision detectors resize internally to 800×800, 300×300 or 320×320
  after the configured 512×512 resize, as the published study also did; the
  main table therefore compares models at different input sizes. The
  controlled 512×512 experiment isolates that effect for the five models it
  covers.
- GFLOPs follow each framework's published counting convention; the
  Ultralytics counter omits the matrix products inside attention, so RT-DETR-L
  and YOLO12 are undercounted by 2–10% relative to `torch.utils.flop_counter`.

## Citation

If you use the research, cite:

> P. Wongdee and K. Teeyapan, “A Comparative Study of Deep Learning Models for Cabbage Detection and Counting in Drone Imagery,” 2025 17th International Conference on Knowledge and Smart Technology (KST), DOI: [`10.1109/KST65016.2025.11003298`](https://doi.org/10.1109/KST65016.2025.11003298).

Also cite the external cabbage dataset as described in [`docs/dataset.md`](docs/dataset.md).
The paper PDF is not distributed by this repository; cite the IEEE record by
title and DOI. See [`CITATION.cff`](CITATION.cff) for machine-readable paper
citation metadata.

## Contributing and security

See [`CONTRIBUTING.md`](CONTRIBUTING.md) for development setup and research
fidelity requirements. Report vulnerabilities through the private process
described in [`SECURITY.md`](SECURITY.md).

## License

The revised repository source is released under Apache-2.0. Apache-2.0 applies
only to repository materials explicitly covered by it; it does not relicense
the IEEE paper, external dataset or publications, third-party software,
pretrained weights, or Ultralytics-derived models.

Fine-tuned torchvision weights are intended to carry Apache-2.0 for the
author's releasable contribution while retaining the upstream BSD-3-Clause
notice and MS COCO provenance. Fine-tuned Ultralytics weights are
`AGPL-3.0-only` under Ultralytics' default terms and require the corresponding
source and notices. Pretrained weights are not distributed here; obtain them
from the official sources recorded in [`weights/provenance.yaml`](weights/provenance.yaml).

The external dataset remains CC BY 4.0. The `weights/` registry records the
multi-license boundary, exact source URLs, and release-sidecar requirements.
Historical checkpoints used for the paper's reported results are not
redistributed. Newly trained checkpoints are released only after their own
framework, dataset, and provenance terms are recorded. This documentation is
not legal advice.
