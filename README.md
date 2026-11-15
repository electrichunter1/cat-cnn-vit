# Cat vision baselines

## Running: matched nine-model comparison on both GPUs

[The equalized 300-epoch study](experiments/equalized_300/README.md) is in progress:
all nine architectures on 5,000 / 10,000 / 19,994 photos, seeds 42/123, and
300 epochs. The 42 fresh cells are split between Mac MPS (11) and Windows CUDA
(31); 12 verified historical cells are reused. Completion requires matched
explanations for both selected and epoch-300 weights in every cell. Follow the
[Mac status](reports/equalized_300_20261115/mac-status.json),
[Windows status](reports/equalized_300_20261115/windows-status.json), and
[already verified historical endpoint gallery](reports/equalized_300_20261115/windows-gallery/README.md).

## Read the code and write up the experiments

**[Start here](START_HERE.md)** for an ordered reading route through data, CNN,
ViT, training, evaluation, and prediction. Open
[cat-cnn-vit.code-workspace](cat-cnn-vit.code-workspace) in VS Code to use the
project Python environment and view saved `.py.txt` sources as Python.

- [Current code walkthrough](docs/CODE_WALKTHROUGH.md): computation, shapes, learning, and metrics.
- [Complete Python code index](docs/CODE_INDEX.md): active modules, tests, tools, and frozen experiment sources.
- [Experiment guide](docs/EXPERIMENTS.md): connect each result to its code and protocol.
- [Write-up outline](docs/WRITEUP_OUTLINE.md): questions and evidence to develop in your own words.

The latest published study is the [twelve-run, 300-epoch DeiT-Tiny / EfficientNet-B0
comparison](reports/long_horizon_vit_20261029/README.md). Its main results use a
reused validation set. The dated sections below document earlier experiments;
their architectures, inputs, recipes, and evaluation splits differ.

## October 28: million-image Windows GPU update

All eight new scratch runs (CNN and ViT at 1,000 / 10,000 / 100,000 / 1,000,000 distinct images) completed on the Windows RTX 5070 Ti CUDA GPU. The new source has 1,281,167 raw training rows. Selected training images are unique and disjoint from validation/test pixels. The million-image subset includes 5,000 cats. On the full 50,000-row test, balanced accuracy is 79.67% for CNN and 73.46% for ViT, with important false-alarm and prevalence limits.

- [Final three-page seminar slides](reports/imagenet128_scale_20261028/Seminar-Three-Slides.pdf)
- [Editable Google Slides](https://docs.google.com/presentation/d/1L6F8CMW4DNY5-SGjTuzOV4TgDgSQIMFBxbt8cUQBQuY/edit)
- [Results, cross-domain checks and explanations](reports/imagenet128_scale_20261028/RESULTS.md)
- [Actual new heatmap gallery](reports/imagenet128_scale_20261028/gallery.html)
- [Protocol and exact counts](docs/IMAGENET_PROTOCOL.md)
- [GitHub Desktop workflow between Mac and Windows](docs/CROSS_COMPUTER_WORKFLOW.md)

The new `training.imagenet_scale` entry point requires Windows and CUDA and stops if they are unavailable. The original historical experiments below are preserved.

## October 28 audit and cross-computer workflow

The project is now versioned in the private [GitHub repository](https://github.com/electrichunter1/cat-cnn-vit). It contains **separate CNN and ViT cat-versus-non-cat models**, not a hybrid model.

The saved 100,808-image checkpoints pass the architecture and evaluation audit. **Both use the full 128×128 photo**; the ViT processes 64 patches plus its class token. Their held-out balanced accuracies remain modest: CNN **62.42%**, ViT **56.72%**. Fresh evaluation exactly reproduced all 1,232 saved probabilities for both models.

- [Full audit report](reports/interpretability_20261028/REPORT.md)
- [Interactive heatmap gallery with 16 examples](reports/interpretability_20261028/gallery.html) (download/open locally; GitHub displays HTML source)
- [What the heatmaps mean and their limits](reports/interpretability_20261028/INTERPRETATION.md)
- [Architecture tests and the center-patch question](reports/interpretability_20261028/architecture_audit.md)
- [Independent data and metric checks](reports/interpretability_20261028/evaluation_audit.md)
- [Mac and Windows GitHub Desktop workflow](docs/CROSS_COMPUTER_WORKFLOW.md)
- [Restore the frozen photos from the GitHub Release](docs/DATA_RESTORE.md)
- [October 28 Letting Claude Cook slides](https://docs.google.com/presentation/d/1L6F8CMW4DNY5-SGjTuzOV4TgDgSQIMFBxbt8cUQBQuY)

Run checks with `python -m unittest discover -s evaluation -p "test_*.py"`. After restoring images, reproduce the saved evaluation with `python -m evaluation.audit_saved_runs --device auto` and explanations with `python -m evaluation.interpret`.

Historical reports below retain the dates and experimental scope they originally describe. Saved CSV bytes and checkpoint weights remain unchanged. New evaluation supports `--manifest` to replay a frozen split on either computer; saved checkpoint weights support inference but omit optimizer/RNG states required for exact interrupted-training continuation.

## Folder layout

| Folder | Purpose | Start with |
| --- | --- | --- |
| **data/** | Download images, check labels, prepare model inputs | [cat_data.py](data/cat_data.py) |
| **data/assets/** | Photographs, six label lists, source metadata, download reports | `downloaded_images/` |
| **models/** | Define the CNN and Vision Transformer layers | [CNN](models/cat_CNN.py), [ViT](models/cat_ViT.py) |
| **training/** | Learn weights; validate after each epoch; save checkpoints | [train.py](training/train.py) |
| **evaluation/** | Measure a saved model on labeled validation/test images | [evaluate.py](evaluation/evaluate.py) |
| **inference/** | Predict cat/not-cat for one new photograph | [predict.py](inference/predict.py) |
| **runs/** | Saved model weights, settings, training history, and test predictions | `cnn_all_100808_images_seed42_20261014/`, `vit_all_100808_images_seed42_20261014/` |
| **reports/** | Experiment comparisons and recorded software/data checks | [All available training images and earlier comparisons](reports/cnn_vs_vit_all_images_20261014/REPORT.md) |
| **docs/** | Folder guide, conceptual map, PDFs, and diagrams | [Folder guide](docs/FOLDER_GUIDE.md) |

Read **data → models → training → evaluation → inference**. Download helpers are
in `data/`; the older S3-only downloader is separated in `data/legacy/`.
The root `.venv/` contains installed Python libraries, and `tmp/` holds document
working files. Neither is part of the model architecture.

Run commands **from this project folder** using `python -m package.module` as
shown below. `-m` lets Python find imports across the stage folders. Importing a
module does not start training or downloads.

Start with [the project map](docs/PROJECT_MAP.md) for the overall flow and the two
architectures. The Python files contain conceptual comments beside each major stage.

Two small PyTorch classifiers trained from scratch to predict **cat vs not-cat**
using the existing Open Images human-verified labels (`/m/01yrx`).

| Model | Architecture | Parameters |
| --- | --- | ---: |
| `models/cat_CNN.py` / `CatCNN` | Three Conv–BatchNorm–ReLU–MaxPool blocks (32, 64, 128 channels), global average pooling, dropout, linear classifier | 93,730 |
| `models/cat_ViT.py` / `CatViT` | 16×16 patch embedding, learned class token and positional embeddings, four Transformer blocks (128 dimensions, four attention heads), linear classifier | 900,482 |

Both take RGB tensors and return two raw logits. Default images are 128×128;
ViT sees 64 image patches plus its class token. Class indices are always
`not_cat=0`, `cat=1`. These are educational baselines with no pretrained weights.

## Setup

A project-local `.venv` is installed. Use its interpreter directly from this
directory, which also avoids old activation paths after the project was renamed:

```bash
.venv/bin/python -m training.train --help
```

To recreate the environment (tested with Python 3.14 on Apple Silicon):

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

`requirements-lock.txt` records every installed dependency version.
The training script chooses CUDA, Apple MPS, or CPU, in that order.

A **100-image comparison** was trained on October 7, 2026: 50 cats and 50 non-cats,
10 epochs per model, the same 416 validation images, and the same 1,232 held-out
test images. Both models start from random weights. See the
[results and exact counts](reports/cnn_vs_vit_100_images_20261007/comparison/comparison.md).
See `docs/PROFESSOR_UPDATE.md` for the original seminar explanation; the newer
experiments and results are linked below.

On **October 13, 2026**, both architectures were also trained from scratch on
**1,000 images (500 per class)** and then **10,000 images (5,000 per class)**,
with 10 epochs per run and the same training settings, validation images and
test images as the original experiment. See the [dataset-size comparison,
metrics and learning curves](reports/cnn_vs_vit_scaling_20261013/REPORT.md).
Each size uses identical image lists for CNN and ViT. The saved models are in
`runs/<cnn or vit>_<1000 or 10000>_images_seed42_20261013/`; `best.pt` is the
checkpoint selected using validation balanced accuracy. Exact results are also
available as [CSV](reports/cnn_vs_vit_scaling_20261013/scaling_results.csv).

The **100,000-image expansion is also complete**: both models trained for 10
epochs on **49,808 cats and 50,192 non-cats**, using the same frozen image list,
416 validation images and 1,232 test images. Each model received 50,000 weight
updates and took about 23 minutes for training plus validation on the Apple GPU.
Validation selected CNN epoch 2 and ViT epoch 9. The final test metrics were
independently recomputed from saved predictions. See the [full comparison and
learning curves](reports/cnn_vs_vit_100000_20261013/REPORT.md),
[exact metrics CSV](reports/cnn_vs_vit_100000_20261013/scaling_results.csv), and
`runs/<cnn or vit>_100000_images_seed42_20261013/best.pt` for the selected models.

On **October 14, 2026**, both models completed a fresh **10-epoch run on all
100,808 usable downloaded training images**: **49,808 cats and 51,000 non-cats**.
This includes every image from the prior 100,000-image run plus 808 additional
non-cat photos. The same 416 validation and 1,232 test images remained separate.
Each model received 50,410 weight updates; validation selected CNN epoch 2 and
ViT epoch 5. The CNN achieved 75.16% test accuracy, 62.42% balanced accuracy,
0.6016 macro F1 and 0.6845 AUC. The ViT achieved 72.97%, 56.72%, 0.5557 and
0.6160, respectively. See the [report, comparison plots and inference commands](reports/cnn_vs_vit_all_images_20261014/REPORT.md)
and [exact metrics CSV](reports/cnn_vs_vit_all_images_20261014/scaling_results.csv).
Selected checkpoints are saved in
`runs/<cnn or vit>_all_100808_images_seed42_20261014/best.pt`.
All available refers to the downloaded training collection; the complete source
dataset is still not downloaded. The earlier experiments are preserved.

## Dataset

The expected human-verified positive counts are:

| Official split | Expected cat IDs | Verified cat images | Verified not-cat images |
| --- | ---: | ---: | ---: |
| Train | 56,747 | 49,808 | 51,000 |
| Validation | 350 | 350 | 66 |
| Test | 1,038 | 1,038 | 194 |
| Total | 58,135 | 51,196 | 51,260 |

The October 13 expansion downloaded **44,834 additional non-cat photos**. All
**102,456** currently available labeled images passed full decoding and exact-file
duplicate checks again before the October 14 all-images experiment. See the current
[availability counts](reports/cnn_vs_vit_all_images_20261014/dataset_availability.json)
and [image audit](reports/cnn_vs_vit_all_images_20261014/image_audit.json).

**6,939 training cat IDs remain unretrieved.** Recovery probes encountered
unavailable URLs and repeated HTTP 429 rate limits. This does not establish that
every missing original has been deleted. `data/assets/dataset_status.json` is the
older September 30 snapshot; `cat_thumbnail_bulk_report.json` preserves that
recovery attempt. The original full dataset remains incomplete even though the
October 14 experiment used every usable downloaded training image.

Images live at `data/assets/downloaded_images/<split>/<cat or not_cat>/<id>.jpg`.
The original six text manifests are the label authority. Files in the wrong
class/split and repeated IDs across splits are rejected. Unlisted files are
ignored. Negatives use explicit `Confidence=0` cat annotations; a missing cat
annotation is never assumed to mean not-cat. The 426,035 listed training
negatives have **not** all been downloaded; 51,000 are now available. The original
human-verified training annotations contain **482,782** distinct cat/not-cat IDs
in total, so they cannot provide a one-million-image experiment. Repeated epochs
or augmented versions of a photo do not count as additional unique images.

The standard CVDF S3 mirror contains only the densely annotated subset, while
the local label files cover the larger image-label dataset. Completing the
remaining cats therefore requires official metadata linking to original
images. The current availability and image audits linked above distinguish label
coverage from successfully downloaded, decoded files. The operation reports and
per-image provenance preserve recovery details.

Resume image downloads using the filtered metadata already saved locally:

```bash
.venv/bin/python -m data.prepare_cats --thumbnail-only --workers 24
```

The command validates existing files, skips valid images, retries failures, and
writes each new image atomically. Official thumbnail images are preferred.
Smaller public Flickr sizes are attempted when the preferred size is unavailable;
original-image fallbacks are saved as RGB JPEGs with a maximum edge of 1024
pixels. Source URLs and any transformation are recorded in
`data/assets/cat_download_provenance.jsonl`. This downloads the requested image
identities at usable training resolutions, not every original-resolution file.
Omit `--thumbnail-only` to retry original-image fallbacks when that service is
accessible; original retrieval was rate-limited during this setup.
`data/recover_cat_public_urls.py` retains supplemental URLs obtained from Flickr's
public oEmbed metadata, with separate provenance from the official dataset CSV.

For a fresh metadata rebuild or a read-only image integrity audit:

```bash
.venv/bin/python -m data.build_cat_sources
.venv/bin/python -m data.prepare_cats --audit-only --report data/assets/cat_integrity_audit.json
```

The metadata builder uses the macOS `curl` command to stream and filter the
official 2.68 GB metadata file, retaining only cat records. The filtered CSV
preserves attribution and original checksums; the JSON and provenance sidecar
record URL mappings, metadata version, and source-manifest hash.

Full-image resize and normalization are shared by both architectures.
Horizontal flips and mild color jitter apply only to training. The supplied
train/validation/test boundaries are preserved. Validation selects the best
checkpoint by **balanced accuracy**; the test set is never used during training.
Inverse-frequency cross-entropy balances training classes while still using
every available training image in an epoch. Validation loss is unweighted.

## Train

The completed small comparison used these settings for **each** architecture:

```bash
.venv/bin/python -m training.train --model cnn --train-per-class 50 --epochs 10 --batch-size 20 --image-size 128 --lr 0.0003 --weight-decay 0.0001 --seed 42 --device mps --num-workers 2
.venv/bin/python -m training.train --model vit --train-per-class 50 --epochs 10 --batch-size 20 --image-size 128 --lr 0.0003 --weight-decay 0.0001 --seed 42 --device mps --num-workers 2
```

`--train-per-class 50` means **100 total unique training images**. Ten epochs
present those same images 1,000 times in total, with random training augmentation.
Both models receive 50 optimizer updates. The validation set is not reduced.
Exact output paths and image manifests are in the saved comparison folder.

The following commands start a new run using **all currently available training
images**. The completed October 14 experiment used a frozen manifest and the
explicit settings in its [runner](reports/cnn_vs_vit_all_images_20261014/run_experiment.py).

```bash
.venv/bin/python -m training.train --model cnn --epochs 10
.venv/bin/python -m training.train --model vit --epochs 10
```

The two commands use the available images and shared preprocessing. For an exact
comparison, freeze a training manifest and pass it to both runs with
`--train-manifest`; do not change the downloaded collection during the experiment.
Each run records its exact train and validation file lists, hashes, seed, class
counts, weights, device, and settings.

For quick code checks:

```bash
.venv/bin/python -m training.train --model cnn --epochs 1 --train-per-class 128 --val-per-class 32 --num-workers 0
.venv/bin/python -m training.train --model vit --epochs 1 --train-per-class 128 --val-per-class 32 --num-workers 0
```

Options include `--batch-size`, `--image-size`, `--lr`, `--seed`, `--device`,
and `--output`. ViT image size must be divisible by 16. If memory is tight,
reduce batch size. `--num-workers 0` makes data loading easier to debug.
Subset flags select seeded per-class samples, not the first filenames.

Use `--train-manifest path/to/train_manifest.csv` to train from an exact frozen
`path,target` list. This is an alternative to `--train-per-class`. Every entry
must belong to the official training split and match its label; repeated entries
are rejected. This prevents later downloads from changing the examples between
the CNN and ViT runs and permits explicitly recorded, unequal class counts.

Each new `runs/<model>_<timestamp>/` contains:

- `best.pt` and `last.pt`: portable model checkpoints.
- `config.json`: architecture/training settings and dataset counts.
- `train_manifest.csv`, `validation_manifest.csv`: exact image lists.
- `history.jsonl`: losses, accuracy, balanced accuracy, precision/recall,
  per-class and macro F1, ROC AUC, confusion matrices, and separate train/validation times.

The script verifies that `best.pt` can be reconstructed and used for prediction.
Existing run directories cannot be overwritten accidentally.

## Evaluate and predict

Replace the example checkpoint path with your completed run:

```bash
.venv/bin/python -m evaluation.evaluate runs/smoke_cnn/best.pt --split validation
.venv/bin/python -m inference.predict runs/smoke_cnn/best.pt /absolute/path/to/image.jpg
```

To save a full test evaluation for a newly trained checkpoint:

```bash
.venv/bin/python -m evaluation.evaluate /path/to/new/run/best.pt --split test --batch-size 64 --output /path/to/new/run/test
```

The output folder contains `metrics.json`, `manifest.csv`, and `predictions.csv`.
Existing output folders are protected from overwrite. `evaluation/compare.py`
checks that two completed runs used identical splits and settings, verifies
metrics against their saved predictions, and writes a comparison with an
always-cat baseline. Recreate a report in a **new** folder with:

```bash
.venv/bin/python -m evaluation.compare runs/cnn_100_images_seed42_20261007 runs/vit_100_images_seed42_20261007 --output reports/my_comparison
```

After selecting a final model, use `python -m evaluation.evaluate <checkpoint> --split test` once
for its held-out result. Softmax outputs are scores, not calibrated confidence.
The small validation negative class (66 images) also limits metric precision.

## Verification scope

The original setup included short one-epoch runs using 256 training and 64 validation
images per model, plus checkpoint reloads. These checks establish that real
image loading, gradient updates, validation, and serialization work. They are
**not full training runs or trustworthy model-quality benchmarks**. Test images
were decoded for data integrity but not scored during that original setup.
`reports/verification.json` records additional CPU/MPS weighted-loss and gradient
checks, real-image smoke results, and matching manifest hashes for the models.

The October 7 experiment is a separate, actual 100-image training comparison.
Its plan and image lists were saved before training. Train/validation/test IDs
are disjoint, and no exact duplicate file bytes cross those selected splits.
Six automated checks cover AUC, tie handling, confusion-derived metrics, and
the evaluation loop: `.venv/bin/python -m unittest evaluation.test_metrics`.
This one-seed pilot does not establish which architecture is better in general.

## Sources

- [Open Images V7 downloads and label format](https://storage.googleapis.com/openimages/web/download_v7.html)
- [CVDF mirror scope and full-dataset original URLs](https://github.com/cvdfoundation/open-images-dataset)
- [PyTorch Transformer documentation](https://docs.pytorch.org/docs/main/generated/torch.nn.TransformerEncoder.html)
- [PyTorch MPS support](https://docs.pytorch.org/docs/main/notes/mps.html)
