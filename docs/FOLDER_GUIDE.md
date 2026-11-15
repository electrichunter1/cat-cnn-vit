# Where everything lives

[Start here](../START_HERE.md) · [All Python files](CODE_INDEX.md) ·
[Experiment sources and results](EXPERIMENTS.md)

The active code is grouped by its job below. Exact source copies for completed
experiments remain with their reports. Use the experiment guide when describing
a historical result rather than assuming today's modules are the same version.

**DATA — `data/`**

| Useful file | Input | Output / job |
| --- | --- | --- |
| `cat_data.py` | Local photographs + label manifests | RGB tensors and labels for either model |
| `full_frame.py` | A rectangular photograph | Aspect-preserving resize, padding, and preprocessing contracts |
| `imagenet128.py`, `imagenet128_source.py` | Provider-prepared ImageNet source | Verified historical cache and subsets |
| `imagenet_fullframe.py`, `imagenet_fullframe_source.py` | Original-resolution ImageNet source | Verified full-photo cache and provenance |
| `dataset_picker.py` | Official annotation CSVs | Six train/validation/test ID lists |
| `build_cat_sources.py` | Training cat IDs + official source metadata | Image URL lookup and filtered CSV |
| `recover_cat_public_urls.py` | Missing IDs + existing source metadata | Supplemental public URLs |
| `prepare_cats.py` | IDs, URLs, and existing images | Verified JPGs and download/audit reports |
| `legacy/downloader.py` | IDs + public S3 mirror | Older download option; requires boto3/botocore |

Actual data is in **`data/assets/`**, including
`downloaded_images/<train|validation|test>/<cat|not_cat>/`. The six `*_cat.txt`
and `*_not_cat.txt` files define labels and split membership. CSVs, URL JSONs,
provenance, and download reports remain together so data recovery can resume.
The old `assets/.venv/` is retained; use the project-root `.venv/` for this pipeline.

**MODELS — `models/`**

`cat_CNN.py` learns local image patterns with convolutional layers.
`cat_ViT.py` turns patches into tokens and relates them through attention.
Both accept an image batch and return two raw scores per image.
`execution.py` restores checkpoint-specific numerical execution settings.
The later EfficientNet / DeiT model factories are linked in the experiment guide.

**TRAIN + VALIDATE — `training/train.py`**

Input: labeled training and validation batches + a selected architecture.
Training changes weights; validation measures them without updates.
Output: `runs/<run>/best.pt`, `last.pt`, settings, image manifests, and metrics.
Shared device, checkpoint, and metric helpers also live here; importing those
helpers from another stage does not execute its training entry point.

`training/imagenet_scale.py` is the separate protocol-controlled Windows/CUDA
size-study runner. Later subset and 300-epoch trainer snapshots live under
their study folders in `reports/`; see the experiment guide for dependencies.

**TEST — `evaluation/evaluate.py`**

Input: a saved checkpoint + labeled validation or test images.
Output: accuracy, balanced accuracy, F1, ROC AUC, and a confusion matrix as JSON.
With `--output`, also save the exact image manifest and each image's prediction.
Use validation while choosing a checkpoint; reserve test for the final assessment.

`metrics.py` computes ROC AUC from probability scores. `compare.py` reads two
completed runs and their `test/` folders, checks that their image lists match,
recalculates metrics from saved predictions, and writes Markdown/CSV/JSON reports.
`test_metrics.py` contains small automated checks of metric math and the evaluation
loop; those code checks do not train either image model.

`interpret.py` / `imagenet_explain.py` produce saved-model explanations.
The audit, replay, result-verification, and paired-preprocessing programs check
the identity and numerical consistency of experiment artifacts. The complete
index lists these tools and the existing `test_*.py` implementation checks.

**INFERENCE — `inference/predict.py`**

Input: a saved checkpoint + one new image, with no known label required.
Output: a cat/not-cat prediction and softmax scores. No weights are updated.

**DATASET TOOLS — `scripts/`**

Dataset restoration and archive audits live here alongside ImageNet preparation,
streaming coordination, and benchmark preparation tools. `build_code_index.py`
rebuilds the complete linked Python catalog without importing experiment code.

**RESULTS + DOCUMENTATION**

`runs/` holds experiment outputs; `reports/` holds verification records and
comparison summaries. Each run's `test/` folder holds held-out test predictions.
`docs/PROJECT_MAP.md` explains the conceptual flow. `docs/pdf/` and
`docs/diagrams/` contain the existing seminar materials. Those exported files
are September 30 snapshots and may show the original filenames/layout; use
this guide and the [current README](../README.md) for current commands.

**HOW TO RUN** — from the project root:

```bash
# Read available training options without starting training.
.venv/bin/python -m training.train --help

# Use the existing small-check checkpoint on a photograph.
.venv/bin/python -m inference.predict runs/smoke_cnn/best.pt /absolute/path/to/photo.jpg

# Evaluate a checkpoint on validation images.
.venv/bin/python -m evaluation.evaluate runs/smoke_cnn/best.pt --split validation

# Download preparation options, without starting downloads.
.venv/bin/python -m data.prepare_cats --help
```

The earlier flat Python files now live under their stage folders. `ImageLabels/`
became `data/assets/`, `output/pdf/` became `docs/pdf/`, and `output/diagrams/`
became `docs/diagrams/`. Existing checkpoints and historical run records are
preserved; recorded absolute paths in old reports/CSV manifests describe the
original run and are not rewritten. Future runs record the new paths.
