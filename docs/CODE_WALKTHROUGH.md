# Understanding the cat classifiers

Start with [the reading route](../START_HERE.md). This guide describes the current
small PyTorch pipeline. The [experiment guide](EXPERIMENTS.md) connects it to saved
versions and the later EfficientNet / DeiT studies. Multiple studies have
completed training; their own reports record the results and limitations.

## 1. The question and the files

Given one photograph, predict **not-cat (class 0)** or **cat (class 1)**. The
classifier makes an image-level decision. Its architecture is the arrangement of
layers; its weights are the numbers learned during training.

```text
Image files + labels
    → data/cat_data.py: select a split and prepare tensors
    → DataLoader: stack examples into batches
    → models/cat_CNN.py OR models/cat_ViT.py: calculate two logits
    → training/train.py: compare with labels and update weights
    → validation: select a checkpoint
    → evaluation/evaluate.py: measure the selected checkpoint
    → inference/predict.py: classify a new photograph
```

Every `.py` file is source code. A `.pt` file stores learned state and metadata.
A manifest lists which images belong to an experiment. JSON and CSV files record
settings, measurements, and predictions. Files ending in `.py.txt` under
`reports/` preserve later experiment sources; VS Code displays them as Python.

## 2. Data: turn a photograph into numbers

Read [data/cat_data.py](../data/cat_data.py), starting at `build_dataset`.
`_read_manifests` reads the six original Open Images label lists: two classes for
each of train, validation, and test. It rejects conflicting ownership of an image
ID across classes or splits. `build_dataset` matches IDs to available JPEGs,
records missing images, and can select a seeded subset. A label row does not
imply its photograph downloaded successfully.

`CatDataset` stores paths and labels. `__getitem__` opens one photograph, converts
it to RGB, applies a transform, and returns `(image, target)`. Pixels load when
needed rather than keeping all photos in RAM. `build_transform` performs:

1. Resize using the specified preprocessing mode.
2. During baseline training, randomly flip and mildly vary color/brightness.
3. Convert RGB bytes to floating-point values in `[0, 1]`.
4. Normalize each channel with fixed mean and standard-deviation constants.

The current `training.train` command defaults to **letterbox** preprocessing.
[FullFrameResize](../data/full_frame.py) fits the entire photo into a square,
preserves aspect ratio, and pads unused space with a fixed mean-like RGB color.
The lower-level `build_transform` / `build_dataset` functions retain a historical
**stretch** default, so direct callers must choose the appropriate mode. Stretch
keeps the field of view but changes aspect ratio. Some earlier ImageNet files
were already center-cropped by their provider; resizing them does not recover
the original scene. Check each experiment's preprocessing record.

A typical image tensor has shape `[3, 128, 128]`: channels, height, width.
A DataLoader stacks examples into `[B, 3, 128, 128]` with targets `[B]`. `B` is
batch size. Validation, test, and prediction omit random augmentation.

## 3. CNN: learn local filters and summarize their responses

Read [models/cat_CNN.py](../models/cat_CNN.py). `__init__` constructs layers once;
`forward` applies them whenever the trainer calls `model(images)`.

Three blocks each contain convolution, BatchNorm, ReLU, and max pooling.
Convolution uses the same learned local filters across image positions.
BatchNorm tracks feature statistics; ReLU introduces nonlinearity; pooling
reduces the spatial grid. The default shape changes are:

```text
[B, 3, 128, 128]
    → [B, 32, 64, 64]
    → [B, 64, 32, 32]
    → [B, 128, 16, 16]
    → global average pooling → [B, 128]
    → dropout + linear classifier → [B, 2]
```

The final 16×16 feature grid covers the prepared image; it is not a 16×16 crop.
Global average pooling summarizes every spatial position in each channel. The
linear layer returns two **logits**, raw scores ordered `[not_cat, cat]`. This
baseline has 93,730 trainable parameters.

## 4. ViT: relate patch representations through attention

Read [models/cat_ViT.py](../models/cat_ViT.py). The original `CatViT` embeds
non-overlapping 16×16 patches with a learned convolutional projection. A 128×128
image creates 64 patch tokens, each represented by 128 numbers.

```text
[B, 3, 128, 128]
    → patch projection → [B, 128, 8, 8]
    → flatten grid and transpose → [B, 64, 128]
    → prepend learned class token → [B, 65, 128]
    → add learned position vectors
    → four Transformer encoder blocks
    → normalize and read token zero → [B, 128]
    → linear classifier → [B, 2]
```

Self-attention mixes information between tokens. Each block also has a
feedforward network, normalization, and residual paths. Four attention heads
represent different learned relationships; they are not four fixed image regions.
The class token is a learned starting vector that gathers information through the
blocks. It is neither the target label nor the center patch.

The original ViT has 900,482 trainable parameters and random initial weights.
The later DeiT-Tiny has a different definition and recipe; see the
[latest-study route](EXPERIMENTS.md#read-the-latest-study).

## 5. Training: use error to change weights

Read [training/train.py](../training/train.py), starting at `main`. It parses
settings, seeds random generators, chooses a device, creates separate training
and validation loaders, constructs a model, and configures AdamW. The baseline
supports CUDA, Apple MPS, and CPU through `choose_device`.

`run_epoch` contains the core computation:

```python
optimizer.zero_grad(set_to_none=True)
logits = model(images)
loss = criterion(logits, targets)
loss.backward()
nn.utils.clip_grad_norm_(model.parameters(), 1.0)
optimizer.step()
```

Weighted cross-entropy compares logits with known labels; class weights account
for training class counts. Cross-entropy consumes logits directly. `backward`
computes gradients: how loss changes with each learned parameter. Clipping limits
their total norm. `optimizer.step` changes weights using gradients and AdamW's
state. Clear gradients before the next batch because PyTorch accumulates them.

One **epoch** is one pass over the training loader. One **optimizer update**
occurs per training batch. More photos at the same epoch count also means more
updates, so epoch count alone does not describe equal compute across sizes.

## 6. Validation: choose weights without training on these images

Calling `run_epoch` without an optimizer switches to evaluation mode and disables
gradient recording. Dropout stops dropping features and BatchNorm uses saved
running statistics. The baseline compares validation **balanced accuracy** after
each epoch. Improvement saves `best.pt`; `last.pt` records the latest epoch.
Config, history, and manifests preserve settings, measurements, and image lists.

Reloading `best.pt` checks that it produces finite outputs of the right shape;
that check does not establish accuracy. Validation influences model selection,
so its score is not a fresh test estimate. The 300-epoch study also reports fixed
milestone windows; those differ from its selected-best checkpoint results.

## 7. Evaluation: measure the selected model

Read [evaluation/evaluate.py](../evaluation/evaluate.py). `load_checkpoint`
reconstructs architecture and weights. The evaluator restores saved preprocessing
and execution policy, then scores a labeled split. `--output` saves metrics,
image manifest, and per-image predictions. `--manifest` replays a frozen selection.

The confusion matrix uses true classes as rows and predicted classes as columns,
both ordered `[not_cat, cat]`:

| | Predict not-cat | Predict cat |
| --- | ---: | ---: |
| Actually not-cat | True negative (TN) | False positive (FP) |
| Actually cat | False negative (FN) | True positive (TP) |

`classification_metrics` in the trainer computes the following; the implementation
uses guarded denominators for empty classes/predictions:

- Accuracy: `(TP + TN) / total`.
- Cat recall: `TP / (TP + FN)` — fraction of cats found.
- Cat precision: `TP / (TP + FP)` — fraction of cat predictions that are right.
- Balanced accuracy: average of cat recall and not-cat recall.
- Macro F1: average of the two classes' F1 scores.

[evaluation/metrics.py](../evaluation/metrics.py) computes ROC AUC from scores,
including tied-score handling. AUC measures ranking across cutoffs.
An always-cat classifier can have high accuracy on a cat-heavy split but only
50% balanced accuracy. With rare cats, false positives can make cat precision low
despite useful recall. Report class prevalence and both error types.

[evaluation/compare.py](../evaluation/compare.py) checks matching image lists and
recomputes metrics from saved predictions. `test_*.py` files check software
behavior; these unit tests are distinct from the held-out image test split.

## 8. Inference: use learned weights on one new photo

Read [inference/predict.py](../inference/predict.py). It loads a checkpoint,
prepares one photo using saved preprocessing, adds a batch dimension, and
calculates scores under inference mode. No target label is needed.

`argmax` chooses the larger logit. With two classes, cat wins when its softmax
score exceeds 0.5; an exact tie goes to class zero, not-cat. Softmax values sum
to one but are not automatically calibrated probabilities of being correct.
Historical provider-cropped checkpoints require explicit prepared-input handling;
the CLI checks this rather than silently changing raw-photo preprocessing.

## 9. Where the later experiments fit

[training/imagenet_scale.py](../training/imagenet_scale.py) coordinates the
Windows/CUDA size experiments. ImageNet source/cache modules under `data/` verify
provenance and prepare shared inputs. Explanation/replay programs under
`evaluation/` inspect saved results.

Subset search, EfficientNet scaling, DeiT comparison, and the 300-epoch study
preserve exact sources in their own `reports/` folders. They depend on
experiment-specific Windows `work/` directories, caches, and receipts. Reading
a `.py.txt` snapshot requires no GPU; running it requires its original environment
and inputs. Renaming one file alone does not recreate the study.

Use [EXPERIMENTS.md](EXPERIMENTS.md) for each study's code and evidence,
[CODE_INDEX.md](CODE_INDEX.md) for every Python source, and
[WRITEUP_OUTLINE.md](WRITEUP_OUTLINE.md) to develop your own explanation.
