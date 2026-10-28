# Cat vision project: folders, code, and infrastructure

Detailed reading guide for the Letting Claude Cook first-year seminar. Based on the files in `/Users/maxnguyen/Desktop/Bruh Moment`, inspected September 30, 2026; paths updated October 1, 2026. Historical source-line numbers refer to the original snapshot. See [the current folder guide](FOLDER_GUIDE.md) and root README for navigation and runnable commands.

**Project status:** Two model architectures and their shared experiment pipeline are implemented. Full training has not started. Earlier small smoke runs performed real gradient updates to check that the code works; they do not establish model quality. No training was launched while preparing this guide.

## 1. What the system actually does

This is a local Python experiment for **binary image classification**. Given a whole photograph, the model returns two scores: `not_cat` and `cat`. It does not draw a box around a cat, identify individual cats, or classify breeds. The comparison is between a convolutional neural network (CNN) and a Vision Transformer (ViT), both initialized from random weights.

There are two workflows. Data preparation uses the network to collect image files and audit them. Model training reads those local files, updates numerical weights, and writes experiment results. Once the data and Python packages are present, the model scripts do not need an online service.

```text
Official labels + image-source metadata
                 |
       Download and integrity checks
                 |
    data/assets/downloaded_images/
                 |
    data/cat_data.py: Dataset + transforms
                 |
       PyTorch DataLoader batches
                 |
     models/cat_CNN.py  OR  models/cat_ViT.py
                 |
        two scores per image
                 |
 training/train.py: loss -> gradients -> updated weights
                 |
 runs/: checkpoints + settings + metric history
                 |
   evaluation/evaluate.py / inference/predict.py: use saved weights
```

**Architecture** means the arrangement of mathematical layers. **Weights** are the numbers learned by those layers. **Infrastructure** is the surrounding machinery: the Python environment, files, data checks, device selection, batch loading, and saved records that let the experiment run consistently.

Read the guide in order once. Later, use pages 2-4 to navigate the project, pages 5-10 to follow the computation, and pages 11-14 to understand results, limitations, and commands. Code excerpts reproduce the relevant logic; surrounding checks are explained in prose.

Source anchors: `training/train.py:17-19, 62-89, 110-197`; `models/cat_CNN.py:7-65`; `models/cat_ViT.py:7-97`.

<!-- PAGEBREAK -->
# 2. The folder map

The root directory is `/Users/maxnguyen/Desktop/Bruh Moment`. The tree below groups repetitive reports; it does not list every image or log.

```text
Bruh Moment/
  data/                     Downloads, labels, transforms, and dataset loading
    cat_data.py
    dataset_picker.py
    build_cat_sources.py
    recover_cat_public_urls.py
    prepare_cats.py
    legacy/downloader.py    Historical S3 downloader; separate dependencies
    assets/                 Original ImageLabels contents, with images intact
      downloaded_images/{train,validation,test}/{cat,not_cat}/
      *_cat.txt, *_not_cat.txt
      oidv7-*-annotations-human-imagelabels.csv
      train_cat_sources.csv, cat_original_urls.json, cat_public_urls.json
      dataset_status.json, *_report.json, *_audit.json, *.jsonl, *.log
      .venv/                Older environment; use project-root .venv
  models/                   cat_CNN.py and cat_ViT.py
  training/                 train.py: weight updates and epoch validation
  evaluation/               evaluate.py: score a saved checkpoint
  inference/                predict.py: classify a new image
  runs/                     Saved checkpoints, configurations, and logs
  reports/                  Historical verification and layout checks
  docs/                     Guides, pdf/, and diagrams/
  tmp/                      Document-generation working files
  .venv/                    Current project Python environment
  .vscode/                  Editor preferences
  README.md                 Start here for current commands
  requirements.txt          Direct dependency versions
  requirements-lock.txt     Recorded full package versions
  .gitignore                Intended Git exclusions
```

**File formats:** `.py` contains executable Python; `.txt` contains image IDs; `.csv` holds rows and columns; `.json` holds one structured object; `.jsonl` holds one JSON object per line, useful for appending records; `.pt` stores a PyTorch checkpoint; `.md` is readable documentation. `__pycache__/` contains automatically generated Python bytecode, and `.DS_Store` is Finder metadata.

Source: current directory inventory. `{cat,not_cat}` in this diagram means two separate folders, not a literal folder name.

<!-- PAGEBREAK -->
# 3. Python setup and local infrastructure

## Which Python environment to use

Use the **root `.venv`**, which records Python 3.14.6. A virtual environment is a project-specific interpreter and package directory. It avoids depending on whichever package versions happen to be installed globally. The nested `data/assets/.venv` records an older Python 3.12.8 environment; it is not the environment used for the current model setup.

```bash
cd '/Users/maxnguyen/Desktop/Bruh Moment'
# Choose the interpreter explicitly, avoiding stale activation paths:
.venv/bin/python -m training.train --help
```

Activation changes which `python` the shell finds first. Calling `.venv/bin/python` explicitly is less ambiguous. The existing VS Code settings prefer Conda as an environment manager; they do not prove that the root `.venv` is selected in the editor.

| Component | What it contributes |
| --- | --- |
| PyTorch 2.14.1 | Tensors, neural-network layers, gradients, optimizers, devices, checkpoints. |
| TorchVision 0.29.1 | Image resize, flip, color jitter, tensor conversion, normalization. |
| Pillow 12.3.0 | Opens, decodes, checks, converts, and saves images. |
| NumPy 2.5.3 | Available numerical library; the trainer currently uses its random seed. |
| Requests 2.34.2 | Listed dependency; current download transport actually invokes system curl. |
| Python standard library | Paths, CSV/JSON, command-line arguments, hashing, threads, timing, file locks. |

`requirements.txt` pins the direct dependencies. `requirements-lock.txt` records the wider installed package set. These improve repeatability, but do not package macOS, hardware, system curl, or every execution setting. The older `data/legacy/downloader.py` imports `boto3`/`botocore`, which are not in the root dependency list.

## Where work runs

`choose_device()` selects CUDA if available, otherwise Apple MPS, otherwise CPU. MPS is PyTorch's Apple GPU backend. An explicitly requested unavailable accelerator raises an error. Data loading uses CPU processes; batches and the model move to the selected compute device. Downloading uses threads waiting on network requests, a different form of concurrency.

The current setup has no web server, database, cloud job scheduler, container configuration, or distributed trainer. Files are its storage layer. At inspection, downloaded images occupied about 8.8 GiB, the root environment 783 MiB, and smoke-run outputs 8.5 MiB (`du` disk-usage estimates).

Source anchors: `.venv/pyvenv.cfg`; `data/assets/.venv/pyvenv.cfg`; requirements files; `.vscode/settings.json`; `training/train.py:25-34, 139-147`.

<!-- PAGEBREAK -->
# 4. How images and labels become a dataset

## Labels are separate from pixels

The large Open Images CSVs contain annotations, not the photographs themselves. `data/dataset_picker.py` scans rows for the cat label `/m/01yrx`. For that label, `Confidence=1` becomes a cat ID and `Confidence=0` becomes an explicit not-cat ID. A photograph without a cat annotation is not automatically a negative. The six text manifests preserve the supplied train, validation, and test boundaries. [S1]

The picker uses a `seen` set to avoid repeated IDs within each source file. If a source contained contradictory cat rows for one ID, this simple picker would keep the first encountered label; it is not a general annotation-conflict auditor. The downstream loader separately rejects contradictions present across the written manifests.

## The acquisition scripts have different jobs

**`data/build_cat_sources.py`** reads the training cat manifest and streams the official image-source metadata in ranged chunks. Its default is eight workers with eight-MiB chunks. It checks the server's content range and ETag, handles text split across chunks, and retains matching cat records. Outputs include a filtered CSV, URL lookup JSON, and source/manifest provenance. It finds sources; it does not download image pixels.

**`data/recover_cat_public_urls.py`** looks up supplemental public Flickr URLs for selected missing cats. It matches photo IDs between official metadata and returned URLs, excludes square-crop renditions, records separate provenance, and limits requests to at most four per second. HTTP 429 stops dispatch of new lookups. It also supports a returned video poster when the source identity matches.

**`data/prepare_cats.py`** verifies cat manifests against annotations, fully decodes existing files, skips valid images, and retries missing or corrupt files. It tries metadata thumbnails and smaller renditions, then originals and CVDF when enabled. `--thumbnail-only` omits original/CVDF fallback. `--public-recovery-only` narrows retries to supplemental sources. The older S3 `data/legacy/downloader.py` remains available, but the richer preparation script handles the current recovery workflow.

## Why the extra infrastructure matters

Downloads first go into `.part` files and become final JPGs only after validation. Original downloads require an official MD5 match before orientation correction and resizing to a maximum edge of 1,024 pixels. Thumbnails keep source bytes. Pillow verification plus full pixel decoding checks usability. Reports record failures; JSONL provenance records successful source URLs and transformations.

A file lock prevents two preparation processes from running together; a leftover lock filename alone does not mean a process is active. Retries use backoff, HTTP 429 creates a shared cooldown, and downloads stop if free space drops below 10 GiB. Default concurrency is 24 download threads and eight audit threads. This script manages cats; the negative-image audit is a separate recorded artifact.

Source anchors: `data/dataset_picker.py:17-61`; `data/build_cat_sources.py:20-183`; `data/recover_cat_public_urls.py:24-174`; `data/prepare_cats.py:67-125, 167-332, 335-541`.

<!-- PAGEBREAK -->
# 5. data/cat_data.py: the shared input pipeline

Both models use this file. That keeps model comparisons from accidentally using different class indices, images, or preprocessing.

| Function or class | Responsibility |
| --- | --- |
| `_resolve_roots()` | Accept the project root, data, assets, or downloaded_images and locate images/manifests. |
| `_read_manifests()` | Read all six manifests; validate ID syntax and reject conflicting class/split ownership. |
| `build_dataset()` | Match available JPG files to their manifest; reject misplaced files; optionally sample a seeded subset. |
| `CatDataset` | Store selected paths/targets and load one transformed image when indexed. |
| `build_transform()` | Build the common preprocessing sequence, with augmentation only for training. |
| `dataset_summary()` | Report selected, available, missing, and ignored counts separately. |

The class map is explicit: `{"not_cat": 0, "cat": 1}`. It never relies on alphabetical folder order. A manifest-listed file in the wrong class or split is an error. An unlisted JPG is ignored with a warning. Missing files are counted but do not prevent a run, provided each class has at least one available image.

`CatDataset.__len__()` returns the selected sample count. `__getitem__(index)` opens that sample with Pillow, converts it to RGB, applies the transform, and returns `(image_tensor, target)`. This is **lazy loading**: paths stay in memory, while images are decoded as needed. A later decode failure raises an error naming the file rather than silently changing the sample set.

```python
# Logic from build_transform(), in execution order:
Resize((128, 128), interpolation=BILINEAR)
RandomHorizontalFlip()              # training only
ColorJitter(brightness=0.1,          # training only
            contrast=0.1, saturation=0.1)
ToTensor()
Normalize(mean=(0.485, 0.456, 0.406),
          std=(0.229, 0.224, 0.225))
```

Resize preserves the full field of view but stretches non-square images into a square. `ToTensor()` turns ordinary RGB pixel values into floating-point values in [0, 1] with shape `[3,128,128]`. Normalization then applies `(value - mean) / standard_deviation` per color channel, so normalized values can be negative or exceed one. These are fixed ImageNet-style constants, not statistics estimated from these cats, and they do not imply pretrained weights.

The training flip has default probability 0.5; mild color variation discourages reliance on identical pixel appearance. Validation and prediction omit randomness. If `limit_per_class` is set, the loader samples reproducibly using a seed incorporating the split and class. A DataLoader groups samples into `[B,3,128,128]` images and `[B]` integer targets; `B` means batch size.

Source anchors: `data/cat_data.py:18-61, 64-105, 108-169`.

<!-- PAGEBREAK -->
# 6. models/cat_CNN.py: a convolutional baseline

`CatCNN` inherits from `nn.Module`, the PyTorch base class that registers layers and parameters. `__init__()` constructs layers once; `forward()` describes how an input passes through them. Calling `model(images)` invokes that forward computation. Merely importing or constructing the class does not train it.

```python
in_channels = 3
for out_channels in (32, 64, 128):
    blocks.extend([
        nn.Conv2d(in_channels, out_channels,
                  kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(kernel_size=2),
    ])
    in_channels = out_channels
self.features = nn.Sequential(*blocks)
```

The `*blocks` syntax unpacks the list into `Sequential`, which runs layers in order. A convolution slides learned 3x3 filters across the image and combines input channels to produce feature maps. Filters can learn useful local patterns, but their interpretation is learned rather than manually specified. Padding preserves width and height before pooling.

Batch normalization uses batch/spatial statistics during training and stored running statistics during evaluation. ReLU replaces negative activations with zero, adding nonlinearity. Max pooling keeps the maximum in each 2x2 region and halves spatial dimensions. No convolution bias is learned here; BatchNorm supplies trainable scale and shift.

| Stage | Tensor shape at default resolution |
| --- | --- |
| Input RGB batch | `[B,3,128,128]` |
| First block: 3 -> 32 channels, then pool | `[B,32,64,64]` |
| Second block: 32 -> 64, then pool | `[B,64,32,32]` |
| Third block: 64 -> 128, then pool | `[B,128,16,16]` |
| Adaptive average pooling to 1x1 | `[B,128,1,1]` |
| Flatten; dropout with probability 0.1 | `[B,128]` |
| Linear layer: 128 -> 2 | `[B,2]` |

Global average pooling averages each final feature map into one number. It keeps the classifier small and allows different input sizes without changing its 128 inputs. Dropout randomly zeroes some features during training; it is inactive during evaluation. The final linear layer computes two raw scores, called **logits**. It does not apply softmax.

The model has **93,730 trainable parameters**: 93,024 convolution weights, 448 BatchNorm scale/shift parameters, and 258 classifier weights/biases. Running BatchNorm statistics are saved buffers, not trainable parameters. The optional `input_size` is checked and stored but does not force that forward size; the model accepts RGB floating tensors with height and width at least eight.

Source anchors: `models/cat_CNN.py:7-35, 37-65`. Minimum-size checks do not guarantee every tiny batch/spatial combination will satisfy BatchNorm during training.

<!-- PAGEBREAK -->
# 7. models/cat_ViT.py: turn an image into tokens

The ViT represents image regions as a sequence of vectors. At the default resolution, a 128x128 image contains an 8x8 grid of 16x16 patches: **64 patches**. Each RGB patch contains 16 x 16 x 3 = 768 numbers, which a learned projection maps to an embedding of length 128.

```python
self.patch_embedding = nn.Conv2d(
    3, embed_dim, kernel_size=patch_size, stride=patch_size
)
self.class_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
self.position_embedding = nn.Parameter(
    torch.zeros(1, self.num_patches + 1, embed_dim)
)
```

This convolution implements a shared linear projection of non-overlapping patches: kernel and stride both equal 16. It is the patch embedding stage, not the CNN's repeated local feature hierarchy. `nn.Parameter` marks the class token and position table as values to optimize. Although allocated as zeros above, both are then initialized with small truncated-normal random values.

```python
patches = self.patch_embedding(images).flatten(2).transpose(1, 2)
class_tokens = self.class_token.expand(images.shape[0], -1, -1)
tokens = torch.cat((class_tokens, patches), dim=1)
tokens = self.embedding_dropout(tokens + self.position_embedding)
tokens = self.encoder(tokens)
return self.head(self.norm(tokens[:, 0]))
```

| Operation | Shape / meaning |
| --- | --- |
| RGB input | `[B,3,128,128]` |
| Patch projection | `[B,128,8,8]` |
| `flatten(2)` | `[B,128,64]`: merge the two spatial axes. |
| `transpose(1,2)` | `[B,64,128]`: token axis before feature axis. |
| Prepend expanded class token | `[B,65,128]`: 64 patches plus one summary token. |
| Positions, dropout, four encoder blocks | Shape remains `[B,65,128]`. |
| Select `tokens[:,0]`, normalize, classify | `[B,128]` -> `[B,2]`. |

The class token is one shared learnable vector expanded across the batch, not a separate parameter for every photograph. Attention lets it collect information from patch tokens. Learned positional embeddings provide each slot's position; without position information, this form of attention does not inherently know the patches' spatial ordering.

The constructor checks that image size is divisible by patch size and embedding width is divisible by the number of attention heads. Each encoder layer is constructed separately, giving it its own random initialization. The forward pass requires the exact square resolution configured for that model, unlike the CNN's flexible pooling.

Source anchors: `models/cat_ViT.py:14-77, 79-97`.

<!-- PAGEBREAK -->
# 8. What happens inside the Transformer

The four encoder blocks come from PyTorch's `TransformerEncoderLayer`. Each uses width 128, four attention heads, feedforward width 512, GELU activation, and dropout 0.1. `batch_first=True` selects `[batch,tokens,features]`. `norm_first=True` applies layer normalization before the attention and feedforward sublayers. [S2]

Conceptually, each block performs:

```text
x = x + dropout(self_attention(layer_norm(x)))
x = x + dropout(feedforward(layer_norm(x)))

feedforward: 128 -> 512 -> GELU/dropout -> 128
```

This is explanatory pseudocode, not a replacement implementation. The residual additions retain a direct path for the existing representation. LayerNorm normalizes each token's feature vector; it differs from the CNN's BatchNorm and does not maintain batch running averages.

## Self-attention, step by step

For each token, learned projections form a **query** (what information to seek), a **key** (how to match it), and a **value** (what information to pass along). A query is compared with all keys; a softmax turns those comparisons into weights; a weighted sum of values becomes that token's updated information.

```text
For one head: Attention(Q,K,V) = softmax(Q K^T / sqrt(32)) V
Four heads, each with 128 / 4 = 32 feature dimensions
Conceptual attention weights: [B,4,65,65]
```

Every token can communicate with every other token, including the class token. There is no causal mask as in next-token language generation. The code returns classification scores and does not expose attention maps. An optimized backend may avoid materializing the conceptual attention matrix explicitly.

## Parameter budget and compute

| ViT component | Trainable parameters |
| --- | ---: |
| Patch projection: 128 x (3 x 16 x 16) + 128 | 98,432 |
| Class token + 65-position embedding table | 8,448 |
| Four encoder layers: 198,272 each | 793,088 |
| Final LayerNorm + two-output linear head | 514 |
| Total | 900,482 |

The ViT has about **9.61 times** the CNN's parameters. This is a comparison of these two concrete baselines; it does not isolate architecture from capacity. Attention's pairwise part scales quadratically with token count. Doubling image width/height at fixed patch size changes 64 patch tokens into 256; including the class token, 65 becomes 257, making pairwise comparisons about 15.6 times larger. Other operations and backend behavior also determine actual runtime, so parameter counts alone do not predict speed.

Source anchors: `models/cat_ViT.py:47-77`; parameter arithmetic from the implemented layers; [S2].

<!-- PAGEBREAK -->
# 9. training/train.py: assembling one experiment

`training/train.py` is the entry point that joins data, model, optimizer, and outputs. It uses `argparse` to turn terminal flags into settings. Functions can also be imported by evaluation and prediction. The bottom `if __name__ == "__main__": main()` guard prevents an import from starting training and is important when worker processes import modules on macOS.

| Setting | Default | Effect |
| --- | --- | --- |
| `--model` | Required: cnn or vit | Selects the architecture. |
| `--epochs` | 10 | Number of complete training passes. |
| `--batch-size` | 64 | Images used in each update. |
| `--image-size` | 128 | Shared preprocessing resolution. |
| `--lr` | 0.0003 | AdamW learning rate. |
| `--weight-decay` | 0.0001 | AdamW parameter shrinkage setting. |
| `--device` | auto | CUDA, then MPS, then CPU. |
| `--num-workers` | 2 | Processes preparing image batches. |
| `--seed` | 42 | Starting random seed. |
| Per-class subset flags | Not set | Use all available split images unless limited. |

The setup sequence is:

1. Parse flags and validate basic values, including ViT divisibility by 16.
2. Seed Python, NumPy, and PyTorch; select a compute device.
3. Build separate training and validation datasets through `data/cat_data.py`.
4. Create DataLoaders. Training shuffles with a seeded generator; validation does not shuffle. Pinned host memory is enabled only for CUDA.
5. Construct the selected model and move it to the device.
6. Count training labels, compute inverse-frequency loss weights, and construct AdamW.
7. Create a new run directory; save configuration and exact selected file lists.
8. Run the requested epochs, saving metrics and checkpoints; reload the best checkpoint to verify it can predict.

With the currently available 55,974 training images and batch size 64, one full epoch would have **875 batches**, including a final smaller batch. No setting drops that final batch. This count describes the current data snapshot; later downloads can change it.

`make_model()` is a small factory: it chooses `CatCNN` or `CatViT` and configures image size. The CLI does not expose every constructor option. Changing ViT width/depth or CNN dropout directly would also require preserving those settings in checkpoint reconstruction. There is no learning-rate scheduler, automatic early stopping, mixed-precision mode, or distributed training loop in this baseline.

Source anchors: `training/train.py:25-42, 110-165, 167-197`.

<!-- PAGEBREAK -->
# 10. One training batch, explained

`run_epoch()` handles both training and validation. Passing an optimizer enables training; omitting it disables gradient calculation and switches the model to evaluation behavior. This shares metric logic while ensuring dropout and BatchNorm behave appropriately in each phase.

```python
images, targets = images.to(device), targets.to(device)
optimizer.zero_grad(set_to_none=True)
logits = model(images)
loss = criterion(logits, targets)
loss.backward()
nn.utils.clip_grad_norm_(model.parameters(), 1.0)
optimizer.step()
```

**Move inputs:** data and model must be on a compatible device. **Clear gradients:** PyTorch normally accumulates them, so each batch starts fresh. **Forward:** the model maps pixels to two logits per image. **Loss:** cross-entropy compares those scores with the correct class. **Backward:** automatic differentiation computes how the loss changes with each parameter. **Clip:** gradient norm is limited to 1.0 to reduce unusually large updates. **Step:** AdamW changes the parameters using those gradients and its internal estimates.

The loss receives raw logits and integer labels; softmax is not applied first. PyTorch cross-entropy incorporates the needed log-softmax calculation. Validation passes no class weights and no optimizer. The code checks that loss is finite before using it. [S3]

## Why this project weights classes

There are 49,808 cats and 6,166 explicit not-cats in the current training set. Without an imbalance-aware evaluation, a model could look successful by frequently predicting the majority class. The code uses every selected training image and changes each class's contribution to loss:

```text
weight[c] = N / (2 * count[c])
not_cat: 55,974 / (2 * 6,166)  = 4.5389
cat:     55,974 / (2 * 49,808) = 0.5619
```

These weights are recomputed from the selected run's samples. A balanced smoke subset therefore has weights of one for both classes. Weighted loss is not oversampling, and it does not guarantee equal numbers of classes within a batch or calibrated prediction scores.

For epoch logging, each batch loss is multiplied by its effective denominator: the sum of target weights during training, or image count without weighting. The final sum is divided by the accumulated denominator. This avoids an incorrect average of unequal batch means. Training and validation losses still measure different conditions: weighting and augmentation are applied only during training, and training predictions are collected while weights are changing.

Source anchors: `training/train.py:62-89, 144-147, 167-174`; [S3].

<!-- PAGEBREAK -->
# 11. Evaluation, metrics, and individual predictions

The predicted class during metric collection is `logits.argmax(1)`: the index of the larger score. `classification_metrics()` summarizes a confusion matrix whose rows are the true classes and columns are predicted classes, both ordered `not_cat`, then `cat`.

| True / predicted | Predicted not_cat | Predicted cat |
| --- | --- | --- |
| True not_cat | True negative (TN) | False positive (FP) |
| True cat | False negative (FN) | True positive (TP) |

| Metric | Formula and interpretation |
| --- | --- |
| Accuracy | `(TP + TN) / N`: fraction of all images classified correctly. |
| Cat recall | `TP / (TP + FN)`: fraction of actual cats found. |
| Not-cat recall | `TN / (TN + FP)`: fraction of actual negatives rejected correctly. |
| Balanced accuracy | Average of the two recalls; gives each class equal importance. |
| Cat precision | `TP / (TP + FP)`: fraction of cat predictions that are correct. |
| Cat F1 | `2TP / (2TP + FP + FN)`: combines precision and recall. |

The implementation guards zero denominators with `max(denominator, 1)`, yielding zero for undefined precision/recall cases rather than an exception. An always-cat predictor on the available validation split would achieve **84.1% ordinary accuracy but 50% balanced accuracy**. This is a calculated baseline, not a measured model result. Balanced accuracy selects `best.pt`; a tie preserves the earlier best checkpoint.

## evaluation/evaluate.py

The evaluator loads the checkpoint, reconstructs its model, builds the selected validation or test dataset at the checkpoint's resolution, checks the class mapping, and calls `run_epoch()` without an optimizer. It prints JSON metrics; it does not automatically save an evaluation report. It uses the **currently available full split**, not the checkpoint's saved subset manifest. Evaluating a smoke checkpoint on full validation therefore differs from its recorded smoke validation score.

## inference/predict.py

Prediction loads one image, converts RGB, applies the deterministic transform, and adds a batch dimension with `unsqueeze(0)`: `[3,128,128]` becomes `[1,3,128,128]`. Under `torch.inference_mode()`, it calculates logits and applies softmax. The checkpoint's class map names the two scores, and the larger becomes the printed prediction. A score such as 0.9 is not proven to mean 90% real-world correctness; calibration has not been measured.

The trainer never loads a test DataLoader. Test scoring is available through the separate evaluator and should be reserved for the final selected model. That protocol is a research convention here, not a software lock preventing repeated test access.

Source anchors: `training/train.py:45-59, 85-89, 180-182`; `evaluation/evaluate.py:13-27`; `inference/predict.py:14-29`.

<!-- PAGEBREAK -->
# 12. Saved runs and reproducibility

Every training invocation creates a new output directory, usually `runs/<model>_<timestamp>/`. `mkdir(exist_ok=False)` rejects an existing directory, protecting previous results from accidental reuse. Current directories are `smoke_cnn`, `smoke_vit`, and `smoke_workers`; these are functionality checks, not final experiments.

| Artifact | Contents and purpose |
| --- | --- |
| `config.json` | Parsed settings, actual device, Torch version, parameter count, label map, class weights, split summaries, and manifest hashes. |
| `train_manifest.csv` | Exact selected training paths and numeric targets. |
| `validation_manifest.csv` | Exact selected validation paths and numeric targets. |
| `history.jsonl` | One epoch record per line: elapsed train/validation time, losses, metrics, and confusion matrices. |
| `last.pt` | Model state and metadata from the latest completed epoch. |
| `best.pt` | Model state and metadata from the strongest validation balanced accuracy so far. |

The checkpoint contains `model_config`, `model_state_dict`, `epoch`, `class_to_idx`, `metrics`, and `training_config`. A state dictionary contains learned parameters and registered buffers, such as BatchNorm's running statistics. It does not contain the image dataset. The code stores tensors with `torch.save`; these files are not ordinary readable JSON.

`load_checkpoint()` loads to CPU with `weights_only=True`, reconstructs the architecture, loads its state dictionary, moves it to the chosen device, and calls `.eval()`. The trainer then checks that up to two validation images produce finite logits of the expected shape. This demonstrates that the saved model can be reconstructed; it does not demonstrate useful accuracy.

## What is reproducible, and what is not yet captured

Seeded subset selection, shuffle seeds, settings, package versions, and file lists help repeat a run. The two recorded model smoke runs used matching train/validation manifest hashes. A hash is a fingerprint; these hashes cover the CSV's paths and labels, **not image contents**. Replacing bytes at an existing path would not change that manifest hash. Absolute paths also need adjustment after moving the project.

Checkpoints do **not** save the optimizer state, random-generator states, or a resume command. They support evaluation and prediction, but not exact continuation of an interrupted training run. Default model settings beyond name/image size are reconstructed from the source code, so future architectural changes require care.

The directory is not currently a Git repository. `.gitignore` lists intended exclusions, including environments, images, runs, logs, and partial downloads, but an ignore file is not version history or a backup. There is no automated CI test suite configured. Fixed seeds also do not guarantee identical results across devices or library versions; deterministic algorithms are not explicitly enabled. [S4]

Source anchors: `training/train.py:92-107, 132-158, 171-193`; `.gitignore`; inspected run directories; [S4].

<!-- PAGEBREAK -->
# 13. Current evidence and experimental limits

## Data coverage as recorded in the final preparation audit

| Split | Available cats | Available not-cats | Total |
| --- | ---: | ---: | ---: |
| Training | 49,808 | 6,166 | 55,974 |
| Validation | 350 | 66 | 416 |
| Test | 1,038 | 194 | 1,232 |
| All available images | 51,196 | 6,426 | 57,622 |

The manifests identify 58,135 cats. **6,939 training cats remain unresolved**, so `all_complete` is false. The setup recovered 35,678 cats beyond the initial 15,518. All 57,622 available labeled images passed the recorded full decoding audit. This guide reread that report; it did not rerun the full image audit.

Thumbnail sources failed or lacked usable public renditions for remaining IDs. Three final isolated original-image requests returned HTTP 429 after cooldowns; originals were not exhaustively retried. These observations do not prove that every missing original has been deleted. The 6,426 negatives are the available explicitly labeled subset; all 426,035 listed training negatives have not been downloaded.

`dataset_status.json` is a consolidated snapshot, not a live monitor. Rerunning `data/prepare_cats.py` updates its selected operation report, not this whole consolidated status file automatically. Counts in older smoke-run configs describe their own earlier data snapshot and can differ from today's consolidated coverage.

## What the recorded code checks establish

`reports/verification.json` records finite losses, nonzero finite gradients, and correct output shapes on CPU and MPS. Each architecture completed a one-epoch smoke run on 256 training and 64 validation images, with checkpoint reload and prediction checks. A separate 32-training/16-validation check exercised two macOS data workers. No full training run or test scoring was performed.

These are evidence that the connected code path works. They do not establish which model generalizes better, a reliable full-run time estimate, or production readiness. Smoke-run timings include small-run effects and should not be extrapolated as a benchmark. No additional training was performed for this explanation.

## Limits to discuss with your professor

Data availability may bias which photos survive downloading. Decoding proves file readability, not independent semantic label correctness. Manifest checks prevent the same ID crossing splits but do not detect visually similar images under different IDs. Mixed source resolutions and square resizing affect inputs. There are only 66 validation negatives, limiting metric precision. The ViT is larger than the CNN, and a single seed cannot establish a stable architecture ranking.

Before a full comparison, freeze the selected data, choose an explicit compute budget, and record the experiment settings. The project remains at the setup stage under your instruction; there is no paused training process to resume.

Source anchors: `data/assets/dataset_status.json`; `reports/verification.json`; `data/prepare_cats.py:338-352, 417-541`.

<!-- PAGEBREAK -->
# 14. How to explore and explain the project

## Commands that do not train

Run these from `/Users/maxnguyen/Desktop/Bruh Moment`. Help commands describe options and exit. The import command below loads definitions without constructing or training models.

```bash
.venv/bin/python -m training.train --help
.venv/bin/python -m evaluation.evaluate --help
.venv/bin/python -m inference.predict --help
.venv/bin/python -c "from models.cat_CNN import CatCNN; from models.cat_ViT import CatViT"
```

A useful reading order is `data/cat_data.py`, `models/cat_CNN.py`, `models/cat_ViT.py`, `training/train.py`, then `evaluation/evaluate.py` and `inference/predict.py`. Look at a smoke run's `config.json` beside `history.jsonl` to connect a configuration with its recorded observations. Read `data/prepare_cats.py` afterward for the download infrastructure.

## Future commands: examples only, not executed

The next two commands start real training. Ten epochs are shown to illustrate the existing interface, not as an approved or measured compute budget. Keep the selected image files fixed between models.

```bash
.venv/bin/python -m training.train --model cnn --epochs 10
.venv/bin/python -m training.train --model vit --epochs 10
```

For inference, substitute a completed checkpoint and an existing image path into `python -m inference.predict <checkpoint> <image>`. For final evaluation, use `python -m evaluation.evaluate <checkpoint> --split test` only after model selection. The existing smoke checkpoints are useful for checking this interface, not for dependable cat recognition.

## A seminar explanation in your own words

"I used Codex as a programming collaborator to build two cat-versus-not-cat baselines. The CNN processes local image patterns through convolutional blocks. The ViT turns image patches into tokens and mixes their information with attention. Both use the same data-loading and evaluation code. I also have manifests and download provenance so I can explain which images were available and how they entered the experiment. The pipeline passes small functionality checks, but full training and final test evaluation have not happened."

**Vocabulary to remember:** a batch is the images used in one update; an epoch is a pass through the selected training set; a tensor is a multidimensional array; an embedding is a learned numerical representation; a gradient describes how loss changes with parameters; a checkpoint saves a model state; a manifest lists selected inputs; provenance records their origin.

## Source notes

Local code and recorded reports are the authority for what this project implements. Line references in this guide refer to the September 30, 2026 snapshot and can shift after edits. External references support the dataset/API explanations:

- [S1: Open Images V7 downloads and label format](https://storage.googleapis.com/openimages/web/download_v7.html)
- [S2: PyTorch 2.14 TransformerEncoderLayer](https://docs.pytorch.org/docs/2.14/generated/torch.nn.TransformerEncoderLayer.html)
- [S3: PyTorch 2.14 CrossEntropyLoss](https://docs.pytorch.org/docs/2.14/generated/torch.nn.CrossEntropyLoss.html)
- [S4: PyTorch 2.14 reproducibility notes](https://docs.pytorch.org/docs/2.14/notes/randomness.html)

This document explains the current implementation. It does not change the model code, reorganize the data, launch downloads, or run training.
