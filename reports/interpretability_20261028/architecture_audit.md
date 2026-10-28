# Architecture audit — October 28, 2026

Both saved models consume the full resized image. The concern that the code uses only the middle 16×16 pixels is ruled out by source inspection, explicit token reconstruction, and controlled perturbations of the actual trained checkpoints. These are separate CNN and ViT baselines for cat versus non-cat, not a hybrid CNN–ViT model.

## What the 16×16 numbers mean

The input is the entire RGB photograph resized to 128×128. A generated rectangular photo with four distinct corner landmarks preserved all four after preprocessing; no center-crop operation exists in the evaluation transform. Resizing a non-square photo stretches its aspect ratio (`data/cat_data.py:124–141`).

The ViT tiles this 128×128 input into an 8×8 grid of 16×16-pixel patches. It projects **all 64 patches**, adds positional vectors and a class token, and sends a **65-token sequence** through all four transformer blocks. The final classifier uses the updated class token at index zero (`models/cat_ViT.py:65–75, 133–147`). Token zero is a learned summary, not the middle patch. The patch convolution exactly matched an independent `unfold` plus linear projection calculation; perturbing each patch changed precisely its own input patch token.

The CNN applies three convolution/pool blocks over the whole input. Their pooled sizes are 32×64×64, 64×32×32 and 128×16×16. That final **16×16 is a grid of feature locations spanning the image**, not a crop of 16×16 original pixels. Global average pooling combines all **256 spatial locations** before the classifier (`models/cat_CNN.py:62–88`). A final feature location has a theoretical 22×22-pixel local receptive field with an 8-pixel stride; averaging across locations gives the classifier whole-image support. This small CNN mainly aggregates local patterns and has limited ability to reason about their precise global arrangement.

## Direct checks on the trained weights

The audited files are `runs/cnn_all_100808_images_seed42_20261014/best.pt` and `runs/vit_all_100808_images_seed42_20261014/best.pt`. They contain the validation-selected epochs **2** and **5**, with **93,730** and **900,482** parameters respectively.

| Controlled diagnostic | CNN | ViT |
| --- | ---: | ---: |
| Individually changed 16×16 regions affecting cat-minus-non-cat logit margin | 64 / 64 | 64 / 64 |
| Smallest absolute margin change across those 64 perturbations | 0.00003242 | 0.00009668 |
| Largest absolute margin change across those 64 perturbations | 0.00720549 | 0.09478474 |
| Max logit change with the center 16×16 held exactly fixed, changing the exterior | 0.03889239 | 0.11055440 |
| 16×16 regions with nonzero input-gradient magnitude | 64 / 64 | 64 / 64 |
| Parameter tensors changed by one real `run_epoch` training batch on an in-memory copy | 11 / 11 | 56 / 56 |
| Saved checkpoint reload yields bitwise-identical CPU logits | Yes | Yes |

Patch ablation adds 0.3 in normalized pixel space to one patch at a time. The exterior check negates the exterior while preserving input coordinates `[56:72, 56:72]`. Inputs are seeded synthetic tensors, so these diagnostics test computational connectivity without claiming that all regions contain useful cat evidence. Finite input gradients reached all 64 regions for the tested input. An individual real image can have zero or tiny gradients at some pixels because of ReLU, pooling, saturation or learned invariances.

All **9 architecture tests passed** on CPU with PyTorch 2.14.1. Every trainable parameter had finite gradients in the one-batch check. The evaluation pass left all parameters and buffers unchanged and disabled training behavior. The saved checkpoint hashes are recorded in `architecture_audit.json`; none of the saved weights were edited.

## Training and evaluation mechanics

The production loop passes raw two-class logits to weighted cross-entropy, clears gradients, backpropagates, clips their norm and calls AdamW (`training/train.py:89–123`). Supplying an optimizer enables training; validation/evaluation omit it, switch the model to evaluation mode and disable gradients. This correctly freezes dropout and BatchNorm evaluation statistics. Training builds separate official training/validation datasets, and chooses `best.pt` only by validation balanced accuracy (`training/train.py:218–232, 269–281`). The test split is evaluated separately.

`build_dataset` checks image IDs against explicit split/class manifests and rejects conflicting labels or misplaced split ownership. This source-level separation is sound; the independent data/evaluation audit supplies the empirical dataset and metric checks.

No architecture defect was found that explains the modest held-out scores. A correct forward pass and optimizer do not establish a strong classifier. A 93,730-parameter CNN and 900,482-parameter transformer, trained from scratch with one recipe and one seed, should be judged by held-out results and image-level diagnostics. The observed results do not isolate architecture from capacity or training choices. The model checkpoints omit optimizer/random-generator states, so they support evaluation and weight initialization but not exact interrupted-training continuation.

## Cross-computer defects found and fixed

Historical run CSVs contain absolute Mac paths. Previously, `select_manifest` resolved those literal paths and required an exact match against the current computer's dataset paths. This would prevent replay from the new checkout or Windows. It now maps an exact `downloaded_images/split/class/id.jpg` suffix under the current checked dataset root; `split/class/id.jpg` relative paths also work. It retains official label/split membership checks and rejects traversal, symlink escapes, wrong labels/splits, duplicate aliases and ambiguous path markers. Source CSVs are read without modification (`data/cat_data.py:221–278`).

`evaluation.evaluate` previously rebuilt the currently available split with no frozen-list option. Downloads added later could silently change a repeated evaluation's membership. The default remains available for compatibility; the new explicit **`--manifest`** option replays the selected CSV and records its original SHA-256 separately from the newly written local-path manifest (`evaluation/evaluate.py:28–29, 42–47, 67–69`).

All **15 manifest/portability tests passed**, including a real evaluator CLI fixture that scored exactly 2 frozen examples while 4 examples were available. The source CSV bytes stayed unchanged. Tests cover Mac and Windows path strings on macOS; native Windows execution still requires verification on BuzzPC. The real historical training CSV successfully replays all **100,808 rows** (49,808 cats / 51,000 non-cats) in the new checkout. Its SHA-256 remains `50f84e052a1adc4353c885859e9e3790fb42e7946924490b8cbb1091ba5665e5`.

## Reproduce

From the repository root with its virtual environment active:

```sh
python -m evaluation.test_architecture_audit
python -m unittest evaluation.test_manifest_selection -v
python -m evaluation.evaluate runs/cnn_all_100808_images_seed42_20261014/best.pt --split test --manifest reports/cnn_vs_vit_all_images_20261014/test_manifest.csv --device cpu --output reports/frozen_cnn_replay
```

The last command requires restored photographs and a new output directory. It creates fresh evaluation evidence; it does not overwrite the historical run. Substitute the ViT checkpoint to replay that model on the same frozen image list.

Detailed machine-readable evidence: `architecture_audit.json`, `portability_audit.json`. The heatmap audit and evaluation audit should be read alongside these structural checks.
