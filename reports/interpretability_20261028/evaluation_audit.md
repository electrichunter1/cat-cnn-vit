# Independent evaluation audit — October 28, 2026

The existing saved models reproduce their recorded test predictions. Both are learning a signal, but their balanced performance is modest. A 100,808-image training set does not by itself guarantee strong generalization.

## Verified results

| Model | Accuracy | Balanced accuracy | Cat recall | Non-cat recall | Macro F1 | AUC |
|---|---:|---:|---:|---:|---:|---:|
| CNN | 75.16% | 62.42% | 81.02% | 43.81% | 0.6016 | 0.6845 |
| VIT | 72.97% | 56.72% | 80.44% | 32.99% | 0.5557 | 0.6160 |
| Always cat | 84.25% | 50.00% | 100.00% | 0.00% | 0.4573 | 0.5000 |

Rows of every confusion matrix are true [non-cat, cat]; columns are predicted [non-cat, cat].

| Model | TN | FP | FN | TP | Selected epoch | Fresh prediction changes |
|---|---:|---:|---:|---:|---:|---:|
| CNN | 85 | 109 | 197 | 841 | 2 | 0 |
| VIT | 64 | 130 | 203 | 835 | 5 | 0 |

Maximum absolute differences between fresh and saved cat probabilities: CNN on mps: 0; VIT on mps: 0. The selected checkpoint SHA-256 values and device are recorded in the JSON.

CNN minus ViT balanced accuracy is **5.70 percentage points**; the paired stratified bootstrap 95% interval is **2.22 to 9.23 points**. This interval describes image-sampling uncertainty for these two fixed checkpoints, not variation across training seeds or all possible future images.

## Data and metric integrity

- Train: 49,808 cats + 51,000 non-cats = 100,808 downloaded photographs. Validation: 350 cats + 66 non-cats = 416. Test: 1,038 cats + 194 non-cats = 1,232.
- Test prevalence is 84.25% cats. Always predicting cat wins on ordinary accuracy, while its balanced accuracy is exactly chance. Model accuracy and cat F1 alone overstate practical usefulness here.
- Both model manifests are byte-identical per split and match saved SHA-256 hashes. Predictions match their test manifests in order, IDs, and targets. Image IDs do not overlap between train, validation, and test.
- Current JPG counts and the presence of all frozen-manifest files were checked. Every held-out test image was freshly decoded for inference, and its bytes were rehashed against the October 14 audit. The 100,808 training images were not all freshly decoded or rehashed during this audit.
- The saved October 14 audit contains 102,456 image SHA-256 entries and no repeated byte hash, including across splits. That rules out exact duplicates in that recorded audit, not visually similar or recompressed copies.
- There are 482,782 explicitly labeled training IDs in the source lists; 100,808 were downloaded. The downloaded collection is a subset, with possible availability/source bias.
- Checkpoint selection is validation balanced accuracy, using the earliest epoch on ties. Test results do not select an epoch in the implemented training loop.

## What the learning curves show

**CNN** has 93,730 parameters. Training balanced accuracy rises from 67.89% to 73.25%; training loss changes from 0.6083 to 0.5490. Best validation balanced accuracy is 60.80% at epoch 2; epoch 10 validation is 59.80%. Validation loss changes from 0.5188 to 0.5199.

**VIT** has 900,482 parameters. Training balanced accuracy rises from 62.25% to 69.06%; training loss changes from 0.6492 to 0.5868. Best validation balanced accuracy is 62.13% at epoch 5; epoch 10 validation is 57.38%. Validation loss changes from 0.5590 to 0.5458.

Training metrics are measured while weights change and training augmentation/dropout are active; validation runs use evaluation mode on different images. Their numerical gap is not a pure overfitting estimate. Nevertheless, continued training improvement without matching validation improvement shows that simply extending this same recipe is not demonstrated to solve the generalization problem.

## Why 100,000 images can still give these results

1. **Small scratch-trained models and a limited recipe.** The CNN has 93,730 parameters and local receptive fields plus global average pooling; the ViT has 900,482 parameters. Both start from random weights and receive only 10 epochs at 128×128, one seed and one shared AdamW recipe. The recipe is controlled, but not separately tuned for each architecture. A large photo count does not make these models equivalent to pretrained modern classifiers.
2. **Class and distribution differences.** Training is almost balanced, but validation and test are roughly 84% cats, with only 66 validation negatives and 194 test negatives. Model/epoch selection on 66 negatives is noisy: changing one negative prediction changes validation balanced accuracy by about 0.76 percentage points. Differences in downloaded sources or visual composition are plausible contributors, not established causes here.
3. **The whole scene is the task input.** Inputs are full images resized to a 128×128 square, with possible aspect-ratio distortion. There are no cat bounding-box crops. Small or obscured cats lose detail; backgrounds can correlate with labels. Heatmaps and controlled occlusion are needed to test specific examples of background reliance rather than assuming it.
4. **The evaluation has limits.** These checkpoints share one test set with several earlier training-size experiments. Each run uses validation selection, but after repeated comparisons the test set is no longer an untouched final benchmark for future decisions. The model difference from one seed does not establish a general CNN-over-ViT result.

## Ranked next experiments

1. Inspect failure cases and heatmaps; manually verify the labels of a balanced selection of false positives/negatives, and stratify by object size, full-scene composition, and image source. Do not fix labels based on model predictions alone.
2. Use validation-only threshold/recipe selection and preserve a fresh final holdout. Enlarge validation negatives and assess balanced metrics with uncertainty. Repeatedly inspecting this test set is useful diagnosis, but not a clean final confirmation.
3. Add a pretrained vision baseline on the exact same frozen image lists; compare frozen features with fine-tuning. This tests whether representation/optimization is limiting performance before downloading many more photos.
4. Test better spatial preprocessing (aspect-ratio-preserving resize/crop or padding, then higher resolution) under the same split. Measure performance for small-cat cases specifically.
5. Tune each scratch architecture separately using validation only, including learning-rate schedule, regularization, augmentation and training budget; repeat at least three seeds and report the distribution. Keep the current one-recipe comparison as a historical baseline.

## Reproduction

`python -m evaluation.audit_saved_runs --device auto`

The machine-readable JSON records hashes, fresh inference differences, exact counts, per-epoch metrics, bootstrap settings, and verification boundaries. Historical `runs/` files are left unchanged.
