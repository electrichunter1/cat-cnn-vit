# CNN vs ViT: all available downloaded training images

Both models completed **10 epochs on all 100,808 usable downloaded training images**: **49,808 cats** and **51,000 non-cats**. They started from fresh random weights and used the same frozen image list.

This adds **808 images (0.808%)** to the previous 100,000-image run: 0 additional cats and 808 additional non-cats. All available means the images downloaded into this project, not every image ID in Open Images. The source lists 482,782 explicitly labeled training IDs; many are not downloaded and some are unavailable.

## Data and training

| Split | Cats | Non-cats | Images |
| --- | ---: | ---: | ---: |
| Train | 49,808 | 51,000 | 100,808 |
| Validation | 350 | 66 | 416 |
| Test | 1,038 | 194 | 1,232 |

Each epoch has **5,041 batches**: 5,040 full batches of 20 images and one final batch of 8 images. Ten epochs give **50,410 weight updates** and **1,008,080 image uses per model**. Repeated uses do not increase the unique image count.

The recipe is unchanged: 128×128 inputs, CNN with 93,730 parameters, ViT with 900,482 parameters, AdamW learning rate 0.0003, weight decay 0.0001, seed 42, two loader workers, and Apple MPS. Training uses horizontal flips and mild color changes. Inverse-frequency loss weights account for the class counts. No pretrained weights or gradient boosting were used.

After each epoch, validation checks 416 separate images without updating weights. The checkpoint with the highest validation balanced accuracy is selected; the earliest wins a tie. Only that checkpoint is scored on the same 1,232 test images as before. The test set does not select an epoch or change this run's settings.

## New test results

| Model | Accuracy | Balanced accuracy | Cat F1 | Macro F1 | ROC AUC | Selected epoch |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CNN | 75.16% | 62.42% | 0.8461 | 0.6016 | 0.6845 | 2 |
| VIT | 72.97% | 56.72% | 0.8337 | 0.5557 | 0.6160 | 5 |
| Always cat | 84.25% | 50.00% | 0.9145 | 0.4573 | 0.5000 | — |

The test set is mostly cats, so the always-cat baseline is essential. Balanced accuracy weights each class's recall equally; macro F1 averages both classes' F1 scores. ROC AUC measures cat/non-cat score ranking (0.5 is chance). Classification predicts cat when P(cat) > 0.50; ties choose non-cat.

## Change from the previous 100,000-image experiment

| Model | Accuracy change | Balanced-accuracy change | Macro-F1 change | AUC change |
| --- | ---: | ---: | ---: | ---: |
| CNN | -6.25 pp | +6.56 pp | +0.0349 | +0.0079 |
| VIT | -1.22 pp | -3.03 pp | -0.0249 | -0.0217 |

The CNN's non-cat recall changed from 18.56% to 43.81%, while its cat recall changed from 93.16% to 81.02%. It identified more non-cats, at the cost of missing more cats. Because cats dominate this test set, ordinary accuracy fell even though balanced accuracy improved.

pp means percentage points. These are descriptive differences from one run per setting. The extra images also change batch composition, class weights, and the number of updates. They do not establish a statistically significant improvement or a general architecture ranking.

![Previous 100,000 versus all available training images](previous_vs_all.png)

## All completed training sizes

| Images | Model | Accuracy | Balanced accuracy | Cat F1 | Macro F1 | ROC AUC |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 100 | CNN | 78.98% | 54.20% | 0.8787 | 0.5457 | 0.5846 |
| 100 | VIT | 51.06% | 49.58% | 0.6404 | 0.4371 | 0.5268 |
| 1,000 | CNN | 66.56% | 61.92% | 0.7758 | 0.5588 | 0.6465 |
| 1,000 | VIT | 47.97% | 50.89% | 0.6016 | 0.4260 | 0.4979 |
| 10,000 | CNN | 65.83% | 63.17% | 0.7678 | 0.5605 | 0.6780 |
| 10,000 | VIT | 60.39% | 58.26% | 0.7230 | 0.5139 | 0.6204 |
| 100,000 | CNN | 81.41% | 55.86% | 0.8941 | 0.5667 | 0.6765 |
| 100,000 | VIT | 74.19% | 59.74% | 0.8407 | 0.5806 | 0.6377 |
| 100,808 | CNN | 75.16% | 62.42% | 0.8461 | 0.6016 | 0.6845 |
| 100,808 | VIT | 72.97% | 56.72% | 0.8337 | 0.5557 | 0.6160 |

The earlier 100/1,000/10,000 runs sampled from a smaller available negative-image pool. Within every size, both architectures share identical images; across all sizes, the comparisons are not a pure isolation of dataset quantity or compute. Models have unequal parameter counts and only one seed. Repeated inspection of this fixed test set also limits its role as an untouched final benchmark.

## Runtime and mistakes

| Model | Train + validation | Test | True negative | False positive | False negative | True positive |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CNN | 23.71 min | 5.88 s | 85 | 109 | 197 | 841 |
| VIT | 31.34 min | 5.52 s | 64 | 130 | 203 | 835 |

Times include loading and metric calculation; training totals exclude setup and checkpoint writes. Test timings exclude model loading. macOS sleep interrupted ViT training during this experiment; the process timers and actual wall-clock completion time can differ. See `runtime_note.json`.

![New training and validation curves](learning_curves.png)

## Files and verification

Every available labeled image was decoded and hashed before training. Exact duplicate training files and copies of held-out images are excluded by the runner; near-duplicate detection is not comprehensive. This run excluded 0 training paths. Image IDs are disjoint across splits. Manifest hashes match between models, and the original validation and test lists are unchanged. Metrics were recomputed from all saved test predictions, including an independent pairwise AUC check.

- `plan.json`, `*_manifest.csv`, `image_audit.json`: recipe, exact images, decode/hash audit.
- `scaling_results.csv` / `.json`: results from all ten completed runs.
- `comparison_all/`: new-model metrics and confusion matrices.
- `source/`, `source_hashes.json`, `verification.json`: code snapshot and checks.

CNN selected checkpoint: `runs/cnn_all_100808_images_seed42_20261014/best.pt`

```bash
.venv/bin/python -m inference.predict runs/cnn_all_100808_images_seed42_20261014/best.pt /path/to/photo.jpg
```

VIT selected checkpoint: `runs/vit_all_100808_images_seed42_20261014/best.pt`

```bash
.venv/bin/python -m inference.predict runs/vit_all_100808_images_seed42_20261014/best.pt /path/to/photo.jpg
```
