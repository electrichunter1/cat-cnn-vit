# CNN vs ViT: 100, 1,000 and 10,000 training images

The 1,000- and 10,000-image runs were trained for this experiment on October 13, 2026. The 100-image rows are the earlier October 7 baseline. All use the same 416 validation and 1,232 test images.

## Test results

| Training images | Model | Accuracy | Balanced accuracy | Cat F1 | Macro F1 | ROC AUC | Selected epoch |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | CNN | 78.98% | 54.20% | 0.8787 | 0.5457 | 0.5846 | 9 |
| 100 | VIT | 51.06% | 49.58% | 0.6404 | 0.4371 | 0.5268 | 7 |
| 1,000 | CNN | 66.56% | 61.92% | 0.7758 | 0.5588 | 0.6465 | 7 |
| 1,000 | VIT | 47.97% | 50.89% | 0.6016 | 0.4260 | 0.4979 | 2 |
| 10,000 | CNN | 65.83% | 63.17% | 0.7678 | 0.5605 | 0.6780 | 6 |
| 10,000 | VIT | 60.39% | 58.26% | 0.7230 | 0.5139 | 0.6204 | 10 |
| — | Always cat | 84.25% | 50.00% | 0.9145 | 0.4573 | 0.5000 | — |

The test set contains 1,038 cats and 194 non-cats. Balanced accuracy gives both classes equal importance; macro F1 averages their F1 scores. AUC 0.5 is chance ranking. High accuracy or cat F1 alone can conceal poor non-cat recognition. Classification uses cat probability > 0.50, with exact ties classified as non-cat.

![Test metrics by dataset size](test_metrics_by_dataset_size.png)

### Change from the 100-image baseline

Positive differences mean higher scores. Balanced-accuracy differences are percentage points, not relative percent changes.

| Model | Training images | Balanced-accuracy change | Macro-F1 change | AUC change |
| --- | ---: | ---: | ---: | ---: |
| CNN | 1,000 | +7.72 pp | +0.0131 | +0.0619 |
| VIT | 1,000 | +1.31 pp | -0.0112 | -0.0289 |
| CNN | 10,000 | +8.96 pp | +0.0148 | +0.0934 |
| VIT | 10,000 | +8.68 pp | +0.0768 | +0.0937 |

## Exact training counts and runtime

| Training images | Cats / non-cats | Model | Epochs | Total image uses | Weight updates | Train + validation | Test |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 100 | 50 / 50 | CNN | 10 | 1,000 | 50 | 3.82 min | 5.17 s |
| 100 | 50 / 50 | VIT | 10 | 1,000 | 50 | 3.84 min | 5.37 s |
| 1,000 | 500 / 500 | CNN | 10 | 10,000 | 500 | 4.07 min | 5.19 s |
| 1,000 | 500 / 500 | VIT | 10 | 10,000 | 500 | 4.01 min | 4.53 s |
| 10,000 | 5,000 / 5,000 | CNN | 10 | 100,000 | 5,000 | 6.69 min | 5.16 s |
| 10,000 | 5,000 / 5,000 | VIT | 10 | 100,000 | 5,000 | 6.72 min | 4.65 s |

Each run starts from fresh random weights. The 10,000-image models do not continue from the 1,000-image checkpoints. The architecture, batch size 20, image size 128, seed 42, AdamW learning rate 0.0003, weight decay 0.0001, two data-loader workers and augmentation recipe stay fixed. CNN has 93,730 parameters; ViT has 900,482. No gradient boosting or pretrained weights are used.

Ten epochs means ten uses of every selected image, with a fresh shuffle and random training augmentation. At a fixed epoch count, larger datasets also produce more weight updates and use more compute. This experiment therefore measures scaling data and updates together; it does not isolate data size at fixed compute.

The existing seeded sampler selects 994 shared image IDs between the 1,000- and 10,000-image subsets. The subsets are not perfectly nested. Within each size, CNN and ViT use identical training images. All selected image files decoded successfully; image IDs and exact file hashes show no train/validation/test overlap. The broader downloaded collection remains incomplete, but contains enough images for these exact balanced subsets.

Runtime is measured on Apple M4 Max / MPS and includes image loading and metric calculation. Train/validation times exclude initial setup and checkpoint writes; test times exclude model loading. These are practical elapsed times, not isolated architecture speed benchmarks.

## Validation and possible overfitting

After each epoch, the unchanged validation images are scored with no weight updates. The checkpoint with highest validation balanced accuracy is kept; earliest epoch wins a tie. Only that checkpoint is tested. Neither settings nor checkpoint selection uses test scores.

| Model | Images | Selected epoch | Best validation balanced accuracy | Final training balanced accuracy | Final validation balanced accuracy |
| --- | ---: | ---: | ---: | ---: | ---: |
| CNN | 1,000 | 7 | 62.93% | 58.40% | 61.65% |
| VIT | 1,000 | 2 | 56.12% | 57.30% | 51.85% |
| CNN | 10,000 | 6 | 64.74% | 62.27% | 62.65% |
| VIT | 10,000 | 10 | 60.94% | 59.36% | 60.94% |

![Training and validation balanced accuracy](learning_curves.png)

![Training and validation loss](loss_curves.png)

Training metrics are measured during learning with augmentation and dropout; validation metrics use fixed weights and evaluation transforms. Their difference is useful context, but not a perfectly matched generalization-gap estimate. A late validation decline while training improves can suggest overfitting; a single noisy validation peak does not establish it.

## Limits and saved files

This is one seed per architecture and dataset size, with unequal model sizes and one shared training recipe. It does not establish a general CNN-versus-ViT ranking. Repeated seeds and architecture-specific tuning using validation would be needed for stronger conclusions.

- `scaling_results.csv` and `scaling_results.json`: all exact results.
- `comparison_1000/` and `comparison_10000/`: pairwise comparisons and confusion matrices.
- `plan.json`, `image_audit.json`, saved manifests and `source/`: fixed settings, selected files and source snapshot.
- Each `runs/<model>_<size>_images_seed42_20261013/` folder: `best.pt`, `last.pt`, settings, per-epoch history, and `test/` metrics plus a prediction for every test image.
