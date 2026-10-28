# CNN versus ViT: 100,000-image experiment

Both models trained from scratch on exactly **100,000 distinct image IDs**: **49,808 cats** and **50,192 non-cats**. The same frozen list was used for each architecture. Each completed **10 epochs**, meaning **1,000,000 image uses** and **50,000 weight updates** per model.

**One million unique training images was not run.** The original human-verified annotations contain 56,747 cat IDs and 426,035 explicit non-cat IDs: 482,782 training IDs total. Label records are an upper bound on downloads; some original photos are unavailable. Repeating a photo across epochs does not add a unique image. See `label_audit.json` for the reconciliation against the source annotation CSV.

## Test results

| Training images | Model | Accuracy | Balanced accuracy | Cat F1 | Macro F1 | ROC AUC | Selected epoch |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | CNN | 78.98% | 54.20% | 0.8787 | 0.5457 | 0.5846 | 9 |
| 100 | VIT | 51.06% | 49.58% | 0.6404 | 0.4371 | 0.5268 | 7 |
| 1,000 | CNN | 66.56% | 61.92% | 0.7758 | 0.5588 | 0.6465 | 7 |
| 1,000 | VIT | 47.97% | 50.89% | 0.6016 | 0.4260 | 0.4979 | 2 |
| 10,000 | CNN | 65.83% | 63.17% | 0.7678 | 0.5605 | 0.6780 | 6 |
| 10,000 | VIT | 60.39% | 58.26% | 0.7230 | 0.5139 | 0.6204 | 10 |
| 100,000 | CNN | 81.41% | 55.86% | 0.8941 | 0.5667 | 0.6765 | 2 |
| 100,000 | VIT | 74.19% | 59.74% | 0.8407 | 0.5806 | 0.6377 | 9 |
| — | Always predict cat | 84.25% | 50.00% | 0.9145 | 0.4573 | 0.5000 | — |

### Change from 10,000 to 100,000 training images

| Model | Balanced-accuracy change | Macro-F1 change | ROC-AUC change |
| --- | ---: | ---: | ---: |
| CNN | -7.31 percentage points | +0.0061 | -0.0014 |
| VIT | +1.48 percentage points | +0.0667 | +0.0173 |

These are observed changes from one run per setting. More data does not guarantee a higher score under a fixed training recipe, and these differences do not establish statistical significance.

All runs use **416 validation images** (350 cats / 66 non-cats) and **1,232 test images** (1,038 cats / 194 non-cats). Because test images are mostly cats, ordinary accuracy and cat F1 can look high even when a model misses most non-cats. Balanced accuracy averages recall for both classes. Macro F1 averages their F1 scores. ROC AUC measures how well cat scores rank cats above non-cats; 0.5 is chance ranking. Classification uses cat probability > 0.50; an exact tie means non-cat.

![Test metrics across dataset sizes](test_metrics_by_dataset_size.png)

## What stayed fixed

- **Models:** CNN 93,730 parameters; ViT 900,482. No pretrained weights or gradient boosting.
- **Training:** image size 128×128, batch size 20, AdamW learning rate 0.0003, weight decay 0.0001, seed 42, two data-loader workers, MPS on Apple M4 Max. The same flip/color augmentation is used.
- **Validation:** after every epoch, predict on the separate validation images without updating weights. Keep the epoch with the highest validation balanced accuracy; earliest wins a tie.
- **Test:** score that chosen checkpoint once on the original test images. Test scores do not choose the checkpoint or change this run's settings.

## What changed

Additional non-cat photos were downloaded using the existing explicit negative labels and official image URL metadata. Missing cat originals were probed; unavailable URLs and repeated rate limits prevented reaching exactly 50,000 cats. The actual split above is close to equal. The existing inverse-frequency cross-entropy weights account for its small class imbalance.

A checked CSV freezes the training list before training begins. It rejects changed labels, duplicate entries, and images outside the official training split. Five targeted data-boundary tests passed. Full image decoding and SHA-256 checks ran before selection. No exact duplicate files were found in the audited collection; image IDs remain disjoint across train, validation and test. Near-duplicate images are not comprehensively detected by exact-file hashes.

The larger dataset also gives the optimizer more updates during 10 epochs. This compares a fixed number of passes through different amounts of data, rather than holding total compute constant. Each size starts from fresh weights. Subsets across sizes are not required to be nested. The earlier runs sampled from 6,166 downloaded non-cats; this expansion increased that pool to 51,000. Comparisons across sizes therefore change the available negative-image pool as well as the sample count and update count. They do not isolate the effect of data quantity alone. Within the 100,000-image comparison, both architectures use the exact same photographs. One seed, unequal model sizes, a shared recipe, and the small validation/test sets limit general conclusions.

## Runtime and validation

| Model | Train + validation | Test | Selected epoch | Best validation balanced accuracy |
| --- | ---: | ---: | ---: | ---: |
| CNN | 23.02 min | 5.34 s | 2 | 58.79% |
| VIT | 22.96 min | 4.94 s | 9 | 64.07% |

Times include data loading and metric calculation; setup and checkpoint writes are excluded. Training and validation scores use different augmentation/dropout modes, so their difference is not a perfectly matched estimate of overfitting.

![Training and validation curves](learning_curves.png)

## Useful files

- `scaling_results.csv` / `.json`: exact metrics for all eight runs (100 through 100,000 images).
- `comparison_100000/`: the new models' scores, counts, and confusion matrices.
- `plan.json`, `*_manifest.csv`, `image_audit.json`, `source/`: settings, image lists, audit and code snapshot.
- `label_audit.json`, `negative_metadata_status.json`, `*_new_downloads.jsonl`: labels and download provenance.
- `runs/cnn_100000_images_seed42_20261013/` and `runs/vit_100000_images_seed42_20261013/` at the project root: `best.pt`, `last.pt`, history, settings and each test prediction.
