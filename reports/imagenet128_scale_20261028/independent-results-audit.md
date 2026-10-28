# Final independent audit: eight ImageNet scaling runs and fixed-model cross-domain checks

**Complete at commit `1ebf7f3`: all 8 planned runs and all 8 train-source/test-source cells pass independent artifact-level verification.** The earlier partial audit is retained as a historical milestone. This final audit recomputes saved predictions; it does not train, fit thresholds, or rerun the images on this Mac.

## Main measured result

On the full 50,000-row official labeled validation set, both architectures improve monotonically in balanced accuracy and AUC across these four frozen training sizes. At one million images, CNN reaches **79.67% balanced accuracy / 0.8721 AUC**; ViT reaches **73.46% / 0.8080**. This is meaningful discrimination, with substantial remaining errors. It is one seed and a finite, unequal compute schedule, not a general architecture ranking or an isolated data-scaling law.

| Unique training images | Unique training cats | CNN full-test BA | CNN full-test AUC | ViT full-test BA | ViT full-test AUC | Epochs / updates per architecture |
|---|---:|---:|---:|---:|---:|---:|
| 1,000 | 5 | 65.96% | 0.7050 | 50.42% | 0.4700 | 125 / 500 |
| 10,000 | 50 | 67.08% | 0.7422 | 61.89% | 0.6597 | 13 / 520 |
| 100,000 | 500 | 75.13% | 0.8201 | 66.89% | 0.7408 | 10 / 3,910 |
| 1,000,000 | 5,000 | 79.67% | 0.8721 | 73.46% | 0.8080 | 10 / 39,070 |

## Primary evaluation: all 50,000 official rows

The primary test contains 250 domestic-cat rows and 49,750 other-class rows. Always predicting non-cat yields **99.5% raw accuracy**, **50% balanced accuracy**, and zero cat recall. Ordinary accuracy must therefore be read with both recalls, AUC and precision. Confusion order is true [non-cat, cat] by predicted [non-cat, cat].

| Model | Training N | Accuracy | BA | AUC | Cat recall | Non-cat recall | Cat precision | TN / FP / FN / TP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CNN | 1,000 | 61.96% | 65.96% | 0.7050 | 70.00% | 61.92% | 0.92% | 30805 / 18945 / 75 / 175 |
| VIT | 1,000 | 97.95% | 50.42% | 0.4700 | 2.40% | 98.43% | 0.76% | 48971 / 779 / 244 / 6 |
| CNN | 10,000 | 74.88% | 67.08% | 0.7422 | 59.20% | 74.95% | 1.17% | 37290 / 12460 / 102 / 148 |
| VIT | 10,000 | 39.21% | 61.89% | 0.6597 | 84.80% | 38.98% | 0.69% | 19391 / 30359 / 38 / 212 |
| CNN | 100,000 | 77.03% | 75.13% | 0.8201 | 73.20% | 77.05% | 1.58% | 38333 / 11417 / 67 / 183 |
| VIT | 100,000 | 69.36% | 66.89% | 0.7408 | 64.40% | 69.38% | 1.05% | 34518 / 15232 / 89 / 161 |
| CNN | 1,000,000 | 87.65% | 79.67% | 0.8721 | 71.60% | 87.73% | 2.85% | 43647 / 6103 / 71 / 179 |
| VIT | 1,000,000 | 72.93% | 73.46% | 0.8080 | 74.00% | 72.93% | 1.36% | 36282 / 13468 / 65 / 185 |

## Frozen balanced 500-row view

This predeclared view uses **the same 250 cat images** and 250 seeded negatives. It is a correlated secondary view, not an independent replication. Cat recall matches the full view exactly in all eight runs. BA/AUC differences reflect the sampled negatives. The membership archive matches the approved SHA-256; every row and label was verified.

| Unique training N | CNN accuracy = BA | CNN AUC | ViT accuracy = BA | ViT AUC |
|---|---:|---:|---:|---:|
| 1,000 | 67.40% | 0.7257 | 50.40% | 0.4736 |
| 10,000 | 68.80% | 0.7665 | 59.20% | 0.6275 |
| 100,000 | 74.40% | 0.8285 | 67.20% | 0.7440 |
| 1,000,000 | 79.60% | 0.8767 | 73.60% | 0.8205 |

### Fixed-threshold precision is a different question

The one-million-image CNN makes 6,282 positive predictions on the full test: 179 true cats and 6,103 false positives. Its cat precision is **2.8494%**. ViT makes 13,653 positive predictions: 185 true cats and 13,468 false positives, for **1.3550% precision**. On the balanced view, the corresponding precisions are 85.24% and 73.41%. Both sets of numbers are correct: downsampling most negatives changes prevalence and the number of false positives.

The training loss globally reweights negatives by approximately 0.5025 and positives by 100. These uncalibrated softmax scores and the fixed argmax decision are a rebalanced training/evaluation recipe, not an established operating point for rare-cat search. The higher BA/AUC does not establish useful rare-positive precision at that threshold. Any operating-threshold or calibration change should be chosen on validation and tested on a fresh final holdout.

## Checkpoint selection and the small-N failure

| Run | Epochs | Updates | Image presentations | Selected epoch | Selected validation BA | Final train BA | Final validation BA |
|---|---:|---:|---:|---:|---:|---:|---:|
| cnn_1000_seed42 | 125 | 500 | 125,000 | 13 | 63.45% | 99.75% | 50.25% |
| vit_1000_seed42 | 125 | 500 | 125,000 | 38 | 50.20% | 100.00% | 50.05% |
| cnn_10000_seed42 | 13 | 520 | 130,000 | 12 | 67.95% | 75.12% | 63.65% |
| vit_10000_seed42 | 13 | 520 | 130,000 | 11 | 61.55% | 66.20% | 58.90% |
| cnn_100000_seed42 | 10 | 3,910 | 1,000,000 | 3 | 75.35% | 72.99% | 73.20% |
| vit_100000_seed42 | 10 | 3,910 | 1,000,000 | 9 | 67.55% | 69.27% | 60.70% |
| cnn_1000000_seed42 | 10 | 39,070 | 10,000,000 | 6 | 79.45% | 78.30% | 78.30% |
| vit_1000000_seed42 | 10 | 39,070 | 10,000,000 | 10 | 72.70% | 71.95% | 72.70% |

All eight best checkpoints are the earliest maximum validation balanced accuracy among ten predeclared eligible looks. Extra epoch-10 diagnostics do not participate unless already scheduled. The 1k schedule is epochs 13, 25, 38, 50, 63, 75, 88, 100, 113 and 125; the 10k schedule is 2, 3, 4, 6, 7, 8, 10, 11, 12 and 13; every epoch is eligible at 100k and 1m. Test outcomes do not choose checkpoints.

The 1k training subset has only five unique cats, one per domestic-cat class. After 125 epochs, CNN/ViT training BA reaches 99.75%/100.00%, while final validation BA is 50.25%/50.05%. This is clear fitting of the tiny collection without sustained generalization; repeated exposures and augmentations did not create more unique cats. The correctly selected earlier checkpoints avoid reporting only the final-epoch collapse, but ViT-1k still has 50.42% full-test BA and 0.4700 AUC.

The budgets contain 125k, 130k, 1m and 10m image presentations and 500, 520, 3,910 and 39,070 updates per architecture. The curves describe these data/compute combinations. They cannot attribute every improvement exclusively to more unique images.

## Fixed-model cross-domain matrix

The old saved Open Images checkpoints and the new 1m checkpoints were each evaluated on both test populations using fixed raw-logit argmax. Neither fitting nor threshold selection occurs in these cells. Old test: 1,232 images, 1,038 cats and 194 explicit negatives. New test: 50,000 images, 250 domestic-cat primary labels and 49,750 other-class labels. These are different populations.

| Model | Trained on | Tested on | BA | AUC | Cat recall | Non-cat recall | TN / FP / FN / TP |
|---|---|---|---:|---:|---:|---:|---:|
| CNN | old_openimages | imagenet_official_validation | 66.84% | 0.8142 | 43.20% | 90.48% | 45014 / 4736 / 142 / 108 |
| CNN | old_openimages | old_openimages_frozen_test | 62.42% | 0.6845 | 81.02% | 43.81% | 85 / 109 / 197 / 841 |
| CNN | imagenet_1m | imagenet_official_validation | 79.67% | 0.8721 | 71.60% | 87.73% | 43647 / 6103 / 71 / 179 |
| CNN | imagenet_1m | old_openimages_frozen_test | 62.91% | 0.6554 | 74.28% | 51.55% | 100 / 94 / 267 / 771 |
| VIT | old_openimages | imagenet_official_validation | 68.51% | 0.7662 | 69.20% | 67.82% | 33739 / 16011 / 77 / 173 |
| VIT | old_openimages | old_openimages_frozen_test | 56.72% | 0.6160 | 80.44% | 32.99% | 64 / 130 / 203 / 835 |
| VIT | imagenet_1m | imagenet_official_validation | 73.46% | 0.8080 | 74.00% | 72.93% | 36282 / 13468 / 65 / 185 |
| VIT | imagenet_1m | old_openimages_frozen_test | 57.18% | 0.6266 | 74.66% | 39.69% | 77 / 117 / 263 / 775 |

### What the matrix says about the old low percentages

The new million-image models remain close to the old models on the old test: CNN **62.91% versus 62.42% BA**, ViT **57.18% versus 56.72%**. The larger new run therefore did not demonstrably solve the old test weakness. On the new test, old checkpoints already achieve CNN 66.84% BA and ViT 68.51%; new training raises these to 79.67% and 73.46%. Performance clearly depends on the test population as well as the trained model.

The evidence supports several separate explanations and boundaries:

1. **Low class recall, rather than a center-only coding defect.** The architecture checks show both models use the supplied full 128-square input. Old models miss many non-cats on the old test, and new models still make many false positives there. Fixed-model cross-domain behavior is incompatible with explaining the old percentages solely by training image count.
2. **Limited positive diversity at small N.** The new subsets have 5, 50, 500 and 5,000 unique cats, not 500, 5,000, 50,000 and 500,000. Strong tiny-set fitting does not imply a useful representation for new cats.
3. **Small scratch-trained models and finite recipes.** The CNN has 93,730 parameters and ViT 900,482, no pretrained representation, 128-pixel inputs, one seed and a shared basic recipe. The runs do not establish convergence or the architecture-specific optimum.
4. **Source and spatial differences remain confounded.** New images were already center-square cropped and reduced by the provider; old Open Images inputs were resized full scenes. Primary-class negatives differ from verified cat-absence labels. Source composition, cropping, augmentation, loss and compute also change. The matrix does not identify a single causal reason.
5. **Measurement depends on prevalence and decision rule.** Old raw accuracy is inflated by cat prevalence; new raw accuracy is inflated by non-cat prevalence. Balanced metrics expose discrimination, while fixed-threshold precision exposes the rare-positive false-positive burden.

These are measured limitations plus hypotheses for further controlled tests. They are not proof that cropping, background reliance, or any single feature caused the performance gap. The illustrative heatmaps can show specific failures; they cannot estimate population-wide reliance or establish object-level causal recognition.

## Independent verification boundaries

- Recomputed all reported confusion counts, accuracy, balanced accuracy, both recalls, precision/F1, macro F1 and direct pairwise AUC for all eight run CSVs; all match saved results within 1e-12. CSV/NPZ values match exactly, as do official row IDs and source-label arrays across runs.
- Verified frozen balanced membership and all 500 labels, nested unique training identity counts, internal validation disjointness, and approved membership archive hash. Recorded training class counts match the protocol; original training labels and cache pixels were not freshly reread on this Mac.
- Verified complete unique epoch coverage records, per-epoch successful update counts, shared paired-architecture image orders, selected checkpoint hashes/metadata, and final optimizer parameter step counters. The saved logs and checkpoints document Windows RTX 5070 Ti/BF16 runs; this audit is not an additional live CUDA training run.
- Recomputed all eight cross-domain cells from their CSVs and compared them to both local metric files and the Windows cross-domain receipt. The old 1,232-row identities/order/labels match the original frozen test after portable path normalization.
- Checked the raw-decision replay receipt against the exact SHA-256 bytes of both 50,000-row old-model cross-domain CSVs. The receipt records fresh CUDA raw-logit replay yielding byte-identical files. The fresh replay was performed on Windows, not repeated by this Mac audit.
- Across all eight run CSVs and all eight cross-domain cells, no probability equals 0.5 and no integer prediction disagrees with P(cat)>0.5. Original raw logits are not stored, so numerical ties in future rounded scores must not replace raw-logit argmax classes.
- Original old-model class predictions are unchanged in CUDA versus the original Apple MPS test. CNN probabilities differ by at most 1.19e-7 and AUC is unchanged. ViT probabilities differ by at most 7.54e-5; AUC changes by -1.49e-5, from 0.61602904 to 0.61601414, without any class decision changing. This small backend score-ranking effect is preserved explicitly, not rounded away as exact score identity.
- The official new test retains 29 duplicate decoded RGB rows (49,971 unique pixels), according to the saved identity audit. Exact duplicates across training and test were excluded from training, but near-duplicates are not exhaustively checked.
- The same test sets were inspected across these predeclared comparisons and post-hoc interpretation. Future model/threshold tuning requires an independent final holdout. One seed does not quantify training variability.

Machine-readable exact metrics, counts, hashes, schedules and scope: [independent-results-audit.json](independent-results-audit.json).
