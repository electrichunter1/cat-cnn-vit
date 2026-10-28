# Independent ImageNet scaling audit - partial results

**Status: 7 of 8 planned runs verified at commit `d167876`. Million-image CNN is complete; million-image ViT remains pending. These are interim results, not the final scaling comparison.**

## Primary evaluation: all 50,000 official validation rows

Every completed run retains the same 50,000 row IDs and source labels: 250 domestic-cat rows and 49,750 other-class rows. The all-negative raw-accuracy baseline is 99.5%, but its balanced accuracy is 50%. Balanced accuracy, both recalls and AUC are therefore the useful primary metrics.

| Model | Unique training images | Unique training cats | Accuracy | Balanced accuracy | AUC | Cat recall | Non-cat recall | TN / FP / FN / TP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CNN | 1,000 | 5 | 61.96% | 65.96% | 0.7050 | 70.00% | 61.92% | 30805 / 18945 / 75 / 175 |
| VIT | 1,000 | 5 | 97.95% | 50.42% | 0.4700 | 2.40% | 98.43% | 48971 / 779 / 244 / 6 |
| CNN | 10,000 | 50 | 74.88% | 67.08% | 0.7422 | 59.20% | 74.95% | 37290 / 12460 / 102 / 148 |
| VIT | 10,000 | 50 | 39.21% | 61.89% | 0.6597 | 84.80% | 38.98% | 19391 / 30359 / 38 / 212 |
| CNN | 100,000 | 500 | 77.03% | 75.13% | 0.8201 | 73.20% | 77.05% | 38333 / 11417 / 67 / 183 |
| VIT | 100,000 | 500 | 69.36% | 66.89% | 0.7408 | 64.40% | 69.38% | 34518 / 15232 / 89 / 161 |
| CNN | 1,000,000 | 5,000 | 87.65% | 79.67% | 0.8721 | 71.60% | 87.73% | 43647 / 6103 / 71 / 179 |

## Frozen balanced 500-row view

This predeclared view contains all 250 of the same cats and 250 seeded negatives. Its cat recall must match the primary view; all seven completed runs satisfy that requirement. Changes in balanced accuracy/AUC between views come from the negative sample. It is a correlated secondary view, not a second independent test.

| Model | Training images | Accuracy = balanced accuracy | AUC | Cat recall | Non-cat recall | TN / FP / FN / TP |
|---|---:|---:|---:|---:|---:|---:|
| CNN | 1,000 | 67.40% | 0.7257 | 70.00% | 64.80% | 162 / 88 / 75 / 175 |
| VIT | 1,000 | 50.40% | 0.4736 | 2.40% | 98.40% | 246 / 4 / 244 / 6 |
| CNN | 10,000 | 68.80% | 0.7665 | 59.20% | 78.40% | 196 / 54 / 102 / 148 |
| VIT | 10,000 | 59.20% | 0.6275 | 84.80% | 33.60% | 84 / 166 / 38 / 212 |
| CNN | 100,000 | 74.40% | 0.8285 | 73.20% | 75.60% | 189 / 61 / 67 / 183 |
| VIT | 100,000 | 67.20% | 0.7440 | 64.40% | 70.00% | 175 / 75 / 89 / 161 |
| CNN | 1,000,000 | 79.60% | 0.8767 | 71.60% | 87.60% | 219 / 31 / 71 / 179 |

## Selection and training budget

| Run | Epochs | Updates | Image presentations | Selected epoch | Selected validation BA | Final training BA | Final validation BA |
|---|---:|---:|---:|---:|---:|---:|---:|
| cnn_1000_seed42 | 125 | 500 | 125,000 | 13 | 63.45% | 99.75% | 50.25% |
| vit_1000_seed42 | 125 | 500 | 125,000 | 38 | 50.20% | 100.00% | 50.05% |
| cnn_10000_seed42 | 13 | 520 | 130,000 | 12 | 67.95% | 75.12% | 63.65% |
| vit_10000_seed42 | 13 | 520 | 130,000 | 11 | 61.55% | 66.20% | 58.90% |
| cnn_100000_seed42 | 10 | 3,910 | 1,000,000 | 3 | 75.35% | 72.99% | 73.20% |
| vit_100000_seed42 | 10 | 3,910 | 1,000,000 | 9 | 67.55% | 69.27% | 60.70% |
| cnn_1000000_seed42 | 10 | 39,070 | 10,000,000 | 6 | 79.45% | 78.30% | 78.30% |

Every selected checkpoint is the earliest maximum validation balanced accuracy among the ten eligible predeclared looks. The extra epoch-10 diagnostic is excluded unless it is already an eligible look. The 1k eligible epochs are 13, 25, 38, 50, 63, 75, 88, 100, 113 and 125. The 10k schedule is 2, 3, 4, 6, 7, 8, 10, 11, 12 and 13. All epochs in the 100k run are eligible. No test metric enters checkpoint selection.

The 1k run contains only five unique cats, one per breed. CNN final training BA is 99.75% while final validation BA falls to 50.25%; ViT final training BA is 100.00% while validation is 50.05%. This is strong evidence of fitting the tiny training set without sustained generalization. Earlier validation-selected checkpoints protect the reported test from the final-epoch collapse. ViT-1k still selects only 50.20% validation BA and achieves 50.42% full-test BA with 0.4700 AUC, which is effectively chance-like discrimination in this one run.

The completed CNN runs improve monotonically through 1m images on primary BA and AUC; the completed ViT runs improve monotonically through 100k. That is descriptive evidence for these frozen subsets and recipe. It does not isolate data quantity: training budgets differ, only one seed was used, and the 1m ViT is still missing.

## Million-image CNN: ranking improves, but rare-positive precision remains low

The million-image CNN independently verifies at 79.6663% primary balanced accuracy and 0.872146 AUC, selecting epoch 6 by validation. The full confusion matrix is [[43,647, 6,103], [71, 179]]: 71.60% cat recall and 87.7327% non-cat recall. Versus CNN-100k, balanced accuracy improves 4.54 percentage points and AUC improves 0.0521, mainly through higher non-cat recall; cat recall falls 1.60 points. This is the frozen experiment's result, not a conclusion about equal-compute scaling.

**Prevalence matters for interpreting usefulness.** On the full test set with only 0.5% cats, cat precision is 2.8494% (179 correct cat predictions out of 6,282 positive predictions). On the balanced 500-row view, cat precision is 85.24% (179/210). These are both correct calculations, not contradictory model behavior: the secondary view removed most negatives. A 79.67% balanced accuracy and useful AUC do not make the current 0.5-threshold classifier deployment-ready for rare-cat search. Any threshold change must be selected on validation, not tuned on these test outcomes.

## Checks and limits

- Recomputed every reported accuracy, balanced accuracy, both recalls, precision/F1, macro F1, AUC and confusion matrix from CSV; all agree within 1e-12. AUC used direct positive-negative comparisons with half-credit ties, independent of experiment metric functions.
- CSV and NPZ identities, labels, predictions and scores match exactly. All source labels map consistently to the five domestic-cat classes; source-label correspondence with original cache is supported by prior Windows audit, not a fresh Mac image/cache read.
- Frozen index archive matches the preapproved SHA-256. The balanced subset has 500 unique identities and exact 250/250 labels. Training pools are nested, have the expected unique counts, and are disjoint from the internal validation row IDs. Class counts are checked against the recorded protocol/config, not freshly derived from unavailable training labels.
- Per-epoch logs record complete unique coverage, the expected batch/update counts, and identical identity orders across CNN and ViT. Saved optimizer step counters agree with actual total updates. Selected checkpoint metadata and SHA-256 match the result records. These are artifact checks, not a new GPU run.
- No probability is exactly 0.5 and no stored prediction disagrees with P(cat)>0.5 in these seven runs. Original raw logits were not saved, so they are not independently replayed here. Preserve raw-logit argmax predictions if rounded probabilities ever tie in later runs.
- All runs record Windows RTX 5070 Ti, BF16 training, and successful update coverage. Device-wide utilization/elapsed times include loading, validation and saving and are not isolated architecture-speed benchmarks.
- Only one initialization/training seed; confidence across training runs is not measured.
- N=1000 has only five unique cat photographs (one per breed), N=10000 has 50, N=100000 has 500; repeated augmentations/epochs do not increase unique examples.
- Budget is 125/13/10/10 full epochs and 500/520/3910/39070 optimizer updates, not an equal-compute scaling law.
- The balanced 500-row view shares all 250 cats with the full 50000-row view; their scores are correlated. Differences in balanced accuracy/AUC between views arise from negative sampling.
- The full official 50000-row test retains 29 duplicate RGB rows (49971 unique pixels) according to the saved identity audit; image independence is imperfect.
- Other primary ImageNet classes are negatives, not verified absence of incidental cats. Source images were already center-square cropped; this changes corpus and spatial preprocessing relative to the old Open Images run.
- Saved probabilities are rounded floating-point outputs; stored raw-logit argmax predictions are authoritative. This audit checks score-threshold agreement and records exact-half cases, but original raw logits were not saved.

Machine-readable evidence: [independent-results-audit-partial.json](independent-results-audit-partial.json). This audit must be extended after the million-image ViT arrives.
