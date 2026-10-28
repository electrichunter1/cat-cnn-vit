# Independent architecture and runtime artifact review

Reviewed repository milestone `1ebf7f3` on October 28, 2026. **All eight planned CNN/ViT experiment runs are complete and passed this independent saved-artifact review**, covering 1,000, 10,000, 100,000 and 1,000,000 unique training images for each model. No model weights or production code were changed by this review, and no training was run on Mac.

## Budgets and checkpoint selection

| Model | Unique train images | Unique train cats | Full epochs | Successful updates | Image presentations | Selected epoch | Selected validation balanced accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CNN | 1,000 | 5 | 125 | 500 | 125,000 | 13 | 63.45% |
| VIT | 1,000 | 5 | 125 | 500 | 125,000 | 38 | 50.20% |
| CNN | 10,000 | 50 | 13 | 520 | 130,000 | 12 | 67.95% |
| VIT | 10,000 | 50 | 13 | 520 | 130,000 | 11 | 61.55% |
| CNN | 100,000 | 500 | 10 | 3,910 | 1,000,000 | 3 | 75.35% |
| VIT | 100,000 | 500 | 10 | 3,910 | 1,000,000 | 9 | 67.55% |
| CNN | 1,000,000 | 5,000 | 10 | 39,070 | 10,000,000 | 6 | 79.45% |
| VIT | 1,000,000 | 5,000 | 10 | 39,070 | 10,000,000 | 10 | 72.70% |

For each run, all history records are present and ordered from epoch 1 to the declared final epoch. Every epoch records exactly N images, N unique visited row identities, the expected positive/negative counts, complete coverage, and ceil(N/256) successful optimizer steps/batches. Totals independently sum to the result/config records: 500, 520, 3,910 or 39,070 updates and 125,000, 130,000, 1,000,000 or 10,000,000 image presentations per run. Across all eight runs, **316 epoch records, 88,000 successful optimizer updates and 22,510,000 image presentations** were checked.

Each run has exactly ten selection-eligible validation milestones. The selected epoch is the earliest eligible epoch attaining the highest logged validation balanced accuracy. Extra epoch-10 diagnostics exist for the extended small runs; epoch 10 is excluded for the 125-epoch runs and correctly eligible for the 13-epoch runs because it is already a predeclared milestone. Each measured validation pass contains 1,000 cats and 1,000 negatives. The reviewed evaluator computes unweighted FP32 cross-entropy for this balanced validation set; training uses the fixed globally weighted per-example objective.

Recorded per-epoch visit-order SHA-256 hashes are distinct across epochs and match **between CNN and ViT at every corresponding epoch for all four training sizes, including all ten million-image epochs**. The hashed runner checks the sorted visited identities against the selected frozen list each full epoch. Full visitation lists and the complete training-label cache are not exported, so Mac independently checks the frozen membership, runtime counts, cross-model order hashes and the exact reviewed assertion code; it does not reconstruct every raw visitation sequence from image pixels.

## Checkpoint and code readback

All eight `best.pt` files load with `weights_only=True` through the actual inference loader. They reconstruct the expected **93,730-parameter CNN** or **900,482-parameter ViT**, use 128×128 RGB inputs and the `not_cat=0, cat=1` mapping, have finite saved tensors, and produce finite two-logit outputs. Independent reloads produce bitwise-identical CPU logits on a seeded synthetic batch. These synthetic forwards verify usable artifacts, not predictive accuracy.

Each best checkpoint's byte SHA-256 matches `result.json`; its epoch and configuration match the history/result/config files. Every last checkpoint has the final scheduled epoch. All AdamW state tensors are finite, and **every parameter's saved optimizer step counter equals the declared successful update total**. All trainable tensors differ from the seed-42 scratch initialization: 11/11 CNN parameter tensors and 56/56 ViT parameter tensors. CNN BatchNorm `num_batches_tracked` values independently equal the executed batch counts at both the selected and final checkpoints.

Every run references the same approved protocol SHA-256 `50921cc8d2b8c5563a2e8edaa0a2353a0137e5134bacc96ed7df99100b0c1ed5` and frozen-index SHA-256 `4bb6fef4c40cb94c5cfc7d672547fc1d2ae27ea35ac028b2ab8496cecee26a61`. All **32 recorded execution-source hashes** match their Git blobs at the actual training commits. `c3b15799dc130222415a6726fe8bdfb8475f1f15` covers CNN 1k/10k/100k and ViT 1k/10k; `4ae4b8967abf7bada320f1341beba2bcb584d5ea` covers ViT 100k and CNN 1m; `46365c3431977d5388bdf0a91d9faa6102b9409a` covers ViT 1m. The four tracked execution components—runner, cache/dataset, CNN and ViT sources—have identical hashes across those commits. Checkpoint configuration metadata matches the corresponding JSON configuration exactly.

Later interpretation changes present at review commit `1ebf7f3` belong to the explanation/inference stage. This review checks each training artifact against its recorded execution commit and component hashes, rather than retroactively treating the latest whole repository as the code used to train it. Interpretation provenance is reviewed separately.

## Evidence of actual CUDA execution

Configurations identify Windows 11, NVIDIA GeForce RTX 5070 Ti, PyTorch `2.14.1+cu132`, CUDA runtime 13.2 and BF16 training. Runtime peak allocated GPU memory is positive for every run (CNN approximately 1.60–1.66 GiB; ViT approximately 0.53–0.56 GiB).

To corroborate configuration strings, this review inspected original serialized storage location tags while safely mapping checkpoint storage to CPU. Each CNN last checkpoint contains **33 `cuda:0` optimizer storages** for 11 parameter states; each ViT checkpoint contains **168 `cuda:0` optimizer storages** for 56 parameter states. These are AdamW step/first-moment/second-moment tensors. Model weights are deliberately exported as CPU tensors. The hash-matched training source asserts CUDA for inputs, labels, model parameters/buffers, gradients and optimizer state, clips only after unscaling, and rejects skipped updates in full runs. Together, the serialized optimizer state, positive GPU allocation, runtime counters and reviewed guards support actual CUDA training. This is artifact/runtime verification, not an independent kernel trace or a claim that every device-wide utilization sample belongs to this job.

The CNN 1m artifact independently confirms selected epoch **6**, 39,070 updates, 10,000,000 image presentations, 514 saved GPU telemetry samples (mean device-wide utilization 91.18%, independently recomputed from samples) and 1,061.69 seconds including validation, saving and test inference. Its selected validation balanced accuracy is 79.45%; held-out balanced-500 accuracy is 79.60% and full official-test balanced accuracy is 79.67%. These predictive metrics are reported here only for artifact identification; the separate evaluation review recomputes them independently.

The ViT 1m artifact independently confirms selected epoch **10**, 39,070 updates, 10,000,000 image presentations, 168 original `cuda:0` optimizer storages, and 306 saved GPU telemetry samples. Recomputing the samples yields mean device-wide utilization 68.46% and maximum used VRAM 5,312 MiB. Total recorded time is 634.88 seconds including validation, saving and test inference. Its selected validation balanced accuracy is 72.70%; held-out balanced-500 accuracy is 73.60% and full official-test balanced accuracy is 73.46%. All eight runs' telemetry summaries were independently checked against their saved samples.

## Membership and test semantics

The exported frozen arrays contain exactly 1k/10k/100k/1m unique training row IDs. They are nested, stay in range for the training source, and are disjoint from the 2,000-row training-derived validation reserve. The fixed balanced test view has 500 unique row IDs. The committed Windows pixel audit additionally reports unique decoded pixels, correct breed quotas, zero selected train/validation/test pixel overlap and 500 unique balanced-view pixel hashes; that image-byte verification is Windows evidence because the full cache is not on this Mac.

Every published prediction NPZ covers the complete official test row order 0–49,999, with 250 cats and 49,750 negatives. The experiment intentionally retains **50,000 official rows containing 49,971 distinct decoded images**, including 29 duplicate negative rows. Report this distinction when discussing uncertainty. The balanced 500-image view reuses these predictions; it is not a second independent test set. The separate evaluation audit recomputes predictive metrics from the saved predictions.

The models are separate scratch baselines, not a hybrid. This experiment has only 5, 50, 500 or 5,000 distinct positive training images despite much larger total N, uses different epoch/compute budgets, and has one training seed. Correct computation and actual GPU execution do not establish convergence, calibrated probabilities or reliable recognition of incidental cats outside the five primary ImageNet classes.
