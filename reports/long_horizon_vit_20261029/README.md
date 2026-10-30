# Longer training helped initially; 300 epochs did not fix DeiT

All twelve fresh 300-epoch trajectories finished on the Windows RTX 5070 Ti: both architectures, three nested training sizes and seeds 42/123. Quality training took 7.46 hours. This report includes every planned run and all five fixed milestone windows.

DeiT improved through the 50–100 epoch milestones and then lost validation balanced accuracy. With 19,994 training photos, its mean balanced accuracy was 71.47% at epoch 20, 75.02% at epoch 100 and 72.18% at epoch 300. EfficientNet-B0 reached 85.22% at epoch 300 on the same photos and remained ahead in both seeds at every training size at that endpoint. More unique training photos improved both families in both seeds at epoch 300. AUC and recall are reported separately in results.json: a fall in fixed-argmax balanced accuracy does not by itself mean ranking got worse. No threshold was retuned.

Each table entry averages the three consecutive validation epochs ending at the stated milestone, separately per seed, then averages the two seed metrics. These are checkpoints within the new fixed 300-epoch schedules. They are not the separately optimized 20-epoch runs from the earlier report, and they are not ensembles.

**DeiT-Tiny: validation balanced accuracy (%)**

| Unique training photos | Epoch 20 | Epoch 50 | Epoch 100 | Epoch 200 | Epoch 300 |
|---:|---:|---:|---:|---:|---:|
| 5,000 | 66.68 | 68.48 | 68.30 | 65.58 | 64.54 |
| 10,000 | 69.37 | 71.83 | 71.83 | 69.33 | 68.09 |
| 19,994 | 71.47 | 74.50 | 75.02 | 73.60 | 72.18 |

**EfficientNet-B0: validation balanced accuracy (%)**

| Unique training photos | Epoch 20 | Epoch 50 | Epoch 100 | Epoch 200 | Epoch 300 |
|---:|---:|---:|---:|---:|---:|
| 5,000 | 74.62 | 71.47 | 71.75 | 71.38 | 70.73 |
| 10,000 | 78.99 | 76.27 | 77.25 | 76.60 | 76.36 |
| 19,994 | 84.45 | 84.53 | 85.54 | 85.15 | 85.22 |

![All five training milestones](trajectories.png)

![All three training sizes at epoch 300](n_vs_300.png)

The complete 480 prediction sets (2,878,080 saved prediction rows), 3,600 epoch membership/order digests, losses, metrics, acknowledgements and artifact hashes passed the CPU audit. A separate fresh CUDA replay of all twelve selected raw checkpoints covered 5,996 validation photos and 94 finite FP32 batches per checkpoint: 71,952 rows and 1,128 batches total, with zero logit error, zero score error and zero argmax disagreements. The selected-best checkpoint is a separate secondary result; the primary tables do not substitute the best checkpoint for the fixed endpoint windows.

The final completion receipt links the independent actual-result reviews, numerical replay and exact published artifact hashes. Code-only approvals are preserved separately from actual-result reviews. The earlier 20-epoch studies and all original checkpoints remain unchanged.

Both families used the same nested training IDs, the same 5,996 previously observed validation photos, 224px full-photo bicubic letterboxing, batch 64, two seeds, 300 epochs and forty fixed validation looks. No pretrained features, teacher, distillation, new confirmation/test scoring, outcome-based pruning or threshold tuning was used. Every frozen training photo was visited once per epoch, including odd batches.

DeiT used a whole-photo adaptation of the [published recipe](https://github.com/facebookresearch/deit/blob/main/main.py): batch-scaled learning rate, five warmup epochs, stronger AdamW decay with token/norm/bias exclusions, stochastic depth, photometric jitter, source-example-weighted Mixup and label smoothing. No crop, CutMix, erasing or off-canvas geometric augmentation was added. EfficientNet retained its previously selected own recipe with a fixed longer learning-rate schedule. Full settings are in [protocol.json](protocol.json).

The recipes, FLOPs and runtimes differ, so this compares the tested pipelines rather than architecture alone or globally optimal settings. A comparison with the old 20-epoch study also combines recipe, schedule and duration changes. Even within these trajectories, an epoch-20 checkpoint is not an independently optimized 20-epoch schedule. The observations establish neither that 300 epochs is optimal nor that more parameters or further data will guarantee improvement.

All reported outcomes use a reused validation set, one frozen training draw and two fixed seeds. The 2,000 shared seven-stratum paired-photo bootstrap draws preserve dependence across models, seeds and epochs; their pointwise intervals are conditional on these trained models, not population-seed uncertainty, multiplicity-adjusted inference or fresh-test accuracy. Forty scoring looks make selected-best metrics optimistic. Larger training sets also receive more optimizer updates at a fixed epoch count. Source primary-class labels do not certify whether any cat is visible; full-photo padding/detail tradeoffs and uncalibrated scores remain limitations.

The source-byte-bound analysis plan records that its detailed contrast list and registration followed training launch. The primary milestones, averaging rules, shared seven-stratum bootstrap and general comparison families were already in the frozen prelaunch protocol. The statistical rules did not change during the documented postprocessing guard revisions. Prior plan/source/review versions are retained under [postprocessing-v1](postprocessing-v1).

The report publishes scalar histories, all validation-look metadata, selected-checkpoint replay arrays, receipts, source snapshots and figures. All 480 original prediction sets and all saved model/full-state checkpoints remain on Windows under work/long-horizon-vit-20261029, bound by the run manifests; model weights and the image cache are not duplicated into Git. Historical milestone bundles retain model, optimizer and RNG states, but obsolete earlier versions of the mutable best.pt were not separately retained. An older milestone may therefore lack the earlier best checkpoint needed for a standalone restore. The final last-checkpoint/current-best resume chain is intact. The historical training completion receipt is preserved unchanged; the separate final study receipt records analysis and review completion.
