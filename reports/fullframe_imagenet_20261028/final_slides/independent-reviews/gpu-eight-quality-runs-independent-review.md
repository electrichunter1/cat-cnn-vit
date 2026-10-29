# Completed quality training: independent GPU and timing review

**The GPU/training evidence passes this audit.** At `2bfed5be8ce7fccd6c14b2bc11c081da343c631b`, all eight completed runs use Windows, the RTX 5070 Ti, CUDA 13.2, Torch 2.14.1+cu132, BF16, batch cap 256, two workers, fused capturable AdamW, combined finite guards and cached normalization. The real training loop asserts CUDA inputs/targets, parameters/buffers, gradients and optimizer tensor state. This review used saved evidence, source and hashes only; no Mac training or inference.

Across the eight runs: **316 complete training epochs, 88,000 successful optimizer updates and 22,510,000 image presentations.** These presentations repeatedly use nested subsets of one million unique training photos. The 1,000/10,000/100,000/1,000,000 settings run 125/13/10/10 epochs respectively to satisfy the frozen minimum-update recipe. Every epoch reports the intended unique-image count, successful updates and complete coverage; CNN and ViT visit-order hashes match for every same-size/same-epoch pair. All per-epoch throughput arithmetic, planned/actual totals and telemetry summaries recompute correctly.

## Main million-photo results for slide notes

| Measurement | CNN | ViT |
|---|---:|---:|
| Unique training photos | 1,000,000 | 1,000,000 |
| Epochs / image presentations | 10 / 10,000,000 | 10 / 10,000,000 |
| Successful optimizer updates | 39,070 | 39,070 |
| Sum of measured training epochs | 1,000.324 s (16.67 min) | 469.618 s (7.83 min) |
| Recorded job duration | 1,020.097 s (17.00 min) | 484.774 s (8.08 min) |
| Aggregate training throughput | 9,997 images/s | 21,294 images/s |
| Median epoch throughput | 10,142 images/s | 21,766 images/s |
| Whole-job GPU sample median / mean | 97% / 93.91% | 87% / 82.17% |
| GPU samples | 495 | 235 |
| Peak PyTorch allocated tensors | 1.656 GiB | 0.562 GiB |
| Peak device-wide used memory | 7,690 MiB | 4,626 MiB |

Suggested note: “Both models trained on the Windows NVIDIA GPU. Ten passes through the million-photo subset took about 17 minutes for CNN and 8 minutes for ViT including validation, checkpoints and final testing. GPU samples were usually 97% and 87%, respectively. This verifies useful GPU work; it does not prove theoretical maximum efficiency.”

The training sums include preprocessing, augmentation, transfers, forward/backward, optimizer, metrics and first-epoch worker startup. They exclude validation and checkpoint writing. The recorded job duration includes those training epochs plus validation, checkpoint saving, final testing/export and monitor shutdown; it excludes interpreter startup, source/data checks and initial model setup before `experiment_start`. The remainder is 19.774 s for CNN and 15.157 s for ViT, of which explicitly timed validation is 7.611 s / 6.342 s. Do not describe that entire remainder as GPU idling or pure disk I/O. Data download/preparation and separate hardware profiling are additional work.

Whole-job utilization comes from device-wide snapshots roughly every 2.06 s, including startup, validation, saving and final test. It is a sample mean/median, not exact time-weighted training occupancy. Histories lack epoch UTC boundaries, so a training-only utilization statistic cannot be recovered reliably. Maximum observed gaps are 2.648 s / 2.255 s for the million-photo runs; all timestamps increase and values/memory bounds are valid. Device memory includes Windows, CUDA context and other GPU users. Tiny ViT jobs have only 11–13 snapshots and 1% medians; brief training bursts and setup/I/O make those coarse whole-job medians unsuitable for judging training-kernel efficiency.

## Freeze, runtime choice and postrun binding

All eight run configurations contain the exact approved protocol hash `5a4c4c1012cfdfb3283d1f97ac07c660fdced67d1b69200d3f38ab7dd07939b8` and the same 132-file executable inventory as the committed prelaunch GO. All 132 source hashes match current bytes and their recorded Git trees across five run commits. Reported dirty/untracked paths are result/status artifacts; executable sources remain frozen.

The two-worker choice is bound to the earlier actual one-million-photo hardware profile: paired combined median epochs total 148.6676 s versus 149.0041 s with four workers, with the predeclared within-2%-prefer-fewer rule. That profile used discarded models and separately measured startup and per-trial telemetry. Its CNN/ViT medians (9,843 / 21,243 images/s) and trial utilization (97% / 85–88%) are distinct from these final quality-job summaries. Historical cropped runs and the 51,200-photo pilot are also different measurements; no isolated hardware speedup, isolated crop effect or maximum-efficiency claim follows from comparing them.

The current executor snapshot SHA is `fdc9a79eca745c62eb9f648a81cdcfe5a1e94311dbcbc68d4c87ee56853fb6ba`. Exact current plan/executor review fields, launch attestation, current probe receipt and nested final binding-probe SHA all join. Source checks require current top-level hashes, and retained probes cover rejection of historical-only hashes plus resetting failure flags before writing a receipt. All 48 original run artifacts were independently rehashed (78,647,334 bytes) and match the outer snapshot. The outer producer receipt is complete/passed with all seven stages, while `quality_and_slides_approved=False` correctly remains explicit. This limited GPU/source audit does not replace the separate actual metric/map/visual audits.

Detailed per-run timings, utilization, memory, gaps and hashes: `gpu-eight-quality-runs-independent-review.json` in this task's `work/` directory. No production source, model, output or slides were changed.
