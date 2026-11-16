# Equalized nine-architecture comparison

Status: **dual-GPU quality training is running; the whole study is incomplete**.

The immutable [ownership file](ownership.json) assigns 11 fresh cells to Mac MPS
and 31 to Windows CUDA, using measured throughput to balance the two queues.
Twelve historical EfficientNet/DeiT runs passed reuse verification and already
have their 24 endpoint heatmap sets. See [live published status](../../reports/equalized_300_20261115/windows-status.json)
and [the Mac status](../../reports/equalized_300_20261115/mac-status.json).

The user selected the existing audited training grid: **5,000 / 10,000 / 19,994
photos, 300 epochs, seeds 42 and 123**. The nine architectures are `cnn32`,
`cnn64`, `cnn128`, `resnet18_half`, `vit128`, `vit256`, `convstem_vit128`,
`efficientnet_b0`, and `deit_tiny`.

Read [protocol.json](protocol.json) for the complete 54-run inventory and
acceptance rules. Twelve published EfficientNet/DeiT runs are candidates for
verified reuse. The other 42 run fresh 300-epoch schedules. Individual cells and
heatmaps are complete only when their actual endpoint audits/receipts pass.

All runs use the exact existing source-image folds, 224px bicubic whole-photo
letterboxing, effective batch 64, full image coverage, the same fixed validation
looks, and the same checkpoint-selection rule. Family-specific learning and
regularization settings must be frozen before new outcomes and disclosed.
Equal epochs/data do not mean equal FLOPs or an architecture-only comparison.

Every run needs explanations for both selected-best and epoch-300 weights.
A fixed shared set of 16 validation photos is chosen without inspecting model
outcomes. Signed occlusion is common to every architecture; Grad-CAM and attention
rollout supplement it where appropriate. That is 108 checkpoint sets and 1,728
matched example panels. The reused validation split remains reused validation,
not a new test result.

Historical training data and checkpoints are on BuzzPC under
`C:/Users/maxhu/Documents/GitHub/cat-cnn-vit/work/`. The new Windows queue is in
the sibling `cat-cnn-vit-equalized-300-20261115` checkout. The Mac has the exact
hash-verified train-plus-validation cache in
`work/equalized-300-20261115/cache` and trains its assigned cells through MPS.
Both GPUs are running disjoint assignments using the measured allocation.
Completed Mac artifacts transfer to Windows over the existing direct Ethernet
link. Host, library and numerical precision differences accompany each run.

Historical results and their exact source bytes stay intact. The new study's
working output belongs in `work/equalized-300-20261115/`. Final reports will be
published only after actual training, numerical replay, heatmap and metric
verification are complete.

The planning estimate is roughly 17 hours of work on each machine, or about
21 hours allowing for overhead, with final replay/maps afterward. This is a
throughput estimate, not a completion promise or proof of maximum GPU utilization.
The Mac training process and `mac_finish.py` run independently of the chat:
the latter waits for all 11 cells, independently verifies metrics/order hashes,
generates native MPS replay/maps, and publishes Mac-owned outputs through an
isolated Git worktree. The Windows pipeline does the corresponding work for its
31 cells. The final combined report requires 54 verified runs and 108 endpoint
explanation sets on the identical 16 source-labeled photos.

The [CPU analysis](analyze.py) recomputes all saved prediction metrics and
exports the combined per-seed tables, epoch-window and data-size plots, vector
PDF figures, and a LaTeX table. It runs when both quality queues and the full
Mac import are complete. The [paper materials](../../paper/README.md) explain
the scientific scope and connect the measurements to the manuscript.
