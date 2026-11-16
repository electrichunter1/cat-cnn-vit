# Equalized nine-architecture comparison

The selected grid is complete with **54 verified runs, 108 checkpoint sets,
and 1,728 matched checkpoint/photo examples**. The
[completed analysis](../../reports/equalized_300_20261115/analysis/README.md),
[paper figure](../../reports/equalized_300_20261115/paper-figures/matched_occlusion.pdf),
and [paper materials](../../paper/README.md) contain the results and their
evaluation scope. The [completion receipt](../../reports/equalized_300_20261115/completion.json)
records the final verification.

The immutable [ownership file](ownership.json) assigns 11 fresh cells to Mac MPS
and 31 to Windows CUDA, using measured throughput to balance the two queues.
Twelve historical EfficientNet/DeiT runs passed reuse verification. Windows
published 86 checkpoint sets and Mac published 22. See [published Windows status](../../reports/equalized_300_20261115/windows-status.json)
and [the Mac status](../../reports/equalized_300_20261115/mac-status.json).

The user selected the existing audited training grid: **5,000 / 10,000 / 19,994
photos, 300 epochs, seeds 42 and 123**. The nine architectures are `cnn32`,
`cnn64`, `cnn128`, `resnet18_half`, `vit128`, `vit256`, `convstem_vit128`,
`efficientnet_b0`, and `deit_tiny`.

Read [protocol.json](protocol.json) for the complete 54-run inventory and
acceptance rules. Twelve published EfficientNet/DeiT runs passed verified reuse.
The other 42 completed fresh 300-epoch schedules and endpoint audits.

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
Both GPUs completed disjoint assignments using the measured allocation. The Mac
prediction evidence reached Windows through the verified compact private Git
export, alongside the available direct Ethernet transfer. Host, library and
numerical precision differences accompany each run.

The study's local working output is in `work/equalized-300-20261115/`. The
published reports include the completed training audits, native numerical
replays, galleries, and metric verification.

The Mac training process and `mac_finish.py` completed independently of the chat.
The finisher verified metrics and order hashes for all 11 cells, generated native
MPS replay/maps, and published through an isolated Git worktree. The Windows
pipeline completed the corresponding work for its 31 fresh cells and the
12 historical cells.

The [CPU analysis](analyze.py) recomputes all saved prediction metrics and
exports the combined per-seed tables, epoch-window and data-size plots, vector
PDF figures, and a LaTeX table. Its completed verification covers 16,200 epoch
orders and 2,160 saved prediction sets. The [paper materials](../../paper/README.md) explain
the scientific scope and connect the measurements to the manuscript.
