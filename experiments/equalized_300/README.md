# Equalized nine-architecture comparison

Status: **planned; the missing runs have not been launched**.

The user selected the existing audited training grid: **5,000 / 10,000 / 19,994
photos, 300 epochs, seeds 42 and 123**. The nine architectures are `cnn32`,
`cnn64`, `cnn128`, `resnet18_half`, `vit128`, `vit256`, `convstem_vit128`,
`efficientnet_b0`, and `deit_tiny`.

Read [protocol.json](protocol.json) for the complete 54-run inventory and
acceptance rules. Twelve published EfficientNet/DeiT runs are candidates for
verified reuse. The other 42 require fresh 300-epoch schedules. No new-run or
new-heatmap completion is claimed by this plan.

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

Training data and checkpoints are on BuzzPC under
`C:/Users/maxhu/Documents/GitHub/cat-cnn-vit/work/`. This Mac has MPS but no CUDA
and does not contain those caches or the later checkpoints. Both the Mac MPS GPU and Windows CUDA GPU will run disjoint assigned cells
concurrently. A verified copy of the same train+tune pixel cache must first be
transferred to this Mac; actual runtime and memory are measured on both GPUs.
Host, library and numerical precision differences must be recorded.

Historical results and their exact source bytes stay intact. The new study's
working output belongs in `work/equalized-300-20261115/`. Final reports will be
published only after actual training, numerical replay, heatmap and metric
verification are complete.
