# CNN and ViT million image scaling protocol

Status: dataset preparation and GPU profiling; final batch size and training budget will be frozen before test evaluation. No new training results are claimed here.

## Source and binary labels

Use public `benjamin-paine/imagenet-1k-128x128`, pinned to revision `dd3adfd6ecfb3ef3ae26205733bf5d9d5410643b`. Its 13 training Parquet files contain 1,281,167 rows; the labeled validation file contains 50,000. The 100,000-image unlabeled test file is excluded. File metadata, row counts and reference SHA-256 values are recorded in `data/imagenet128_source_manifest.json`; the Windows preparation must additionally download, checksum and decode the actual images.

The mirror uses zero-based ImageNet class order. Cat is the union of labels 281 tabby, 282 tiger cat, 283 Persian, 284 Siamese and 285 Egyptian cat. All other labels are class negatives. They are not exhaustive human verification that no cat appears anywhere in a scene. Wild felids remain outside the domestic-cat target. Verify the stored class names and representative pixels before selection.

Source preprocessing already center-cropped each original photograph to its minimum-side square, resized it through 256 to 128 with Lanczos. The classifiers consume the entire supplied 128 square. This source therefore changes both the corpus and spatial preprocessing relative to the earlier full-scene Open Images experiment; a score difference does not isolate data quantity or prove a single reason for poor earlier performance.

## Frozen image membership

Reserve a balanced validation set from the original training pool first: 200 images from each domestic-cat class (1,000 total) and 1,000 negatives. Use official labeled validation images as the final test set. Freeze a 500-image balanced view of that test before training: all 250 cats and 250 seeded negatives. Also report balanced accuracy, both recalls and ROC AUC on all 50,000 test images.

After checking exact duplicate/cross-split image hashes and positive availability, choose four nested training pools with seed 42. Keep positive fraction 0.5 percent: 1,000 images contain 5 cats; 10,000 contain 50; 100,000 contain 500; 1,000,000 contain 5,000. Distribute positives evenly across the five cat classes, so the smallest set covers every class. Negatives number 995, 9,950, 99,500 and 995,000. Both architectures must receive byte-identical frozen index lists for each size.

A full training epoch must visit every selected unique image once. Do not substitute repeated augmentation or replacement sampling for unique image count. Use explicit class handling for the rare positive class; full permutations with a fixed global class-weighted mean loss preserve coverage. If batches are stratified, retain every image exactly once and record the quota rule. Report actual unique examples visited and total image presentations separately.

## Models and pending GPU recipe

Use the same scratch CatCNN (93,730 parameters) and CatViT (900,482), 128 RGB inputs, 16-pixel ViT patches, and two-class output mapping not_cat 0, cat 1. Preserve the earlier checkpoints. Use Windows CUDA on the RTX 5070 Ti, with a real-device assertion, finite-gradient/optimizer checks, measured throughput and memory, and explicitly recorded mixed precision if used.

Use one fixed recipe across all four sizes after validation-only profiling. Ten epochs is the historical reference; a minimum optimizer-update budget is under review so a larger GPU batch does not reduce the smallest run to only a few dozen updates. Record the final batch, epochs, updates, augmentation, optimizer, learning rate, class weights, precision and checkpoint rule. Select best checkpoint on validation balanced accuracy only; do not choose settings on the test set. One seed remains a limitation.

## Interpretation and deliverable

After training all eight runs, verify saved checkpoints and recompute metrics from predictions. Compare old and new models across corpora where practical to separate source shift from numerical/code correctness. Generate actual class-margin CNN Grad-CAM, class-agnostic ViT attention rollout and signed patch occlusion for matched successes and errors. Check attention-forward equivalence and masking limitations.

The final seminar update will contain exactly three slides with actual heatmap figures, the four-size CNN/ViT results, precise method/counts, and a cautious explanation of low baseline performance. Keep full supporting artifacts in the repository, without republishing the ImageNet corpus.
