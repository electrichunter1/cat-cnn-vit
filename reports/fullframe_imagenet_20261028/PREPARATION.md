# Full-scene replacement experiment — preparation and review

The user explicitly requested the million-image target with the entire photograph retained, Windows CUDA execution, and up to six readable slides including GitHub integration and a real screenshot. Preserve the existing native deck and historical cropped results. No replacement quality results are claimed yet.

## Original source

Public `benjamin-paine/imagenet-1k`, pinned to `ac6a45918fb830d6d1555b01090d7b991e8f8a4a`. The selected 310 training and 14 labeled validation Parquet shards plus README/LICENSE total 153,248,194,711 bytes. The 100k unlabeled test split is excluded. Hub metadata reports ungated/public; downloads use `token=False`, with no account, terms acceptance, or private credentials. Every source LFS SHA256 will be verified. The full corpus remains ignored/local.

The first physical original shard has 4,133 rows. Its first 20 images have varying dimensions, including 200×150, 500×375, 153×202 and 693×800. Source filenames and labels in the first eight rows exactly match the old cropped mirror. See `source-first-shard-samples.json`; this is sample evidence, not yet an all-corpus identity claim.

The old cropped mirror cannot recover missing edges. It remains a historical preprocessing baseline. The replacement cache is generated from original variable-size photographs, not by padding the existing cropped cache.

## Input correction and evidence

`data/full_frame.py` fits the entire oriented RGB photograph within 128×128 and pads remaining canvas space using rounded normalization-mean RGB. It performs no crop and preserves aspect ratio to pixel-rounding precision. Downsampling still loses fine detail; full field of view does not mean original-resolution or lossless inputs.

This follows the fit-and-pad approach documented for [Ultralytics ClassifyLetterBox](https://docs.ultralytics.com/reference/data/augment/#ultralytics.data.augment.ClassifyLetterBox). [Pillow ImageOps](https://pillow.readthedocs.io/en/stable/reference/ImageOps.html) documents contain/pad operations separately from crop-based fitting. No new detection model or Ultralytics dependency is introduced.

New training defaults to letterbox and stores the mode in each checkpoint. Evaluation and single-photo prediction read that metadata. Metadata-free historical checkpoints retain their original stretch behavior. The new cached trainer is gated against calling the cropped source “full-frame.” Geometry tests cover wide, tall, square and extremely thin images; four colored edge landmarks remain visible in both wide and tall fixtures. Checkpoint prediction agrees with the specified saved preprocessing for both architectures.

Current suite: 69 tests, 67 passed, 2 existing Windows symlink skips. Includes actual CUDA tests. Full original-source decode, all-row source identity checks and actual-data end-to-end GPU benchmarks are pending.

## Matched comparison and launch gates

Keep architecture, seed42, 0.5% positive fraction, per-breed counts, AdamW recipe, BF16/FP32 policy, full-epoch coverage, exposure budgets and ten validation selection looks unchanged for the initial preprocessing comparison. `proposed-recipe.json` is explicitly unapproved. No long replacement training has started.

The preparation script compares every original source filename and label with the old mirror. Reuse the exact prior training/validation/test memberships only if all identities, new pixel uniqueness and cross-split checks pass. Any membership differences must be explicit. Both models share each frozen set and epoch order.

This changes framing, object scale, padding and interpolation relative to the provider crop/Lanczos path. Call it a matched-photo preprocessing comparison if all identity checks pass; do not attribute the entire difference solely to cropping. Separate subsequent architecture, augmentation, batch or compile changes as distinct experiments.

Before long runs, complete source checksums, every-image decoding and original/cache hashes, held-out disjointness and unique counts, reviewer checks, and bounded actual-data CUDA numerical and end-to-end throughput tests. Select useful GPU settings from measured examples/sec, memory headroom and numerical behavior. No test scores may choose settings or checkpoints.

The downloader initially used plain HTTP and stalled on some shards. It now uses the official `huggingface_hub==2.3.0` / `hf_xet==1.7.1` resumable public client. Completed files are retained and independently hashed. See `preparation-status.json`; a reliable completion ETA is not yet established.
