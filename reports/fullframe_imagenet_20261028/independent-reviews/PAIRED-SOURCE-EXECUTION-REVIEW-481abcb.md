# Paired-source and execution review — 481abcb

Read-only scope: `source_inventory`, `audited_cache_path`, `ascii_identities`, `audited_validation_shards`, `derive_source_identities`, `require_paired_sources`, `fixed_evaluation_policy`, and `actual_pass` in `evaluation/build_paired_preprocessing_matrix.py`, plus their direct dependencies/caller. Local HEAD was `e55167379ebe849357edf6061314e75114ff564b`; its changes after `481abcb` are documentation only, and the reviewed builder/test files are byte-for-byte unchanged. Final certificate/selected-checkpoint/provenance joins belong to the separate training-agent review.

**No concrete blocker found in this scope.** Fourteen targeted existing fixtures passed in 1.577 seconds. Additional independent adversarial CPU fixtures passed. No training, real corpus download, or production edit occurred. These are software checks, not actual all-50,000-photo receipts or GPU execution evidence.

## Source and actual-pixel binding

- Production derivation fixes `expected_rows=50000`; reduced row counts/layouts are function arguments available to tiny fixtures, not CLI options. It independently reads every validation shard's projected `image.path` and `label` columns, not JPEG bytes. A generated receipt requires decoded counts to match actual Parquet metadata, approved per-shard counts/contiguous starts, and the full 50,000-row total.
- Complete provenance must contain exactly the pinned file layouts: cropped source 13 train + 1 validation + 2 documents, and original source 310 train + 14 validation + 2 documents. Dataset/revision constants are enforced (`dd3adfd6ecfb3ef3ae26205733bf5d9d5410643b` cropped; `ac6a45918fb830d6d1555b01090d7b991e8f8a4a` original). Duplicate/missing/unverified receipts and incomplete completion markers fail.
- Raw validation files are size/SHA256 checked against their LFS digests **before Parquet open**, then hashed again after projected-column reading. Their exact path/SHA is joined to the already approved cache-audit shard ledger, which also binds actual row counts/order. Rewriting local source filenames/tree/provenance while preserving the approved cache audit cannot substitute a different raw identity source. The original-source tree hash additionally equals the hash in its cache audit.
- `audited_cache_path` accepts the exact canonical `cache/validation-*.npy` receipt, then rehashes the actual file opened by the runner. Image array shape/dtype and all source labels are validated. Raw labels must equal the actual audited cache labels for **every row**, in order. The original-source raw filenames must additionally equal the separately audited existing ID array for every row.
- IDs retain exact ASCII filenames, reject embedded NUL/empty/non-ASCII/overlength/duplicate entries, and are not collapsed to class labels or basenames. `require_paired_sources` demands exact filename and source-label array equality in the same order. Thus it will reject a within-class photo reorder even when the entire label sequence stays unchanged. The old-cropped cache receives an immutable derived ID array and receipt from its actual pinned raw validation shard.

These are strong, appropriate contracts for the requested all-row correspondence. They must still run on the real completed Windows source/cache. A passing three-row fixture does not establish that the real 50,000 filename arrays match. Exact filename+label correspondence establishes photo identity between these mirrors; it does not imply equality of their cropped/full-frame pixels or independently prove every source label is semantically correct. Image/cache decoding itself remains bound to the approved preparation/cache audit rather than re-decoded during this identity-only phase.

## Execution and finite raw decisions

- The real build requires Windows, available CUDA and the assigned RTX 5070 Ti; the shared evaluator also checks actual model/input/target CUDA devices. Evaluation uses actual cached tensors with no extra resize/crop, FP32 parameters/buffers, disabled autocast, fixed loader order and raw-logit argmax.
- The outer fixed policy explicitly enables historical MHA fastpath and sets IEEE CUDA matmul/convolution precision with cuDNN benchmark off. Canonical full-frame checkpoint context disables MHA fastpath and requires its exact-GELU/IEEE semantics; after each pass it restores the historical outer policy. The actual settings are recorded separately for generation and replay, acknowledging the historical/canonical numerical difference rather than concealing it.
- Every actual pass installs the forward guard **before** shared evaluation computes loss/softmax/argmax. It requires FP32 tensor logits of exact `[current_batch,2]` shape and all finite values, checks every model call, requires at least one batch, and removes the hook even after failure. Same-input original CSV replay and the separate fresh second pass are additional checks managed by the producer/verifier.

## Verification evidence

Existing targeted tests: all 12 `IdentityDerivationTests`, plus actual-pass guard and historical/canonical policy tests, passed. They exercise projected columns, actual source/cache label and ID correspondence, duplicates, missing/incorrect inventories, checksum-before-open, mutable source replacement, approved-ledger path/SHA/rows/offsets and actual Parquet counts.

Independent probe `probe_paired_source_execution_481abcb.py` and result `paired-source-execution-probes-481abcb.json` additionally verified:

- Embedded-NUL/whitespace/nonstring/duplicate IDs reject; an exact same-class photo permutation rejects.
- NaN, positive/negative Infinity, FP64 logits, wrong class count, wrong batch size and a non-Tensor output all fail before the evaluator reaches its scoring step. Hooks are cleaned after all seven failures.
- All four global evaluation settings restore after an injected caller exception.
- A canonical cache symlink escaping to identical external bytes still rejects on the Mac filesystem.

No final-quality, training or matrix-execution approval follows from this code review. The real complete source/cache/frozen-split/identity receipts, strict completed runs and actual Windows GPU passes remain prerequisites.
