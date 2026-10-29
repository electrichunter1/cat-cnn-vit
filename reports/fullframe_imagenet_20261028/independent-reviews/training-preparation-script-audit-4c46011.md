# Preparation orchestration and membership review — 4c46011

Scope: `scripts/prepare_fullframe_imagenet.py`, `scripts/await_fullframe_preparation.py`, and their interfaces to the separately reviewed cache core. Read-only production review. No source edits, dataset downloads, quality training, or Mac optimizer runs.

## Decision

No orchestration or membership-publication blocker found for the existing queued Windows job. The overlap path still cannot start or approve quality training. Full corpus/membership and full-cache GPU performance receipts remain required before coordinator GO.

## Verified source logic

**Historical membership anchor.** `verified_legacy_indices` hashes the historical frozen NPZ against the approved historical recipe before loading arrays with `allow_pickle=False`. When exact old memberships can be reused, the script rechecks that NPZ after the long comparisons, copies it into a uniquely named temporary file, verifies the copy against the same historical fingerprint, and atomically replaces the destination. The historical source file is not rewritten. The new-selection branch writes and fsyncs a separate temporary NPZ. A one-time temporary-file cleanup runs in `finally`.

**Source identities and split safety.** Both original-source filename arrays must have unique nonempty names; filename overlap across training and held-out validation is rejected. Exact input hashes determine eligible training images and reject cross-test duplicates. Full legacy path/label order comparison controls the reuse claim; a failed correspondence or unavailable old eligibility results in explicitly new nested subsets. Every selected N must have the correct number of unique input hashes, zero overlap with internal validation and official test, exactly 0.5% positive labels with balanced breed quotas, and nested memberships. Internal validation must have 2,000 unique input hashes and the balanced view 500. The approved historical NPZ supplies the known old validation/test membership when reused; the new branch derives it through the existing frozen-index constructor.

**Publication ordering.** All membership/uniqueness/quota checks finish before publication. `verify_preparation_inputs` is called before writing the final NPZ and again immediately before final protocol publication. Identity and protocol JSON files use complete fsynced temporary writes plus replace. The protocol is published last, with `approved_for_full_training=False` and an empty approved-size list; its identity/NPZ fingerprints are calculated from the just-published files. An interrupted run can leave NPZ/identity sidecars without the new protocol, but it cannot publish an approved training recipe. An older protocol pointing to changed sidecars fails the existing fingerprint checks.

**Immutable queued inputs.** The watcher hashes all listed preparation sources, itself, the training runner, pinned source manifest, approved historical recipe and historical NPZ at startup, then repeatedly compares those values while waiting and while its child runs. It invokes only the preparation script. On drift it records a stopped state and terminates a live child. Both pending and successful states explicitly retain `training_started=False`. It holds the process-local Windows keep-awake request while waiting/preparing.

**Restart behavior.** Restarting the watcher does not repair, discard or relabel existing journals. The preparation core owns source/code/context and completed-segment verification, including partially renamed arrays. The wrapper records child failure and requires review rather than launching training. The existing fixtures cover torn provenance as pending, per-shard readiness, corrupt pins, partial journal validation, completed segment reuse, final-shard and rename restarts, complete-manifest gating, code drift, and historical NPZ mismatch. Their core details are the data reviewer's scope.

## Independent targeted fixtures executed

The canonical and bundled Mac runtimes currently lack PyArrow, so the full Parquet fixture suite was not run locally and is not claimed here. No library install or dataset download was performed.

- Executed the exact historical-checksum helper in isolation from its Arrow-dependent module import. An exact approved NPZ passed; a changed NPZ with the old expected fingerprint failed.
- Ran the actual watcher with a disposable local filesystem and mocked child/Windows keep-awake actions. A successful preparation child produced `original_cache_and_unapproved_frozen_protocol_ready` with training false.
- In a second watcher fixture, changing watched `models/execution.py` during the child caused `stopped_preparation_input_changed`, terminated the still-active child, and retained training false. Only the preparation command was invoked in either case.

## Small non-blocking operational notes

- The watcher assumes `ROOT/work` already exists. It is present in the active Windows workflow but is absent in this clean Mac checkout and is ignored by Git. A future clean-clone invocation would fail creating its state/log before useful work. Creating that directory is a small portability fix; changing this watched script during the current job would intentionally stop the job, so it is not a reason to disrupt correct ongoing preparation.
- In the non-overlap waiting branch, a parsed wrong-pin provenance record is rejected only once it declares completion. The overlap core rejects a wrong dataset/revision immediately. Earlier rejection would improve diagnostics but cannot turn wrong-pin data into approved training through this wrapper.
- The final input verifier rechecks source/code manifest/completion gates; it is not itself a second full rehash of every cache byte. Actual finalized cache hashes/mtime/schema and segment verification are supplied by the cache core and must be retained in the completion receipt. The training loader still checks those immutable recorded cache sizes/mtimes before quality runs.

These are workflow checks, not evidence that the incomplete original corpus or future model results are already complete. Preserve current partial data and continue the verified queue; require final data and actual runtime audits before training GO.
