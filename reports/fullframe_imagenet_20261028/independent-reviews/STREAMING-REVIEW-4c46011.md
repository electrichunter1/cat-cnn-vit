# Independent streaming preparation review

Reviewed commit `4c46011c7280fec9c4a37f2018b92d4d4ac6438e`, primarily `data/imagenet_fullframe.py`, `evaluation/test_fullframe_streaming.py` and publication gates in `scripts/prepare_fullframe_imagenet.py` / `training/imagenet_scale.py`.

**Conclusion: no production blocker found. The normal public preparation flow remains fail-closed: overlapping downloads with decoding does not make a partial corpus eligible for final publication, frozen memberships or training.** Actual full-corpus source/cache/membership receipts remain required before approval; this review does not claim that live Windows preparation has finished.

## Why a partial corpus cannot become final

- `_source_manifest` requires the exact 310-training/14-validation shard paths plus README/LICENSE. It rejects missing/duplicate coverage, non-file entries, malformed Git IDs, missing LFS hashes and inconsistent LFS sizes.
- `_read_provenance` binds dataset and revision. A missing or torn in-place downloader JSON is pending in overlap mode, never a complete/verified receipt. `_provenance_records` rejects duplicate/unknown paths and mismatched verified flags, sizes, Git blobs or LFS/SHA256 digests.
- `_verified_source` waits for the particular source receipt, then independently rehashes its complete local bytes **before opening Parquet**. A completed provenance marker cannot excuse a missing verified shard.
- Each split uses the complete expected array shape, but that preallocation is not evidence of decoded rows. The code separately checks actual Parquet and decoded counts, rejects overrun/underrun, requires every sorted shard, and validates complete shard totals before creating a split receipt.
- A finished training split may be recorded while validation is still pending. Global `cache/cache-audit.json` is written only after both full splits finish, exact complete download provenance exists, source documents are independently checked and preparation code/manifest hashes remain unchanged.
- `freeze()` calls `prepare_cache()` before reading/choosing membership. It subsequently verifies original filename uniqueness/cross-split identity, legacy filename/label correspondence, new-input pixel uniqueness/disjointness and expected counts. It rechecks final preparation inputs, publishes the frozen archive and identity audit, and commits the proposed protocol **last**. The proposed protocol remains explicitly unapproved with an empty approved-size list. Full training requires an independently approved protocol whose receipt/index hashes match.

## Recovery correctness

Every atomic shard receipt describes a contiguous prefix, exact pinned source SHA, row count/global offset, a valid independent source replay row and SHA256 of **all six cache segments** (images, labels, cached-pixel hashes, original-pixel hashes, dimensions and original filenames). On restart, actual source hashes/row counts and all six recorded segment hashes are rechecked before skipping a completed prefix.

An interrupted unjournaled tail is rewritten from the last committed whole-shard offset. Existing partial arrays must have the exact dtype and shape. Journaled final-shard recovery does not depend on a loop variable created only by fresh decoding. All mappings are explicitly flushed/closed before Windows renames. A restart that finds some arrays renamed to final names and others still partial can reopen and validate them consistently. Existing final split/global receipts trigger independent source and complete-cache byte/schema checks rather than trusting filenames alone.

Atomic JSON writes use an exclusive temporary file, flush/fsync, then replace. An interrupted JSON write preserves the previous committed receipt. Cache corruption is rejected, rather than being silently accepted as completed recovery. This is not a promise of automatic repair after arbitrary storage failure.

## Executed verification

A binary PyArrow 26.0.0 dependency was placed only under taskwork `work/streaming-audit-deps`; the project environment and production files were not changed. The official test file creates only three tiny training examples and two validation examples. No Mac dataset training or large source download occurred.

The first unmodified Mac run produced **16 passes and one fixture-path error**: `TemporaryDirectory()` used `/var/...`, while `prepare_cache` correctly resolved it to `/private/var/...`; the test's `Path(path).relative_to(self.folder)` rejected those aliases. This is a test portability issue, not a source/preparation failure. An external test-only harness canonicalized `self.folder` after setup without modifying repository files. Then **all 17 streaming fixture tests passed in 1.890 seconds**.

Covered cases include future-shard wait ordering; torn/missing provenance; corrupt receipts and source bytes; dataset/revision mismatch; each of six cache segment mutations; dtype mismatch; bad journal path/hash/offset/count; wrong total row counts; recovery after the last journal, during renames and from complete receipts; withholding global publication until the completed download marker; incomplete/duplicate final provenance; code drift; and fingerprinting historical frozen indices.

Suggested test-only portability correction: resolve the fixture's temporary folder in `setUp`. The external harness and both original/canonicalized logs are retained beside this report. This correction is safe to make separately because test source is not part of the live preparation hash set.

## Boundaries

- Full-source bytes must still finish downloading and pass the actual live receipts. A successful tiny fixture is not a completed million-image dataset.
- Keep the eight preparation-source files unchanged during the live run; deliberate hash guards reject drift. The environment/Pillow/PyArrow runtime should also remain fixed across resumption; the current preparation receipts primarily bind source/spec hashes, so this review does not claim package-upgrade resilience.
- This gate protects against normal interrupted, incomplete or corrupted pipeline state. It is not an adversarial guarantee against an actor deliberately forging every local manifest/receipt and approval hash.

Reviewed file SHA256s:

- `data/imagenet_fullframe.py`: `1a9b3242d32fe7fbd7267f497f335a3f30fdfdd904d2ad7b8684be2d7e0e63b8`
- `evaluation/test_fullframe_streaming.py`: `22915426abbf470bad69ee927844650dc1a6fe3e206d11cf91c1be05e1da9f3b`
- `scripts/prepare_fullframe_imagenet.py`: `c224312aa890886f87d1a88f7a38ebf71612a1bcd7190617e8416fbb44364cd4`
- `training/imagenet_scale.py`: `3a29dcae201acc0b2dccc1fbc2ffb7428cb1afdbe11904fa144e95f7259685df`
