# Independent result-verifier audit: 54fba69

Reviewed commit `54fba69f879c13263ff26cfa1f5f64fd24a7b6d6` in `/Users/maxnguyen/Developer/cat-cnn-vit` on 2026-10-28. Production files were read only. No Mac training, optimizer update, dataset download, or production edit occurred.

## Verdict

No concrete blocker found in the changed result verifiers. The new reporting gates fail closed for incomplete inventories, stale hashes, input substitution, source/label mismatch, invalid metrics, wrong selection, and missing full-frame CUDA replay receipts. This clears the verifier changes, not the pending quality-training launch or future results. Complete original-source/cache/membership gates and full-cache Windows performance receipts remain prerequisites controlled by the parent.

## What was checked

- `evaluation/verify_imagenet_scale_results.py`: exact CNN/ViT x 1k/10k/100k/1m inventory and seed; no implicit historical protocol for new paths; approved source pin, preprocessing specification, execution semantics and all four approved sizes; canonical cache-file path, byte length and SHA; uint8 NCHW 128 image header; source-label range; original-source identity/dimension/hash-array schema; exact frozen membership keys, counts, breed quotas, nesting, uniqueness and pixel separation; official and balanced test memberships.
- History checks derive the number of epochs and updates from the protocol, enforce ten predeclared eligible looks and the diagnostic-only epoch-10 look, reconstruct earliest-tie validation selection, verify class counts and confusion-derived displayed metrics, and compare total exposures and optimizer updates. Each epoch needs full coverage, a distinct identity-order digest and positive logged GPU allocation. Architectures must report the same identity orders for each size.
- Every official test row must have index 0..49,999 in order, source label equal to the verified cache, and the correct binary mapping. All displayed confusion metrics, precision, recall, F1 and direct pairwise tie-aware AUC are recomputed independently. Scores must be finite probabilities and decisions agree with their implied argmax except the explicitly narrow float32-half boundary.
- Selected checkpoint SHA, config, epoch, architecture, class mapping, preprocessing/execution metadata, finite tensor keys/shapes/dtypes and strict loading are checked. Final checkpoint additionally requires every parameter's finite AdamW moments and exact step counter plus CNN BatchNorm update counters. Serialized CUDA storage evidence is checked independently of loading onto CPU.
- Full-frame executable-source receipts must cover the exact executable file set at the recorded Git commit and match the Git blobs; missing helpers or dirty-source assertions cannot silently pass. Historical four-file receipts remain explicitly historical.
- New full-frame final status requires separate all-50,000-row raw-logit CUDA replay receipts bound to checkpoint, CSV, protocol, actual canonical image and source-label file hashes; zero decision disagreements and fixed <=2e-5 score error. The verifier itself does not claim live inference.
- `evaluation/verify_cross_domain_results.py`: explicit new-source matrix mode cannot silently reuse historical mode; exactly four checkpoint definitions and eight model x trained-input x tested-input cells; complete paired source IDs/order/labels; image/label bytes bound to audited cache; original-source pin/spec; explicit off-diagonal preprocessing override; all-row CSV metric recalculation; hash-bound CUDA replay receipt for every cell. Progress mode always remains incomplete.
- New paired figures accept an explicit unique ordered index list and check coverage in both prediction CSVs. Full-frame figures record source identity and photo/padding boundaries. This is helpful for fair illustrative comparisons, while heatmaps remain illustrative.

## Independent executions

1. `python -m unittest evaluation.test_fullframe_result_verification -v`: **21/21 passed** on Mac CPU using only tiny synthetic tensors/files. Includes missing/duplicate inventory, protocol/cache substitution, canonical path/header, metric corruption, earliest-tie/coverage/totals, checkpoint tensors/optimizer counters, absent source helper, stale replay and paired-matrix controls. The matrix fixture deliberately mocks checkpoint schema validation because that is separately tested; it is not a live trained-model replay.
2. New fixed-index explanation test: **1/1 passed**.
3. Ran actual history, best-checkpoint, final-checkpoint and executable-source verification on each of the eight preserved historical run folders. **8/8 passed** with real saved weights and optimizer state; no forward training/inference was run:

| Model | Images | Selected epoch | Updates | CUDA storages | Historical source files |
|---|---:|---:|---:|---:|---:|
| CNN | 1,000 | 13 | 500 | 33 | 4 |
| CNN | 10,000 | 12 | 520 | 33 | 4 |
| CNN | 100,000 | 3 | 3,910 | 33 | 4 |
| CNN | 1,000,000 | 6 | 39,070 | 33 | 4 |
| ViT | 1,000 | 38 | 500 | 168 | 4 |
| ViT | 10,000 | 11 | 520 | 168 | 4 |
| ViT | 100,000 | 9 | 3,910 | 168 | 4 |
| ViT | 1,000,000 | 10 | 39,070 | 168 | 4 |

4. Constructed a receipt from the actual clean current executable tree and checked it against recorded Git blobs: **126/126 files verified**. This checks the real source-selection and path-normalization logic rather than only mocks.

## Verification boundaries for the final workflow

- The full image caches are not on this Mac, so the corpus-scale cache rehash and full `verify_experiment` were not run here. They must run on the completed Windows cache.
- Future CUDA replay receipts are still required. JSON assertions are checked and bound to artifacts; this CPU tool does not independently execute CUDA or decode the provider's original source. Producer receipts and their stated evidence remain part of the final review.
- The matrix verifier explicitly certifies a supplied fixed-checkpoint matrix, not training-selection correctness. Run the strict eight-run verifier as well and use the same SHA-identified selected checkpoints in the matrix.
- Exact hashes prove byte identity/separation, not near-duplicate absence. Negative ImageNet primary labels do not prove the photograph contains no incidental cat.
- Cropped versus full-frame inputs also differ in scale, padding and interpolation; historical and corrected execution policy may differ. A gain must not be described as a cropping-only causal estimate. No corrected full-frame accuracy result exists yet.
