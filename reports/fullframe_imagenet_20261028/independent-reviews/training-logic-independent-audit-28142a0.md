# Focused closure review — 28142a0

Read-only follow-up to the `3d70633` findings. No production edits, commits, dataset training or Mac optimizer runs were performed.

## Closed

1. **IEEE replay and restoration.** `exact_gelu_ieee_v1` explicitly requires exact GELU, disabled fused MHA fastpath, IEEE CUDA matrix multiplication, IEEE cuDNN convolution and disabled cuDNN benchmark. On CUDA-built PyTorch, the context sets all of those flags and restores incoming values in `finally`, including when the scoped work throws. On this CPU/MPS Mac it controls the relevant MHA flag without calling unavailable CUDA policy APIs. Ordinary historical checkpoints with no policy leave incoming settings alone.
2. **New checkpoint policy completeness.** Versioned full-frame checkpoints now reject missing, incorrect or inconsistent execution metadata. Validation occurs at checkpoint creation, actual inference loading, explanation-cache contract validation and scoped inference. Historical provider-cropped checkpoints remain recognized separately, and raw-photo prediction cannot silently stretch them.
3. **Executed-source provenance.** The training entry point now hashes all tracked Python/shell/requirements sources and `.gitattributes`. Dirty tracked executable source is rejected before quality training; untracked imported project helpers under data/models/training/evaluation are also rejected. Git status is retained, while documentation/result changes are permitted and recorded. New execution and normalization/factory helpers are covered. The pixel-preprocessing implementation was not changed by this patch, so the previously frozen geometry hash is preserved.
4. **Pilot verification and residency parity code.** The benchmark now verifies all recorded pilot cache byte sizes/SHA256s and the source-manifest SHA256 before timing. It compares all 51,200 streamed/resident image bytes, targets and original row order. One-update candidate comparison includes the complete model state (including BatchNorm buffers) and optimizer tensors, rather than trainable parameters alone. The actual Windows parity/benchmark receipt remains the final empirical gate; this review does not turn code into a claim that an unfinished check passed.

## Focused regression evidence

- The new missing/wrong-policy guard test passed through the real loader, prediction/evaluation entry points and explanation validator.
- Scoped exact-GELU native versus instrumented forward and MHA-state restoration passed.
- The conflicting TF32/benchmark-state plus exception-restoration test is correctly CUDA-only and skipped on this Mac. Windows reports its full 76-test suite passed with only two symlink skips; the actual CUDA policy test therefore must be retained in that receipt.
- An independent temporary-Git fixture verified that clean source produces the complete receipt, a dirty `models/execution.py` is blocked, an untracked imported model helper is blocked, and documentation changes remain allowed but recorded. This touched only a disposable temporary repository, not production files.

## Remaining prelaunch conditions

- Finish the full original-source download/decode, source-ID correspondence, exact-input uniqueness, reserved validation/test separation and frozen membership audit. Preserve same photograph memberships where actually valid; otherwise label changed membership.
- Freeze the reviewed recipe with the new complete execution policy and selected measured runtime flags/workers before quality test results. Geometry correction, canonical execution and any threshold/architecture changes must be distinguishable in comparison claims.
- Retain passing real Windows CUDA numerical, finite-guard, pilot-hash, streamed/resident parity and throughput receipts. Use the streamed production result when reporting million-image runtime; resident measurements are a hardware upper bound.
- At launch, the new source receipt must pass on the actual Windows checkout and its recorded Python hashes should match the reviewed commit. Power protection/CUDA guards remain in force. After training, independently check coverage, selected epochs, optimizer counters, checkpoint reload and predictions.

No new training-logic blocker was found in `28142a0`. This reviewer clears the previously identified execution/preprocessing/provenance code issues, conditional on those remaining data/runtime checks. Correct full-frame computation does not guarantee an accuracy increase, calibrated softmax or absence of incidental cats in nominal negatives.
