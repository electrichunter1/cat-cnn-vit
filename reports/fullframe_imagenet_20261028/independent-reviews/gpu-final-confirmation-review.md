# Final bounded Windows GPU confirmation review

Reviewed `gpu-benchmark-confirmation.json` and `gpu-confirmation-summary.json` at Mac HEAD `d45340ce5ef691ec9666e0225aee884c7f7975e5`, including executable source from `b649412bb55f084d6bee933545c76cdf50e5a48d`. This was independent receipt arithmetic/hash/source review only; no Mac training or hardware profiling. Live CUDA execution and cache-byte checks are Windows runner evidence.

## Result

All 18 retained timing trials pass the intended gates: three trials for each of six model/runtime rows, 400 successful updates, 102,400 image presentations, 51,200 unique pilot row identities, 50 warmup batches and at least five timed seconds. All timed visit-order hashes agree. Every throughput equals presentations divided by elapsed time, every reported median recomputes exactly, and the summary matches the underlying JSON. The summary artifact SHA256 matches `af6ddb04067db8680e75b7fdba985546c2ad21c1e83b6c921f102dd3974ad4a7`.

| Model | Streamed baseline, images/s | Combined finite check + cached normalization, images/s | Throughput gain | Fixed-work time reduction | Resident comparison, images/s |
|---|---:|---:|---:|---:|---:|
| CNN | 7,923.40 | 8,098.57 | 2.2107% | 2.1629% | 8,325.77 |
| ViT | 16,073.20 | 17,477.95 | 8.7397% | 8.0372% | 19,226.61 |

Streamed rows use two workers and batch 256. Resident data preload costs 1.6924 seconds for CNN and 1.6657 seconds for ViT; these are outside the steady-state rates. Peak PyTorch allocation is about 1.636/0.542 GiB for streamed CNN/ViT, or 3.992/2.898 GiB including resident data. These figures do not include all device/desktop reservations. The resident comparison is 5.0782%/19.6190% faster than the streamed baseline, and 2.8054%/10.0049% faster than the optimized streamed path. It is neither a theoretical upper bound nor evidence that one million images fit VRAM.

## Numerical, identity and provenance gates

The Windows receipt reports SHA256 verification of pilot image, label and source-dimension arrays and the source manifest before timing. All 51,200 resident raw uint8 images, labels and original cache-row identities match the streamed loader byte for byte, in the same visit order. Cache-row identity equality references the same SHA256-verified filename/label manifest.

For both models, streamed baseline versus optimized and optimized versus resident one-update differences are zero for the full model state (including buffers), optimizer tensor state and loss. BF16 versus FP32 gradient cosine is 0.99994659 for CNN and 0.99994373 for ViT. Relative loss differences are 0.00002592 and 0.00095177. The fresh canonical ViT native/rollout maximum logit error is finite at `4.470348358154297e-7`, below `2e-5`.

`b649412` closes the previously reported false-pass and report-provenance paths:

- Snapshots explicitly reject nonfinite model state, optimizer state and loss, and state-difference calculations reject nonfinite results.
- The CLI enforces at least three trials, 200 requested timed steps and five seconds; the actual confirmation requests and completes 400 steps. Requested trial count, requested steps, minimum duration, full CLI and configured workers are now recorded, and the scope derives from them.
- The benchmark records executable-source receipt at run start; that receipt reports a clean working tree and hashes 122 tracked source/configuration files.

Independent cross-platform source verification finds 121/122 raw hashes identical to both current Mac files and `b649412` Git blobs. The sole exception is `.gitattributes`: its recorded Windows hash exactly equals conversion of the identical Git text from LF to CRLF. No executable-source mismatch exists. The separate recomputation JSON records both hashes and this line-ending cause rather than incorrectly claiming raw byte equality for all 122 files.

The exact checkpoint execution policy actively sets and restores IEEE matmul, IEEE cuDNN convolution, `cudnn.benchmark=False` and MHA fastpath=False. Versioned full-frame checkpoints reject missing/mismatched execution policy. Earlier contract verification reports the policy restoration and nonfinite-update blocking regressions passed on Windows.

## Decision and limits

The optimized streamed candidate remains the supported production selection: batch 256, two workers, BF16 training, fused AdamW, CNN channels-last, combined finite checks, cached normalization and canonical exact/IEEE evaluation. The bounded confirmation supports numerical parity and a modest throughput improvement for this pilot. GPU residency remains benchmark-only.

**No quality-training GO yet.** The complete original-source/cache/split audit and sustained one-million-image cache throughput gate remain pending. The pilot fits system memory and reuses 51,200 identities; warm timing excludes setup and preload. This benchmark does not establish whole-job speed, convergence, accuracy gains, optimal hardware utilization or final trained-model explanation agreement. Final checkpoint/heatmap forward agreement remains a later trained-checkpoint gate. No slides were edited.

Machine-readable recomputation: `gpu-confirmation-independent-recomputation.json` in this task's `work/` directory.
