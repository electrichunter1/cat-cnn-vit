# Measured Windows CUDA results — October 28, 2026

All eight runs trained from scratch on BuzzPC, Windows, NVIDIA GeForce RTX 5070 Ti, PyTorch 2.14.1+cu132. Actual input, model, gradients and optimizer tensor state were asserted CUDA. Training used BF16; checkpoint selection and test inference used FP32 IEEE. Full training queue exited successfully. Checkpoints, original 50,000-row prediction files, full histories and device telemetry are retained under `runs/imagenet128_scale_20261028`.

## Four training sizes

Balanced accuracy on the frozen 500-image test view (all 250 domestic-cat rows and 250 seeded negative rows). The same identities and per-epoch training order were used for CNN and ViT at each N. Unique image count differs from repeated presentations.

| Unique N | Unique training cats | CNN | ViT | Actual updates per architecture |
| ---: | ---: | ---: | ---: | ---: |
| 1,000 | 5 | 67.4% | 50.4% | 500 |
| 10,000 | 50 | 68.8% | 59.2% | 520 |
| 100,000 | 500 | 74.4% | 67.2% | 3,910 |
| 1,000,000 | 5,000 | 79.6% | 73.6% | 39,070 |

Small-set budgets were 125/13 epochs for 1k/10k; larger sets used 10 epochs. All received ten predeclared validation selection opportunities. Each full epoch visited every selected unique image exactly once. No test scores selected checkpoints or changed settings. The run compares these finite budgets; it does not establish convergence or a pure data scaling law.

On all 50,000 official labeled validation rows, the 1m CNN achieved 79.6663% balanced accuracy and AUC 0.872146; ViT achieved 73.4643% and AUC 0.808049. The natural test has 250 cats and 49,750 class negatives. Plain accuracy and precision are strongly prevalence-dependent. The frozen balanced view reuses the same cats and is not an independent replication.

## Fixed-model cross-domain checks

Both columns use CUDA FP32 inference with fixed raw-logit argmax decisions, without fitting or threshold tuning. The old frozen test has 1,232 images: 1,038 cats and 194 verified negatives. The new official test has all 50,000 rows. These columns are different test populations.

| Model | Training source | Old frozen test BA | New official test BA |
| --- | --- | ---: | ---: |
| CNN | old_openimages | 62.42% | 66.84% |
| CNN | imagenet_1m | 62.91% | 79.67% |
| VIT | old_openimages | 56.72% | 68.51% |
| VIT | imagenet_1m | 57.18% | 73.46% |

The 1m models improve on the new source but remain near the old models on the old test. This does not support a claim that more images alone solved the old weakness. Source labels, composition, cropping, class proportions, augmentation, loss and training budgets differ. The old models already had low negative recall on their old test, consistent with false positives being a major weakness there. Source shift and the illustrative failure cases motivate further testing; they do not establish one causal explanation.

## Actual explanations

`explanations_1m/slide_case1.png`: cache index 2, source class 230, a dog; CNN and ViT both falsely predict cat. `slide_case2.png`: index 1340, source class 281, a cat in clutter; both miss it. Eight matched examples cover available true/false positive/negative categories in ascending index order, then fill remaining slots. These are deliberate illustrations, not prevalence estimates.

Each five-panel figure shows the supplied 128×128 input, CNN Grad-CAM of cat-minus-noncat margin, class-agnostic ViT attention rollout, CNN signed 16×16 patch occlusion, and ViT signed occlusion. Grad-CAM clips negative evidence; rollout does not attribute cat evidence. Signed occlusion measures original minus masked P(cat), with mean RGB masking and a shared symmetric scale within each row. Masks can create artifacts. These are uncalibrated model scores, not proof of semantic or object-level causal recognition. Source images were already center-square cropped and reduced by the provider; no uncropped original is shown.

All eight figure inputs match cache pixels and recorded SHA256 values. Saved versus live raw decisions agree for both models. The maximum instrumented-versus-native ViT logit error is 8.344650269e-07, below the unchanged 2e-5 limit. The initial CPU/exact-GELU reconstruction exceeded tolerance on index 129. An explicit tanh GELU reconstruction on CUDA matches this build's untouched fused CUDA forward; this changes only instrumentation. `explanation-kernel-audit.json` retains native CUDA, CPU, unfused and reconstructed measurements. No training, checkpoint, original test prediction or tolerance changed. Final figures and all cross-domain inference used CUDA.

## Data and verification receipts

The pinned public mirror supplied 1,281,167 decoded training rows and 50,000 labeled validation rows. All downloaded source checksums, every decoded image and canonical pixel hashes were checked. After exact duplicate/conflicting-label/cross-test exclusions, 1,274,411 unique training candidates remained. Balanced validation was reserved before selecting nested N. The full source corpus stays local and ignored; only eight small illustrative inputs embedded in explanation artifacts are retained here.

`approved-protocol.json` and `frozen-indices.npz` retain the recipe and exact membership used before test evaluation. `windows-prediction-verification.json` independently recomputes all eight results and verifies full coverage, actual updates, ten selection looks, earliest-tie selection, checkpoint reload/hash and paired training order. `cross-domain-verification.json` recomputes all eight domain/model cells and checks actual heatmap inputs. `cross-domain-raw-decision-verification.json` confirms a fresh raw-logit replay produces byte-identical 50,000-row old-model cross-domain predictions for both models.

The restored original 102,456 JPGs all match their frozen SHA256 audit. Seventy-five protected historical checkpoint/manifest files remain unchanged. See `reports/interpretability_20261028/windows-restore-verification.json`.

Windows final suite: 63 tests, 61 passed, 2 symlink skips under existing account permissions. This includes actual CUDA optimizer/pipeline and explanation equivalence checks. The two skips are not missing CUDA tests. Existing historical setup receipts remain historical.

Recompute saved-result audits with:

```powershell
.\.venv\Scripts\python.exe -m evaluation.verify_imagenet_scale_results
.\.venv\Scripts\python.exe -m evaluation.verify_cross_domain_results
.\.venv\Scripts\python.exe -m unittest discover -s evaluation -p 'test_*.py' -v
```

For a new explanation output folder, use `python -m evaluation.imagenet_explain` with the 1m best checkpoints, cached validation inputs/labels, original test prediction CSVs, `--explanation-device cuda --rollout-gelu-approximation tanh --examples 8 --batch-size 256 --threads 4`, and both old checkpoints as the optional cross-domain inputs. Existing output folders are rejected.

Single seed, very small scratch models, unequal compute/exposure budgets, exact-duplicate-only leakage checking, original test duplicate correlation, and post-hoc reused test inspection remain limitations. Future model or threshold tuning requires an independent final holdout. The final seminar update contains exactly three rendered and visually reviewed slides: https://docs.google.com/presentation/d/1L6F8CMW4DNY5-SGjTuzOV4TgDgSQIMFBxbt8cUQBQuY/edit . The matching export is [Seminar-Three-Slides.pdf](Seminar-Three-Slides.pdf). It explains image resizing/CNN/ViT, real Grad-CAM/attention/occlusion maps in plain language, and repeats the prior seven-column results-table format with all eight new runs. [Independent metric audit](independent-results-audit.md), [runtime audit](architecture-runtime-review.md), [speaker notes](speaker-notes.md) and [slide verification](slides-verification.json) retain the supporting detail.
