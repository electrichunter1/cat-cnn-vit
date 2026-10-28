# Historical training and result facts verified

Scope: completed provider-cropped ImageNet128 models. Corrected full-frame quality results are not yet supplied by these artifacts.

Every displayed metric below was independently recomputed from all50,000prediction rows. Checkpoint hashes/epochs, full coverage, counts, successful updates and earliest-best-of-ten validation selection also match.

| Images | Cats | Model | Epochs | Updates | Selected epoch | Accuracy | Balanced acc. | Cat F1 | Macro F1 | AUC |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,000 | 5 | CNN | 125 | 500 | 13 | 61.96% | 65.96% | 0.0181 | 0.3911 | 0.7050 |
| 1,000 | 5 | ViT | 125 | 500 | 38 | 97.95% | 50.42% | 0.0116 | 0.5006 | 0.4700 |
| 10,000 | 50 | CNN | 13 | 520 | 12 | 74.88% | 67.08% | 0.0230 | 0.4394 | 0.7422 |
| 10,000 | 50 | ViT | 13 | 520 | 11 | 39.21% | 61.89% | 0.0138 | 0.2872 | 0.6597 |
| 100,000 | 500 | CNN | 10 | 3,910 | 3 | 77.03% | 75.13% | 0.0309 | 0.4503 | 0.8201 |
| 100,000 | 500 | ViT | 10 | 3,910 | 9 | 69.36% | 66.89% | 0.0206 | 0.4195 | 0.7408 |
| 1,000,000 | 5000 | CNN | 10 | 39,070 | 6 | 87.65% | 79.67% | 0.0548 | 0.4944 | 0.8721 |
| 1,000,000 | 5000 | ViT | 10 | 39,070 | 10 | 72.93% | 73.46% | 0.0266 | 0.4347 | 0.8080 |

## Million-image duration: keep timing scopes distinct

| Model | Sum of actual training epoch time | Full run including validation/saving/test |
|---|---:|---:|
| CNN | 1035.063s (17.25min) | 1061.694s (17.69min) |
| VIT | 604.331s (10.07min) | 634.883s (10.58min) |

## Safe slide statements
- All eight completed scaling runs used the Windows RTX5070Ti CUDA GPU, not the Mac.
- These numbers and heatmaps are historical results from provider-cropped128 inputs. They do not measure the corrected full-frame pipeline.
- Both models use the whole supplied input, but that fact does not recover borders discarded upstream.
- At1m, full-test balanced accuracy is79.67%CNN/73.46%ViT; balanced500-view values are79.6%/73.6%. Do not mix the two views.
- The million-image set contains5,000cats, not a million cats. Only5cats occur in the1k subset.
- Higher balanced accuracy/AUC does not fix rare-cat alerts: 1m natural precision is2.85%CNN/1.35%ViT at fixed argmax.
- One seed and larger update budgets confound pure data-quantity claims.
- New full-frame results must be labeled pending until corrected runs actually complete; do not promise an improvement.

## Earlier Open Images context
The original100,808-image models used49,808cats and51,000verified negatives, ten epochs, batch20, and AppleMPS. They are a distinct historical experiment, not one of the eight new Windows runs. Its old test had1,038cats/194negatives. Selected epochs: CNN2,ViT5. Balanced accuracy62.42%/56.72%.

Historical heatmaps: index129 is a correctly identified Persian cat (CNN88.8%,ViT65.9%softmax scores). Index2 is a dog falsely calledcat by both(CNN98.8%,ViT88.9%). Index1340 is a real cat missed by both(CNN0.185%,ViT5.68%). These are uncalibrated scores, not probability of correctness.

Raw exact numbers, metadata and artifact references: fact-audit.json.
