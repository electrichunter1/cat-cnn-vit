# CNN vs ViT: 100,808-image comparison

**DATA**

Both models use the exact same image files in each split:

| Split | Cats | Non-cats | Unique images |
| --- | ---: | ---: | ---: |
| Train | 49,808 | 51,000 | 100,808 |
| Validation | 350 | 66 | 416 |
| Test | 1,038 | 194 | 1,232 |

Training and testing use separate official splits. No test images train the models.
The training class counts are shown above; inverse-frequency loss weights account for the imbalance; validation and test preserve their original class proportions.
This run uses every usable downloaded training image. The full source collection is not completely downloaded.

**TRAIN**

Random initialization; 10 epochs; seed 42; 128 × 128 RGB images; batch size 20; AdamW, learning rate 0.0003, weight decay 0.0001.
Both use the same resize, normalization, flip/color augmentation, loss, and update budget.
The saved checkpoint is the epoch with the highest validation balanced accuracy; ties keep the earliest.
No hyperparameters or thresholds were chosen using test scores.

| Model | Parameters | Full-run image presentations | Full-run updates | Selected epoch | Train time | Validation time | Test time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CNN | 93,730 | 1,008,080 | 50410 | 2 | 1300.2 s | 122.4 s | 5.9 s |
| VIT | 900,482 | 1,008,080 | 50410 | 5 | 1756.8 s | 123.5 s | 5.5 s |

Times were measured locally on Apple MPS. They include loading images and computing metrics; they exclude initial dataset/model setup and checkpoint writes. They are practical elapsed times, not an isolated GPU speed benchmark. Repeated image presentations are not new unique images.

macOS sleep interrupted ViT training; these process timers do not equal uninterrupted wall-clock runtime.

**TEST RESULTS**

| Model | Accuracy | Balanced accuracy | Cat F1 | Macro F1 | ROC AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| CNN | 75.16% | 62.42% | 0.8461 | 0.6016 | 0.6845 |
| VIT | 72.97% | 56.72% | 0.8337 | 0.5557 | 0.6160 |
| Always predict cat | 84.25% | 50.00% | 0.9145 | 0.4573 | 0.5000 |

Accuracy is the fraction of images classified correctly. Balanced accuracy averages the recall for cats and non-cats equally. Cat F1 combines cat precision and recall; macro F1 averages the two classes' F1 scores. ROC AUC measures how well cat scores rank cats above non-cats: 0.5 is chance ranking, 1.0 is perfect ranking. The decision rule for accuracy/F1 is argmax over the two output scores (exact ties choose non-cat).

The always-cat row shows why high raw accuracy or cat F1 alone can be misleading on this test set.

**MISTAKES**

| Model | Non-cat → non-cat (TN) | Non-cat → cat (FP) | Cat → non-cat (FN) | Cat → cat (TP) |
| --- | ---: | ---: | ---: | ---: |
| CNN | 85 | 109 | 197 | 841 |
| VIT | 64 | 130 | 203 | 835 |

**WHAT THIS COMPARISON CAN TELL US**

This is one experiment with one seed, not a general ranking of CNNs and transformers. There are 100,808 unique training examples, and the ViT has about 9.6 times as many parameters. The same training recipe is a controlled starting point, but it may suit the architectures differently. The fixed test set permits comparisons across sizes but still has sampling uncertainty. Additional seeds and validation-based tuning would be needed before making stronger claims.

**USEFUL FILES / INFERENCE**

- Each run folder contains `best.pt` (selected model), `last.pt`, `config.json`, training/validation manifests, and `history.jsonl`.
- Each run's `test/` folder contains `metrics.json`, the exact `manifest.csv`, and `predictions.csv` with a score and label for every test image.
- `comparison.json` and `comparison.csv` retain unrounded results beside this report.
- Saved predictions were used to independently recompute metrics; image manifest hashes match between models for all three splits.

CNN checkpoint: `/Users/maxnguyen/Desktop/Bruh Moment/runs/cnn_all_100808_images_seed42_20261014/best.pt`

VIT checkpoint: `/Users/maxnguyen/Desktop/Bruh Moment/runs/vit_all_100808_images_seed42_20261014/best.pt`
