# CNN and ViT: what changed and what the experiment found

The input bug was upstream: the old provider had already center-cropped photographs. The replacement shrinks the entire original photo to fit a128×128 canvas, preserving aspect ratio and filling the remaining bands with a fixed mean color. This retains the scene but reduces detail. The CNN scans all pixels; the ViT uses all64 tiles, not only a center16×16 crop.

All eight fresh experiments ran on the Windows RTX5070Ti. Original filenames, labels, exact-duplicate exclusions and frozen training/reserve IDs were checked. The same1k/10k/100k/1m pools contained5/50/500/5000 domestic-cat labels. One million images is not one million cats.

On identical full-photo test inputs, the million-photo CNN improved75.30→78.89% balanced accuracy (+3.59 percentage points); ViT fell70.66→69.81% (−0.85 points). Comparing each pipeline on its own native test view instead gives79.67→78.89% CNN and73.46→69.81% ViT. The correction therefore does not establish an overall accuracy win. Framing, interpolation/encoding and numerical policy also changed; one seed does not isolate causes.

## Corrected results, same50,000 test photos

| Images | Model | Accuracy | Balanced acc. | Cat F1 | Macro F1 | ROC AUC |
|---|---|---|---|---|---|---|
| 1,000 | CNN | 51.96% | 61.53% | 0.0146 | 0.3485 | 0.6616 |
| 1,000 | ViT | 91.51% | 51.16% | 0.0121 | 0.4839 | 0.5451 |
| 10,000 | CNN | 77.27% | 63.90% | 0.0217 | 0.4466 | 0.7009 |
| 10,000 | ViT | 43.04% | 59.04% | 0.0130 | 0.3064 | 0.6174 |
| 100,000 | CNN | 78.64% | 72.75% | 0.0303 | 0.4552 | 0.8025 |
| 100,000 | ViT | 66.25% | 61.15% | 0.0163 | 0.4063 | 0.6613 |
| 1,000,000 | CNN | 78.18% | 78.89% | 0.0352 | 0.4561 | 0.8635 |
| 1,000,000 | ViT | 68.04% | 69.81% | 0.0219 | 0.4155 | 0.7592 |

Balanced accuracy averages cat recall and non-cat recall. Accuracy alone is misleading: always predicting not cat achieves99.5% here. At1m, only1.80% of CNN cat flags and1.11% of ViT cat flags are correct because false alarms are common among49,750 negatives. Scores are uncalibrated.

The preselected dog and desk-cat failures remain wrong for both models. Grad-CAM can highlight an animal's head while the decision is wrong. Attention rollout is class-agnostic routing. For the missed-cat ViT, hiding a body tile increases the cat score29.96→40.33%; hiding a desk tile reduces it29.96→19.23%. The evidence mixes animal and context. Their errors are not explained simply by attention to padding: the two corrected ViT padding-routing shares are4.01% and2.89% versus25% canvas padding. These are illustrative diagnostics, not prevalence or causal localization measurements.

Independent agents checked source/preprocessing, all132 executable files, training/selection/optimizer/coverage logic, GPU timing, all8 saved prediction sets and actual CUDA replays, all8 paired control cells, and32 actual map arrays. Each50k CUDA replay checked196 finite FP32 raw-logit batches and reproduced decisions and scores exactly. Maps reproduce stored attention and native forwards within the original tolerance.

Million-photo jobs took17.00 minutes CNN and8.08 minutes ViT including validation/checkpoints/testing. Whole-job device GPU sample medians were97%/87%; measured utilization is not proof of theoretical maximum efficiency. All real training and explanation inference were on Windows.

The remaining scientific limitations are class imbalance, small from-scratch architectures, reduced object detail at128pixels, one seed and fixed recipe, exact-duplicate rather than near-duplicate control, possible incidental cats in negative-label scenes, artificial masking, and uncalibrated scores. More targeted cat data, higher resolution, pretrained weights or validation-selected threshold/recipe changes would need separately labeled experiments; those improvements are not claimed as completed here.

The original cropped runs and progress snapshot are preserved. Four generated README text files are normalized from WindowsCRLF to GitLF; their exactCRLF reconstructions match the Windows receipt. All scientific artifact hashes match directly. No Mac corpus byte rescan or Mac training is claimed.

Final native slides: https://docs.google.com/presentation/d/1L6F8CMW4DNY5-SGjTuzOV4TgDgSQIMFBxbt8cUQBQuY/edit
Repository: https://github.com/electrichunter1/cat-cnn-vit
