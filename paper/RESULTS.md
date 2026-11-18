# Completed matched-study results

All 54 runs finished the selected grid of 5,000, 10,000, and 19,994 training
photos, 300 epochs, and seeds 42 and 123. The primary endpoint averages epochs
298, 299, and 300 within each seed, then averages the two seeds. All measurements
below use the reused 5,996-photo validation fold. The nine pipelines retain
their documented model-specific recipes and execution hardware.

## Primary table

| Model | 5,000 photos | 10,000 photos | 19,994 photos |
| --- | ---: | ---: | ---: |
| CNN-32 | 79.05% | 82.71% | 85.93% |
| CNN-64 | 78.91% | 80.79% | 84.54% |
| CNN-128 | 79.06% | 80.12% | 85.66% |
| Half-width ResNet-18 | 69.66% | 76.47% | 83.01% |
| ViT-128 | 63.18% | 65.78% | 69.70% |
| ViT-256 | 62.20% | 66.27% | 69.73% |
| Conv-stem ViT-128 | 67.10% | 72.45% | 77.24% |
| EfficientNet-B0 | 70.73% | 76.36% | 85.22% |
| DeiT-Tiny | 64.54% | 68.09% | 72.18% |

Values are balanced accuracy. The editable LaTeX table, all 135 size/window
summaries, all 270 individual-seed summaries, and the underlying verification
records accompany the analysis. [Analysis and table](../reports/equalized_300_20261115/analysis/README.md)

## Findings to explain in the paper

At 19,994 photos, CNN-32 has the highest primary point estimate, 85.93%.
CNN-128 reaches 85.66% and EfficientNet-B0 reaches 85.22%. The selected paired
photo-bootstrap comparisons below show the resolution of those differences.
At 5,000 photos, the three CNN widths lie within 0.16 percentage points of one
another. [Primary summaries](../reports/equalized_300_20261115/analysis/primary_windows.csv)

| Exploratory difference at 19,994 photos | Difference in percentage points | Conditional 95% photo interval |
| --- | ---: | ---: |
| CNN-32 minus CNN-128 | 0.27 | -0.29 to 0.82 |
| CNN-32 minus EfficientNet-B0 | 0.71 | -0.12 to 1.52 |
| Conv-stem ViT-128 minus ViT-128 | 7.54 | 6.51 to 8.57 |

These contrasts were selected after observing the results. Each interval uses
the same 2,000 paired seven-stratum photo resamples and conditions on the fixed
training draw and two trained seeds. The intervals are pointwise and carry no
multiple-comparison adjustment. The first two intervals include zero.
[Shared bootstrap draws](../reports/equalized_300_20261115/analysis/primary_bootstrap.npz)

Conv-stem ViT-128 has the highest primary point estimate among the transformer
pipelines, 77.24%. Plain ViT-128 and ViT-256 reach 69.70% and 69.73%. The stem
comparison also changes the learning-rate recipe, from 0.0001 to 0.001. Its
observed gap therefore combines those implementation choices.
[Methods and model settings](METHODS.md)

Increasing the training subset improves the terminal-window balanced accuracy
of all nine pipelines. For CNN-32, the change from 5,000 to 19,994 photos is
6.88 percentage points. At fixed 300 epochs, those sizes also change the update
budget from 23,700 to 93,900 updates and image presentations from 1.5 million to
5,998,200. Keep these quantities beside the data-scaling interpretation.
[Run inventory](../reports/equalized_300_20261115/analysis/run_inventory.csv)

Longer training gives different validation trajectories across the recorded
recipes. At 19,994 photos, ViT-128 moves from 71.76% in the window ending at
epoch 20 to 69.70% at epoch 300. ViT-256 moves from 72.23% to 69.73%, and
Conv-stem ViT-128 moves from 79.70% to 77.24%. CNN-32 moves from 74.61% to
85.93%. The separate selected-best checkpoint scores use this same validation
fold for checkpoint selection and measurement.
[Window trajectories](../reports/equalized_300_20261115/analysis/epoch_windows.png),
[checkpoint metrics](../reports/equalized_300_20261115/analysis/checkpoint_metrics.csv)

The largest-subset CNN-32 has 78.95% cat recall and 84.96% cat precision.
EfficientNet-B0 has 73.30% recall and 92.77% precision. This describes their
different operating points at the recorded argmax decision rule. The enriched
validation fold contains 1,997 cat-labeled photos out of 5,996, which belongs
beside any precision claim. [Complete metrics](../reports/equalized_300_20261115/analysis/primary_windows.csv)

The two-seed figure shows the actual training variability. At 10,000 photos,
CNN-128 spans 77.31% to 82.93%. At 19,994 photos, CNN-32 spans 85.91% to 85.95%.
These are the observed seed pairs for one nested training draw.
[Individual seeds](../reports/equalized_300_20261115/analysis/seed_sensitivity.png)

## Read the heatmaps with their measurements

The completed galleries cover both selected-best and epoch-300 checkpoints for
all 54 runs. That gives 108 checkpoint sets and 1,728 checkpoint/photo examples
on the same 16 frozen photos. Every set has signed patch occlusion and its
model-specific Grad-CAM or class-agnostic attention rollout. The full validation
replays cover 647,568 checkpoint/photo rows, with zero decision disagreements.
[Coverage](../reports/equalized_300_20261115/paper-figures/coverage.json),
[Windows gallery](../reports/equalized_300_20261115/windows-gallery/README.md),
[Mac gallery](../reports/equalized_300_20261115/mac-gallery/README.md)

The common nine-model figure fixes the dataset size, seed, checkpoint, prepared
photo, masking baseline, and map scale. Its first source-cat example visibly
depicts a tiger despite carrying source class 282. Retain that frozen selection
and describe the annotation issue. Across the complete gallery, 247 of 1,728
cat scores lie within 0.000001 of zero or one, and 22 occlusion arrays have
exactly zero range. Interpret faint or constant maps alongside the saved scores
and signed changes. Probability saturation can suppress probability-change
maps while margin-based Grad-CAM retains visible variation.
[Common figure](../reports/equalized_300_20261115/paper-figures/matched_occlusion.pdf),
[numerical diagnostics](../reports/equalized_300_20261115/paper-figures/occlusion_diagnostics.csv)

## Use these materials for revision

The November 17 draft incorporates the completed results, uncertainty intervals,
five final experiment-figure pages, and new discussion, limitations, and conclusion sections.
It was copied from the user's edited manuscript. Requested revisions add the
ReLU equation, CNN dimensions and pooling calculation, original Transformer
attention diagrams, and expanded ViT equations and encoder schematic. The draft
defines tokens and dropout, explains parameter training, then describes
the regularization techniques with their recorded model-specific settings.
It also adds the original dropout reference. Evaluation criteria now open Analysis,
with definitions and formulas for every recorded metric before the reported results.
The attention explanation follows a single token through the equations.
The numerical example and its following explanatory paragraph have been removed.
Repeated token, dropout, recipe, and result commentary
has been consolidated across the manuscript.
The embedding equation now explains learned position vectors, how they add spatial
information to patch content, and why each slot reuses its vector across images.
Figure 4 now places a separate linear-classifier box before the logits.
Equation 2 defines the attention-head output matrix O_r and its token rows.
The paragraph before Equation 3 explicitly describes concatenation followed by
the shared linear layer that mixes the heads' information for each token.
The text after Equation 3 defines MSA and distinguishes its token-feature output
from class probabilities obtained later from the classifier's logits.
Figure 7 labels the intermediate U_l state and both residual paths, and its
caption explains how the feedforward update turns U_l into T_l.
The variants section expands Half-width ResNet-18, EfficientNet-B0, Conv-stem
ViT-128, and DeiT-Tiny using the implemented dimensions and operations. Three
small figures reproduce residual, channel-gating, and stem diagrams from the
original papers, with source credits and differences from the study's code noted.
The native Overleaf source export matches all seventeen expected files.
The compiled 26-page PDF has zero reported
errors and warnings.
[Updated editable Overleaf draft](https://www.overleaf.com/project/6afbe5250d82ba4ce666864e),
[current source and verification records](model-variants-20261118/overleaf-verification.json)

The [Overleaf materials archive](matched-study-overleaf-materials.zip) contains
the LaTeX table, four vector PDF figures, captions, and reading notes. The
[figure captions](FIGURE_CAPTIONS.md) identify each averaging rule and map scale.
Use the primary table when revising the Abstract, Analysis, Discussion, and
Conclusion, and retain the reused-validation, recipe, and uncertainty details.
The [evidence guide](EVIDENCE.md) records the agent-assisted implementation and
verification work for your account of the project.
