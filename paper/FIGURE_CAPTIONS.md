# Captions for the completed matched study

## Primary table

Balanced accuracy on the reused 5,996-photo validation fold for nine model
pipelines trained from scratch on nested subsets of 5,000, 10,000, and 19,994
photos. Each value averages epochs 298, 299, and 300 within a seed and then
averages seeds 42 and 123. Every run completes 300 epochs with full unique-image
coverage. Model-specific training recipes and hardware are recorded in the
methods. Values are percentages.
[LaTeX table](../reports/equalized_300_20261115/analysis/primary_table.tex)

## Validation performance over training

Validation balanced accuracy across the fixed three-look windows ending at
epochs 20, 50, 100, 200, and 300. Each point averages the three consecutive
epochs ending at the labeled milestone within each seed, then averages seeds
42 and 123. Panels share the vertical scale and show the three nested training
sizes. Lines connect the five recorded window means. The evaluation fold has
been reused during the project.
[Vector PDF](../reports/equalized_300_20261115/analysis/epoch_windows.pdf),
[PNG](../reports/equalized_300_20261115/analysis/epoch_windows.png)

## Data scaling and operating points

Balanced accuracy, cat recall, and cat precision at the epoch-300 window as a
function of distinct training photos. Points average epochs 298 to 300 within
each seed and then average the two seeds. The horizontal axis is logarithmic.
Training for 300 epochs at each size also increases the image-presentation and
optimizer-update budgets with the number of distinct photos. Cat precision is
measured at the fold's enriched cat prevalence of 1,997 out of 5,996 photos.
[Vector PDF](../reports/equalized_300_20261115/analysis/data_scaling.pdf),
[PNG](../reports/equalized_300_20261115/analysis/data_scaling.png)

## Observed training-seed variation

Individual-seed balanced accuracy over epochs 298, 299, and 300. Circles show
seed 42, crosses show seed 123, and horizontal segments connect the two observed
values for a pipeline. Panels use their own horizontal-axis ranges. Both seeds
use the same nested training draw and reused validation fold.
[Vector PDF](../reports/equalized_300_20261115/analysis/seed_sensitivity.pdf),
[PNG](../reports/equalized_300_20261115/analysis/seed_sensitivity.png)

## Matched signed occlusion

All nine pipelines at 19,994 training photos, seed 42, and epoch 300 on the first
source-cat, dog, and other example in the frozen 16-photo sample. The first row
shows the prepared inputs. Each map replaces one 16 by 16 pixel patch with the
fixed mean RGB and measures the original cat score minus the masked cat score.
Red indicates a decrease caused by masking, and blue indicates an increase.
The shared nonlinear color and opacity scale clips at plus or minus 0.25.
Cyan outlines the photograph within its 224 by 224 letterboxed input. The
source-cat example, raw ID 361077, carries class 282 and visibly depicts a tiger,
illustrating a source-label limitation. Cat scores are softmax model scores.
The full galleries add all 16 examples and the model-specific Grad-CAM or
class-agnostic attention-rollout panels, with those panels scaled per image.
[Vector PDF](../reports/equalized_300_20261115/paper-figures/matched_occlusion.pdf),
[PNG](../reports/equalized_300_20261115/paper-figures/matched_occlusion.png)
