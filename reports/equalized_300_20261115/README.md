# Completed matched nine-model study

All 54 runs completed the selected 5,000 / 10,000 / 19,994-photo grid,
300 epochs, and seeds 42 and 123. Forty-two fresh runs were split between Mac
MPS and Windows CUDA, and twelve historical runs passed reuse verification.
All 108 selected-best/epoch-300 checkpoint sets have native prediction replay
and explanations on the same 16 photos.

## Read and revise

- [Completed numerical results and plots](analysis/README.md)
- [Writing notes and uncertainty](../../paper/RESULTS.md)
- [Figure captions](../../paper/FIGURE_CAPTIONS.md)
- [Overleaf materials archive](../../paper/matched-study-overleaf-materials.zip)
- [Methods, recipes, and model settings](../../paper/METHODS.md)
- [Code reading route](../../docs/EXPERIMENTS.md)

The primary endpoint averages epochs 298, 299, and 300 within each seed and then
the two seeds. At 19,994 photos, CNN-32 has the highest point estimate of 85.93%
balanced accuracy. CNN-128 reaches 85.66%, EfficientNet-B0 reaches 85.22%, and
Conv-stem ViT-128 reaches 77.24%. The paired photo intervals for CNN-32's gaps
from CNN-128 and EfficientNet-B0 include zero.

## Verified evidence

- [Combined completion receipt](completion.json)
- [Mac training audit](mac-fresh-run-audit.json), [Windows training audit](windows-fresh-run-audit.json), and [historical reuse audit](windows-reuse-audit.json)
- [Combined analysis](analysis/results.json) covering 16,200 epoch orders and 2,160 saved prediction sets
- [Independent Mac reproduction of the primary aggregation and bootstrap](paper-verification.json)
- [All 108 checkpoint bindings and figure coverage](paper-figures/coverage.json)
- [Final visual inspection](paper-figures/visual-review.json)
- [Windows gallery with 86 sets](windows-gallery/README.md) and [Mac gallery with 22 sets](mac-gallery/README.md)

The results use a reused validation fold, one nested training draw, and two fixed
seeds. Recipes and hardware differ across pipelines. The bootstrap extension
and selected paired contrasts are exploratory and condition on these trained
seeds. The frozen source-cat example 361077 visibly depicts a tiger, which is
recorded as an annotation limitation in the figure caption.
