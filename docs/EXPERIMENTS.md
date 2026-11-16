# Find the code behind an experiment

[Start here](../START_HERE.md) · [Walkthrough](CODE_WALKTHROUGH.md) · [All code](CODE_INDEX.md)

There are several generations of experiments. A report's saved sources describe
that run more precisely than today's active modules. The same word, such as
"ViT" or "validation", can refer to different architectures or splits across
generations. Record the study folder with every result you use.

## Experiment map

| Study | Code to read | Results and protocol |
| --- | --- | --- |
| Completed nine-architecture, matched 300-epoch grid on Mac and Windows | [Shared worker](../experiments/equalized_300/worker.py), [model definitions](../experiments/equalized_300/models.py), [protocol](../experiments/equalized_300/protocol.json), [run ownership](../experiments/equalized_300/ownership.json) | [Combined results](../reports/equalized_300_20261115/analysis/README.md), [paper materials](../paper/README.md), [completion receipt](../reports/equalized_300_20261115/completion.json) |
| Original CNN / ViT: 100 photos | [Current shared trainer](../training/train.py) for the general loop; use saved run config for historical settings | [Comparison](../reports/cnn_vs_vit_100_images_20261007/comparison/comparison.md) |
| Original CNN / ViT: 1,000 then 10,000 photos | [Saved experiment driver](../reports/cnn_vs_vit_scaling_20261013/run_experiment.py) | [Report](../reports/cnn_vs_vit_scaling_20261013/REPORT.md) and [metrics CSV](../reports/cnn_vs_vit_scaling_20261013/scaling_results.csv) |
| Original CNN / ViT: 100,000 photos | [Driver](../reports/cnn_vs_vit_100000_20261013/run_experiment.py) and [frozen trainer](../reports/cnn_vs_vit_100000_20261013/source/training/train.py) | [Report](../reports/cnn_vs_vit_100000_20261013/REPORT.md) |
| Original CNN / ViT: all 100,808 available photos | [Driver](../reports/cnn_vs_vit_all_images_20261014/run_experiment.py) and [frozen trainer](../reports/cnn_vs_vit_all_images_20261014/source/training/train.py) | [Report](../reports/cnn_vs_vit_all_images_20261014/REPORT.md) |
| Saved-model architecture and explanations audit | [Audit](../evaluation/audit_saved_runs.py) and [explanations](../evaluation/interpret.py) | [Audit report](../reports/interpretability_20261028/REPORT.md) and [interpretation limits](../reports/interpretability_20261028/INTERPRETATION.md) |
| Provider-prepared ImageNet, 1k through 1m | [Scale trainer](../training/imagenet_scale.py), [prepared data](../data/imagenet128.py) | [Results](../reports/imagenet128_scale_20261028/RESULTS.md) and [protocol guide](IMAGENET_PROTOCOL.md) |
| Full-photo ImageNet and preprocessing controls | [Scale trainer](../training/imagenet_scale.py), [full-photo cache](../data/imagenet_fullframe.py), [paired matrix](../evaluation/build_paired_preprocessing_matrix.py) | [Results summary](../reports/fullframe_imagenet_20261028/final_slides/results-summary.md) and [preparation](../reports/fullframe_imagenet_20261028/PREPARATION.md) |
| Architecture / learning-rate subset search | [Shared experiment implementation](../reports/subset_architecture_hpo_20261029/experiment.py.txt) and [driver](../reports/subset_architecture_hpo_20261029/driver.py.txt) | [Search protocol](../reports/subset_architecture_hpo_20261029/search-protocol.json), [confirmed results](../reports/subset_architecture_hpo_20261029/confirmed-results.json), [HTML report](../reports/subset_architecture_hpo_20261029/results.html) |
| EfficientNet data scaling | [Preparation](../reports/efficientnet_data_scaling_20261029/prepare_scaling.py.txt), [runner](../reports/efficientnet_data_scaling_20261029/run_scaling.py.txt), [final analysis](../reports/efficientnet_data_scaling_20261029/analyze_scaling.final.py.txt) | [Protocol](../reports/efficientnet_data_scaling_20261029/protocol.json) and [results](../reports/efficientnet_data_scaling_20261029/results.json) |
| DeiT-Tiny / EfficientNet comparison | [Model factory](../reports/advanced_vit_comparison_20261029/model_factory.py.txt), [runner](../reports/advanced_vit_comparison_20261029/run_experiment.py.txt), [analysis](../reports/advanced_vit_comparison_20261029/analyze_comparison.py.txt) | [Protocol](../reports/advanced_vit_comparison_20261029/protocol.json) and [results](../reports/advanced_vit_comparison_20261029/results.json) |
| Historical twelve-run 300-epoch comparison | Follow the historical route below | [Report](../reports/long_horizon_vit_20261029/README.md), [protocol](../reports/long_horizon_vit_20261029/protocol.json), [results](../reports/long_horizon_vit_20261029/results.json) |

An HTML report/gallery can be downloaded or opened locally; GitHub displays its
source. Code and result snapshots stay in their original folders so their
recorded paths and byte hashes remain meaningful.

## Read the latest study

The completed matched study runs through `experiments/equalized_300/`.

1. Read [data.py](../experiments/equalized_300/data.py) for shared cached pixels,
   training folds, label definitions, and the GPU batch representation.
2. Read [models.py](../experiments/equalized_300/models.py) for the nine factories,
   then follow the imported baseline CNN and ViT classes.
3. Read [worker.py](../experiments/equalized_300/worker.py) for learning rates,
   augmentation, weighted loss, full epoch coverage, validation looks, and saved state.
4. Read [analyze.py](../experiments/equalized_300/analyze.py) for independent
   prediction checks, the within-seed window averages, bootstrap, and result plots.
5. Read [explain.py](../experiments/equalized_300/explain.py) for native checkpoint
   replay, signed masking, Grad-CAM, rollout, and numerical parity checks.
6. Read [paper_figures.py](../experiments/equalized_300/paper_figures.py) for the
   final gallery/checkpoint joins, common map scale, diagnostics, and contact sheets.

The [writing notes](../paper/RESULTS.md) connect these source paths to the
completed results, figures, and limitations.

## Read the historical two-model study

All links below point to `reports/long_horizon_vit_20261029/` unless noted.
The published report records two architectures, three nested sizes (5,000,
10,000, 19,994), two seeds (42, 123), and 300 epochs per run. Its main results
use a reused validation set; they are not fresh held-out test results.

1. [README](../reports/long_horizon_vit_20261029/README.md): question, results,
   figures, and limitations. [protocol.json](../reports/long_horizon_vit_20261029/protocol.json)
   supplies the frozen settings.
2. [common.py.txt](../reports/long_horizon_vit_20261029/common.py.txt): read
   `config`, `data_for`, `make_model`, `optimizer_for`, `learning_rate`,
   `augment`, and `weighted_soft_loss`. This connects architecture to recipe.
3. [prepare_study.py.txt](../reports/long_horizon_vit_20261029/prepare_study.py.txt):
   binds the study to its training subsets and prior source/data receipts.
4. [long_train.py.txt](../reports/long_horizon_vit_20261029/long_train.py.txt):
   read `train` for updates, scheduled evaluation, checkpoints, and resume state;
   `_evaluate` records predictions without learning from validation images.
5. [run_study.py.txt](../reports/long_horizon_vit_20261029/run_study.py.txt):
   coordinates diagnostics, the fixed run inventory, runtime budget, and GPU locks.
6. [analyze_long.py.txt](../reports/long_horizon_vit_20261029/analyze_long.py.txt):
   verifies saved measurements, builds milestone summaries and paired bootstrap
   intervals, and produces figures. Read `run`, `bootstrap_primary`, and `plot`.
7. [replay_selected.py.txt](../reports/long_horizon_vit_20261029/replay_selected.py.txt):
   verifies selected-checkpoint predictions through a separate numerical replay.
8. [final-status.json](../reports/long_horizon_vit_20261029/final-status.json) and
   [study-complete.json](../reports/long_horizon_vit_20261029/study-complete.json):
   completion metadata and published artifact hashes.

The dependency chain also reaches the earlier
[subset experiment](../reports/subset_architecture_hpo_20261029/experiment.py.txt),
which supplies shared data/runtime helpers. These snapshots were published from
Windows `work/` directories. The report explains which caches, predictions, and
checkpoints remain on Windows. They are readable on this Mac but do not form a
standalone runnable package simply by removing `.txt`.

## Keep the evidence attached to its claim

Use source/config to explain what ran, prediction arrays and metrics to explain
what it measured, and the report to understand scope. Separate selected-best
checkpoints from fixed epoch-window results. The latest study's primary tables
average three consecutive validation epochs at a milestone, then the two seeds;
that is neither an ensemble nor a best-checkpoint test score.

More data and longer training change optimizer-update counts. Later studies
also change models, recipes, resolution, and preprocessing. A difference between
two study reports does not isolate a single cause. Read the limitations before
turning a numerical comparison into a general statement about CNNs or ViTs.
