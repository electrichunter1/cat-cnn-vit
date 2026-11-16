# Read the code and plan your write-up

This project studies **cat versus not-cat image classification**. It began with
two small models written in PyTorch and later added larger experiments with
EfficientNet-B0 and DeiT-Tiny. These are separate classifiers, each returning two
scores for one photograph.

## Open the project

Open [cat-cnn-vit.code-workspace](cat-cnn-vit.code-workspace) in VS Code. The
Explorer groups the existing code into `data`, `models`, `training`, `evaluation`,
`inference`, and `scripts`. It hides local image caches and Python environment
files. The `reports` folder contains results and the source snapshots used for
historical experiments. Files ending in `.py.txt` display with Python syntax.

The workspace uses the project-local `.venv`. Use **Terminal → Run Task** to
view command-line options or run the existing metric and model checks.

## Follow one image through the original pipeline

| Read in this order | What to find |
| --- | --- |
| 1. [Project map](docs/PROJECT_MAP.md) | How data, training, validation, test, and prediction connect |
| 2. [Data loader](data/cat_data.py) | `build_dataset`, `CatDataset.__getitem__`, and `build_transform` |
| 3. [Full-photo resize](data/full_frame.py) | How a rectangular photo fits into a square without cropping |
| 4. [CNN](models/cat_CNN.py) | Layers in `__init__`; image computation in `forward` |
| 5. [ViT](models/cat_ViT.py) | Patch embeddings, class token, positions, and attention blocks |
| 6. [Trainer](training/train.py) | Start at `main`, then follow `run_epoch`: scores → loss → gradients → weights |
| 7. [Evaluation](evaluation/evaluate.py) | Reload selected weights and score a labeled split |
| 8. [Prediction](inference/predict.py) | Reload weights and classify one new photo |

The [current walkthrough](docs/CODE_WALKTHROUGH.md) explains these files and the
tensor shapes in plain language. The [complete code index](docs/CODE_INDEX.md)
links every versioned Python file and saved Python source snapshot, including
tests, dataset tools, experiment drivers, and presentation builders.

## Choose which experiment your write-up describes

The [equalized nine-architecture study](experiments/equalized_300/README.md) is
currently training on both Mac and Windows. It uses the same three dataset sizes,
two seeds, 300 epochs, and shared heatmap examples. Its whole-study results are
pending; do not treat the frozen plan or partial gallery as final coverage.

| Question | Start here |
| --- | --- |
| What happened with 1,000 and 10,000 training photos? | [Original size comparison](reports/cnn_vs_vit_scaling_20261013/REPORT.md) |
| What happened with all available Open Images training photos? | [100,808-photo comparison](reports/cnn_vs_vit_all_images_20261014/REPORT.md) |
| How did full-photo preprocessing change the later ImageNet experiments? | [Full-photo results and controls](reports/fullframe_imagenet_20261028/final_slides/results-summary.md) |
| What happened in the latest 300-epoch study? | [DeiT-Tiny / EfficientNet-B0 report](reports/long_horizon_vit_20261029/README.md) |

Use the [experiment guide](docs/EXPERIMENTS.md) to find each study's code, protocol,
and results. The original `CatViT` is a different architecture from the later
DeiT-Tiny. Image sources, preprocessing, training recipes, and evaluation splits
also differ across studies; keep those details attached to their own results.

## Start writing

The [seminar paper materials](paper/README.md) bring together the current
manuscript snapshot, course requirements, model and training settings, and
evidence guide. The complete matched-study tables and figures are being
prepared as the two GPU queues finish.

Use [the write-up outline](docs/WRITEUP_OUTLINE.md) for questions to answer and
places to record your own explanation. Anchor claims in a study's protocol,
result files, and saved source version. Understanding the small pipeline first
makes the later experiment code much easier to read.

The Mac checkout is `/Users/maxnguyen/Developer/cat-cnn-vit`. The GitHub repository
is [electrichunter1/cat-cnn-vit](https://github.com/electrichunter1/cat-cnn-vit).
Raw image caches and the later Windows model checkpoints have separate storage;
see [data restoration](docs/DATA_RESTORE.md) and the relevant study report.
