# Matched nine-model results

All values below use the reused 5,996-photo validation fold.

Each primary value averages epochs 298, 299, and 300 within each seed and then averages seeds 42 and 123.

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

![Epoch windows](epoch_windows.png)

![Data scaling](data_scaling.png)

![Individual seeds](seed_sensitivity.png)

## Reading these results

The CSV supplement gives every seed, metric, and milestone. The full JSON also records each selected-best checkpoint and the exact epoch-300 score.

Photo-bootstrap intervals use 2,000 shared resamples within five cat primary classes, one dog stratum, and one other-negative stratum. They condition on the two trained seeds and the fixed training draw. The implementation was prepared after launch and partial outcomes.

The comparison uses one reused validation fold. Recipes and hardware differ across some architectures. Distinct training photos, image presentations, optimizer updates, parameters, and runtime are reported separately in run_inventory.csv. These observations describe the tested pipelines.

A high selected-best score uses the same validation fold for selection and measurement. The fixed-window table supplies the primary endpoint requested in the protocol.
