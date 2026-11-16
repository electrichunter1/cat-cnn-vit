# Four scratch models on the same million photos

The four runs used the same frozen one-million-photo training membership and batch order, 128×128 full-frame letterbox inputs, 39,070 updates over ten epochs, and earliest best balanced accuracy on the same internal validation set. Each selected checkpoint was scored on the same 50,000 official ImageNet validation rows.

| Model | Parameters | Selected epoch | Balanced accuracy | Cat recall | Non-cat recall | Cat precision | ROC AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| CatCNN | 93,730 | 7 | 78.89% | 79.60% | 78.17% | 1.80% | 0.8635 |
| CatViT | 900,482 | 9 | 69.81% | 71.60% | 68.02% | 1.11% | 0.7592 |
| EfficientNet-B0 | 4,010,110 | 5 | 78.24% | 60.00% | 96.47% | 7.87% | 0.9166 |
| DeiT-Tiny | 5,499,458 | 7 | 57.00% | 50.80% | 63.20% | 0.69% | 0.6197 |

Balanced accuracy averages cat recall and non-cat recall. The official set has 250 cat-primary rows and 49,750 other-primary rows. The labels describe ImageNet's primary class and do not verify absence of cats in other photographs.

This comparison uses one seed, one recipe, and one resolution. Models retain different parameter counts, native regularizers and compute costs. The earlier 224×224 subset studies used different memberships and recipes and evaluated on internal validation.
