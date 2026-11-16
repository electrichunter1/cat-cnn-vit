# Methods and experimental settings

## Question and experimental unit

The matched study asks how nine trained image-classification pipelines perform
as the number of distinct training photographs and the training duration vary.
Each run is one architecture, one training size, and one seed. There are
9 × 3 × 2 = 54 runs. All models start from random weights.

The nine architecture identifiers are `cnn32`, `cnn64`, `cnn128`,
`resnet18_half`, `vit128`, `vit256`, `convstem_vit128`, `efficientnet_b0`, and
`deit_tiny`. Twelve existing EfficientNet-B0 and DeiT-Tiny runs enter through
the reuse audit. The other 42 runs use the shared Mac/CUDA worker.

## Images and labels

The enriched subset comes from original full photographs with ImageNet
primary-class labels. Classes 281–285 define the five domestic-cat classes.
Dog primary classes are 151–268. The remaining primary classes form the other
negative group. An image's primary-class label supplies the binary target.
A photograph assigned another primary class can still contain a visible cat.

| Distinct training photos | Cat labels | Dog labels | Other labels |
| ---: | ---: | ---: | ---: |
| 5,000 | 1,000 | 2,000 | 2,000 |
| 10,000 | 2,000 | 4,000 | 4,000 |
| 19,994 | 3,997 | 7,997 | 8,000 |

The training subsets are nested. Every model uses the same subset for a given
size. The common tuning fold contains 5,996 images, comprising 1,997 cat,
1,999 dog, and 2,000 other labels. This fold was observed in earlier experiments.
The matched 300-epoch results therefore measure performance on reused validation.
The source receipts bind each photograph to its raw ID, primary-class label,
fold, and prepared pixels.

## Image preprocessing

Each full photograph is resized with aspect ratio preserved and bicubic
interpolation to fit a 224 × 224 canvas. Fixed mean-color letterboxing fills
the remaining canvas. RGB values are divided by 255 and normalized channelwise
using means (0.485, 0.456, 0.406) and standard deviations (0.229, 0.224, 0.225).
The same prepared uint8 cache is verified by SHA-256 on both machines.

For the seven new-worker architectures, training augmentation applies a
horizontal flip with probability 0.5 and brightness, contrast, and saturation
factors in [0.9, 1.1] in randomized order. A dedicated seeded CPU generator
produces these augmentation draws. Their execution takes place on the GPU.

The historical EfficientNet and DeiT recipes retain their original augmentation
and random-number streams. DeiT includes stronger photometric augmentation,
Mixup, label smoothing, stochastic depth, and its own weight-decay grouping.
Their precise settings are in the historical long-horizon protocol.

## Architecture settings

| Identifier | Parameters | Construction at 224 px |
| --- | ---: | --- |
| CNN-32 | 93,730 | Three 3 × 3 convolution/BatchNorm/ReLU/max-pool blocks, with channels 32, 64, 128, followed by global average pooling, dropout 0.1, and a two-logit head |
| CNN-64 | 371,778 | The same block structure with channels 64, 128, 256 |
| CNN-128 | 1,480,834 | The same block structure with channels 128, 256, 512 |
| Half-width ResNet-18 | 2,799,394 | A 32-channel 7 × 7 stride-2 stem and max pooling, then four two-block residual stages with widths 32, 64, 128, 256 |
| ViT-128 | 917,378 | Nonoverlapping 16 × 16 patches, width 128, four heads, four pre-norm encoder blocks, feedforward width 512, class token, learned positions, and a two-logit head |
| ViT-256 | 3,407,618 | The same four-block construction with width 256, eight heads, and feedforward width 1,024 |
| Conv-stem ViT-128 | 916,626 | Four 3 × 3 stride-2 convolution/BatchNorm/ReLU layers with channels 16, 32, 64, 128 before the ViT-128 encoder |
| EfficientNet-B0 | 4,010,110 | torchvision scratch B0 with its classifier replaced by a two-logit head |
| DeiT-Tiny | 5,524,802 | timm 1.0.30 `deit_tiny_patch16_224`, width 192, three heads, twelve blocks, stochastic depth 0.1, and a two-logit head |

The 16 × 16 patch size creates 14 × 14 = 196 image tokens. Appending the class
token gives a sequence of 197 vectors. Final parameter counts in the results
inventory are measured from the executed model definitions.

## Training and selection

Every run has a fixed 300-epoch schedule and batch size up to 64. Every training
ID is visited exactly once in each epoch. The final short batch is included.
The deterministic training-ID order is shared for matching size and seed.
Each run retains a digest of that order at every epoch.

| Training size | Updates per epoch | Total updates | Image presentations |
| ---: | ---: | ---: | ---: |
| 5,000 | 79 | 23,700 | 1,500,000 |
| 10,000 | 157 | 47,100 | 3,000,000 |
| 19,994 | 313 | 93,900 | 5,998,200 |

The seven new-worker architectures use AdamW with betas (0.9, 0.999), epsilon
10⁻⁸, weight decay 10⁻⁴, gradient norm clipping at 1, and a source-example-weighted
mean cross-entropy objective. For class c with N_c training examples out of N,
the class weight is N/(2N_c). The batch objective averages the weighted example
losses over the actual batch count. The learning rate warms up for two epochs from
0.1 times its peak, then follows a cosine schedule to 0.1 times the peak at the
fixed 300-epoch horizon. Peak rates were transferred from the earlier
validation-only architecture screen.

| Model | Peak learning rate for the new worker |
| --- | ---: |
| CNN-32 | 0.001 |
| CNN-64 | 0.0003 |
| CNN-128 | 0.0003 |
| Half-width ResNet-18 | 0.001 |
| ViT-128 | 0.0001 |
| ViT-256 | 0.0001 |
| Conv-stem ViT-128 | 0.001 |

The reused EfficientNet/DeiT recipes have their own frozen schedules and
regularization. The historical protocol is the source for those settings.
Learning-rate transfer from earlier validation work, differing recipes, and
different hardware are part of the comparison's scope.

Validation is evaluated at forty fixed epochs. The primary milestones are
20, 50, 100, 200, and 300. At each milestone, the metric is averaged over the
three consecutive validation looks ending at that milestone, first within
each seed and then equally across seeds 42 and 123. Each individual seed is
also reported. These averages combine scalar measurements of separate models.

The secondary selected-best checkpoint is the earliest checkpoint with maximum
balanced accuracy among the fixed looks. Decisions use the larger raw logit.
Exact ties choose the first output class, non-cat, as implemented by argmax.

## Metrics and uncertainty

With TP, TN, FP, and FN denoting confusion-matrix counts, cat recall is
TP/(TP+FN), non-cat recall is TN/(TN+FP), and balanced accuracy is their mean.
Precision is TP/(TP+FP). F1 combines precision and recall. The analysis also
records accuracy, macro F1, ROC AUC, and cross-entropy. Both fixed-window and
selected-checkpoint outputs retain their evaluation and selection scope.

The paper analysis recomputes the metrics from saved raw logits and source
labels. It uses 2,000 paired bootstrap resamples within seven source-label
strata, comprising the five cat primary classes, dogs, and other negatives.
One resample is shared across models, sizes, seeds, and milestones. The
resulting pointwise intervals condition on these two trained seeds and the
fixed training draw. Training-seed population uncertainty and simultaneous
inference require further experimental design.

The fixed summary windows were specified in the training protocol. The combined
analysis code and its bootstrap extension were prepared after training launch
and some partial outcomes. Record this timing when describing the analysis.

## Compute and explanations

Independent runs are allocated to an Apple MPS GPU and an RTX 5070 Ti CUDA GPU
using measured throughput. Both use BF16 for training and canonical FP32 for
evaluation. Host, library, precision, runtime, and checkpoint hashes accompany
each run. The entire train-plus-validation pixel cache resides as uint8 on the
GPU, with batch conversion and augmentation performed as needed.

Every run has explanations for its selected-best and epoch-300 checkpoints.
The 16 photos are selected deterministically from validation, stratified by
source label before inspecting new outcomes. Common occlusion replaces each
16 × 16 pixel patch with the fixed mean RGB, giving a 14 × 14 array of changes
in the cat score. Each change is the original cat score minus the masked score.
Positive values identify masks that lower the score, and negative values
identify masks that raise it.

Convolutional models also have cat-margin Grad-CAM, and supported transformer
models have class-agnostic attention rollout. These methods measure different
quantities. Captions must name the method, checkpoint, source label, model
decision, score, masking baseline, map scaling, and visible padding boundary.
The source label and map brightness alone establish no semantic interpretation.

Each checkpoint is replayed on all 5,996 validation photos. Explanation receipts
also compare the sampled logits with this replay and with the instrumented
forward pass, requiring zero decision disagreements and maximum absolute logit
error at most 0.00002. If evaluating a photo alone exceeds this tolerance while
preserving its decision, its Grad-CAM or rollout is computed within its original
validation batch. The receipt records the singleton error, batch size, and row.
The final figure diagnostics count these numerical batch-shape fallbacks.

## Sources

- [Frozen matched protocol](../experiments/equalized_300/protocol.json)
- [Executed model definitions](../experiments/equalized_300/models.py)
- [Training worker](../experiments/equalized_300/worker.py)
- [Shared pixels and preprocessing](../experiments/equalized_300/data.py)
- [Historical EfficientNet/DeiT recipe](../reports/long_horizon_vit_20261029/protocol.json)
- [Prediction analysis](../experiments/equalized_300/analyze.py)
- [Explanation implementation](../experiments/equalized_300/explain.py)
