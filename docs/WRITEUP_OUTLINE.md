# Your write-up outline

Use this as a planning sheet. Write the explanation in your own words after
following [the walkthrough](CODE_WALKTHROUGH.md). Find study-specific evidence
in [the experiment guide](EXPERIMENTS.md).

## 1. Research question

Which comparison are you explaining: original CNN versus ViT, dataset size,
full-photo preprocessing, or longer training with DeiT and EfficientNet?
State one main question and name the study folder.

Your notes:

## 2. Data and labels

Identify the image source, what defines a positive label, exact class counts,
training/validation/test boundaries, and how the training subset was selected.
Does a label describe any visible cat or the source's primary image class?
Explain missing-download handling and preprocessing: image size, aspect ratio,
padding/crop, interpolation, normalization, and training augmentation.

Evidence: study protocol, data receipt, manifests, and data/preprocessing source.

Your notes:

## 3. Models

For the original models, follow the tensor shapes in `cat_CNN.py` and
`cat_ViT.py`. Explain convolution/pooling versus patch embeddings/attention,
how each forms its image summary, and what its two output logits mean.
For DeiT or EfficientNet, use that study's model factory and report its actual
configuration. State whether weights start from scratch.

Your notes:

## 4. Learning and model selection

Explain one training batch: forward pass, loss, backward pass, optimizer update.
Record optimizer, batch size, learning rate/schedule, class weighting, epochs,
seeds, and any model-specific augmentation. Explain which data select a
checkpoint. For milestone studies, describe the fixed-window averaging rule
separately from selected-best results.

Evidence: saved config/protocol, trainer, history, and selection records.

Your notes:

## 5. Results

Choose a compact table. Record the split and checkpoint/window rule alongside
metrics. Explain balanced accuracy, class recall, and precision; include ordinary
accuracy or AUC where useful. Give training size and seed scope.

| Study / model | Training photos | Selection or window | Evaluation split | Metric and value | Source file |
| --- | ---: | --- | --- | --- | --- |
| | | | | | |

Describe what changed and its size. Distinguish an observed difference from a
causal explanation. If you include heatmaps, explain the method: Grad-CAM,
attention rollout, and occlusion answer different questions.

Your notes:

## 6. Limits and interpretation

Which settings differ between models or studies? Was validation reused? How
many seeds and training-subset draws were tested? Could class prevalence affect
precision? Were outputs calibrated? What do intervals condition on? State which
conclusions are supported and which would need another experiment.

Your notes:

## 7. Reproducibility and what you learned

Record the Git commit, study folder, protocol/config, source snapshot, metric
file, and figure paths. Describe a specific code path you now understand and a
focused next experiment that follows from the evidence.

Your notes:
