# CNN and ViT: what I found, fixed and am doing now

Six-slide progress snapshot for October 28, 2026. The earlier results deck and all trained artifacts remain preserved.

[Editable Google Slides](https://docs.google.com/presentation/d/17dpHi-atBDZiVRekTSvRSBHRz_kLTMxcTMxfWx6f1CU/edit) · [PDF](Progress-Update.pdf) · [Speaker notes](speaker-notes.md)

1. The provider had already cropped the image edges.
2. Whole-photo resizing and padding, and how CNN/ViT use the same pixels.
3. The eight previous models' full-test metrics in the original table format.
4. Historical scaling curves, training times and rare-cat effects.
5. Real previous-model heatmaps for a correct cat and an incorrectly labeled dog, with plain method explanations.
6. Actual GitHub Desktop screenshot, independent checks, measured GPU pilot and current work.

The table, curves and heatmaps describe completed provider-cropped ImageNet128 experiments. The full-frame inputs illustrate the correction; they are not new trained results. Corrected quality training had not started at this snapshot. Windows was downloading the pinned original photos before source/cache/membership checks and reruns at1k,10k,100k,1m. All real training uses the Windows RTX5070Ti CUDA GPU.

Validation: native slide count/order and all8rows read back; table recomputed independently from50kprediction CSVs; all6PDF pages visually inspected after one consolidated clipping repair. Narrative and tables remain editable, and all slides contain speaker notes. The PDF hash and metadata are in verification.json. Separate per-map visualization scales and mask artifacts limit heatmap interpretation. GPU speed pilot is not model-quality improvement or a theoretical maximum claim.
