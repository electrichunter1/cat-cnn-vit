# Evidence and claim guide

## Which results belong together

| Study | Data and input | Evaluation and main use |
| --- | --- | --- |
| Original Open Images pilots | Human-verified cat-presence labels, original 128 px pipeline, changing downloaded training counts | Historical project development and small-model code examples |
| Full-photo ImageNet scaling | Frozen 1,000 / 10,000 / 100,000 / 1,000,000-photo samples, 128 px full-photo inputs, seed 42, ten epochs with a 500-update minimum that extends the two smallest runs to 125 and 13 epochs | Small CNN/ViT scaling on the shared 50,000-image official evaluation cohort |
| Four-model million-photo comparison | The same 128 px million-photo source membership and batch order for CatCNN, CatViT, EfficientNet-B0, and DeiT-Tiny | [Verified 50,000-photo results](../reports/deit_tiny_fullframe_million_20261111/README.md) and [publication verification](../reports/deit_tiny_fullframe_million_20261111/publication-verification.json) |
| Architecture screen and confirmation | Enriched subset, its frozen validation/confirmation protocol, historical model/LR choices | Historical selection evidence, with its own confirmation result |
| Equalized nine-model study | 5,000 / 10,000 / 19,994 nested photos, 224 px, 300 epochs, seeds 42/123 | Primary matched training-window comparison on the reused 5,996-image validation fold |

The final paper can tell the story across these experiments while retaining
the data definition, input, schedule, model selection, and evaluation cohort
beside each numerical claim.

## Claims supported by the matched study

The completed study shows observed differences among the nine tested
pipelines, their individual-seed results, and how fixed-window metrics change
with training size and training duration. Its order digests establish that
corresponding runs visited identical training IDs. Its replay receipts establish
that the saved checkpoints reproduce the recorded predictions within
the stated numerical tolerances.

A source-bound heatmap can show how a particular method responds on the
specified prepared image and checkpoint. Signed occlusion gives a direct
measurement under its particular masking operation. The map's interpretation
depends on that operation and its baseline.

## Limits to include with the findings

- Model-specific learning rates, recipes, regularization, architecture, parameter
  counts, FLOPs, and sometimes execution hardware differ. The empirical unit is
  the tested training pipeline.
- The training subsets are one nested draw with two fixed seeds. Seed pairs
  describe the measured training variability in this experiment.
- The tuning fold has been reused across searches and comparisons. Its results
  need that evaluation label throughout the paper.
- Forty validation looks contribute to selected-best checkpoint selection.
  The same fold supplies that selection and its reported score.
- Equal epochs give larger training subsets more updates and image
  presentations. The run inventory records these quantities separately.
- Primary-class cat labels and visible cat presence are different annotation
  targets. Some photos can contain another visible animal or multiple objects.
  The frozen example with raw ID 361077 has source class 282 and visibly depicts
  a tiger. This supplies a concrete source-label issue for the figure caption.
- Letterboxing changes scale and introduces padding. Map displays retain the
  photo boundaries so those regions can be inspected.
- Softmax cat scores have no measured calibration guarantee in this study.
- Photo-bootstrap intervals condition on the trained models. Their pointwise
  coverage does not account for the full set of comparisons or seed sampling.
- The later analysis implementation was written after launch and some partial
  outcomes. The original protocol fixes the grid and summary-window rule.

## Agent work and verification records

The user requested the image datasets, baseline CNN and ViT implementations,
larger-data comparisons, code organization, matched data/epochs/seeds, matched
heatmaps, and use of both computers. The chat histories named **Build CNN and
basic ViT**, **Inspect CNN-ViT and GitHub setup**, **Find last cat training chat**,
**Cat-ViT — DeiT-Tiny vs EfficientNet-B0**, and **Train on 1,000 and 10,000 samples**
record that development.

The agents implemented data preparation, training, checkpoint selection,
prediction replay, numerical audits, maps, figures, and draft explanations.
The concrete evaluation evidence includes frozen protocols, source/cache hashes,
per-epoch image-order records, saved logits, independently recomputed metrics,
checkpoint replay, and figure inspection. The historical full-photo correction
records a specific failure involving a provider-prepared center crop and the
subsequent full-photo preparation and controlled comparisons.

In the paper, describe which explanations and code paths you personally worked
through and which observations you checked. The chat and audit records identify
the agents' work. Your account of your own understanding and judgment comes
from your actual review.

## Evidence locations

- [Experiment map](../docs/EXPERIMENTS.md)
- [Full-photo historical results](../reports/fullframe_imagenet_20261028/final_slides/results-summary.md)
- [Historical 300-epoch report](../reports/long_horizon_vit_20261029/README.md)
- [New matched-study directory](../reports/equalized_300_20261115)
- [Completed numerical findings](RESULTS.md)
- [Final completion receipt](../reports/equalized_300_20261115/completion.json)
- [Reuse audit](../reports/equalized_300_20261115/windows-reuse-audit.json)
- [Shared explanation sample](../reports/equalized_300_20261115/explanation-sample.json)
- [Windows paper context](../reports/equalized_300_20261115/windows-paper-context.md)
