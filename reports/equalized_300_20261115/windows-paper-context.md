# Windows evidence for the cat classifier paper

The Overleaf draft is titled *CNNs and Vision Transformers for Domestic Cat Classification with Limited Training Data*. The November 16 Windows source snapshot has the literature review, data, analysis, and references. Abstract, Introduction, Discussion, and Limitations still have placeholders. The draft needs a Conclusion and a final replacement for the incomplete 19,994-photo column.

## Paper requirements

- The November 4 Canvas guidance, recovered in the paper chat and saved in its research notes, gives the usual order: title, abstract, introduction, data and methods, results, discussion, and conclusion. The stated dates are November 15 for the rough draft, November 18 for presentations, and December 2 for the final. The course asks the writer to document what agents were asked to do, what they produced, and how their work was evaluated.
- The literature review is the priority. Start with an intuitive account, work through a small numerical example, and then give the formula. Use symbolic dimensions for the general mathematics and put the experimental dimensions in Methods. The draft already explains normalization, bias, filtering and pooling, loss and parameter updates, tokenization and attention, and the interpretation of heatmaps. Retain the worked diagrams and use primary papers for claims about what each architecture makes easier to learn.
- The scientific contribution is the matched comparison of these training pipelines. Use model, recipe, data, and update counts when explaining differences. Treat architectural explanations as hypotheses unless supported by the relevant controlled test. Record hardware, seeds, preprocessing, source membership, checkpoint selection, and training recipe in Methods.

## Evidence to cite

| Paper section | Outcome and scope | Source |
| --- | --- | --- |
| Historical data scaling | Small CNN and small ViT at 1,000, 10,000, 100,000, and 1,000,000 unique photos. 128 px whole-photo letterbox. Selected checkpoints scored on the same 50,000 official ImageNet rows. | [Protocol](../fullframe_imagenet_20261028/approved-protocol.json), [results table](../fullframe_imagenet_20261028/plain-results-for-slides.json), [eight-run verification](../fullframe_imagenet_20261028/eight-run-verification.json), [all-row replay](../fullframe_imagenet_20261028/all-row-cuda-replay.json) |
| Four models at one million | CatCNN, CatViT, EfficientNet-B0, and DeiT-Tiny share the 128 px input, frozen training photos and order, seed 42, ten epochs, and 39,070 updates. The same official 50,000-image evaluation cohort applies. | Verified Windows source is local in the sibling worktree cat-cnn-vit-deit-million-20261111 at reports/deit_tiny_fullframe_million_20261111/README.md and verified-results.json. The receipt SHA-256 is 966bcf4d8b8008dc85d56bfe9bcc8e5dc5a1afc1916b93a6701d127d590ca902. The queue's completion receipt matches it. The draft's reference to commit 45e2888 is a local protocol reference that has not been verified on origin/main. |
| Enriched subsets and longer schedules | Nine models at 5,000, 10,000, and 19,994 nested training photos at 224 px. Batches of up to 64, 300 epochs, seeds 42 and 123, and 40 fixed validation looks. Twelve EfficientNet-B0/DeiT-Tiny runs are reused. | [Protocol](../../experiments/equalized_300/protocol.json), [assignments and precision](../../experiments/equalized_300/ownership.json), [worker](../../experiments/equalized_300/worker.py), [historical recipe](../long_horizon_vit_20261029/protocol.json), [verified reuse](windows-reuse-audit.json) |
| Split and labels | The study uses five ImageNet domestic-cat primary classes. In the enriched study, the same 5,996-photo tuning fold is used for all rows. It has 1,997 cat, 1,999 dog, and 2,000 other primary labels. Earlier Open Images and confirmation experiments have their own labels or evaluation protocols. | [Shared cache receipt](portable-cache.json), [historical ImageNet data and review](../subset_architecture_hpo_20261029/data-ready.json), [separate confirmation results](../subset_architecture_hpo_20261029/confirmed-results.json) |
| Explanation figures | Use the identical 16 source-labeled photos with padding visible. Common maps use signed 16-by-16-pixel patch occlusion. Model-specific maps use cat-margin Grad-CAM or class-agnostic attention rollout. Use the recorded checkpoint kind, model score, and label in captions. | [Frozen sample](explanation-sample.json), [explanation code](../../experiments/equalized_300/explain.py), [86 verified Windows checkpoint sets](windows-gallery/README.md) |

For the enriched study, make the primary table from epochs 298 to 300. Average the three measurements within each seed, then weight both seeds equally. Preserve the individual seeds in the supplement. Use the corresponding three-look windows ending at epochs 20, 50, 100, and 200 for learning curves. Selected-best results answer a separate checkpoint-selection question. That selection uses the earliest maximum balanced accuracy on the same tuning fold. The reused fold, two fixed seeds, differences in family recipes, and the difference between image presentations and distinct photos limit the conclusions. Balanced accuracy averages cat and non-cat recall. A raw cat score is not a calibrated probability.

## Remaining paper inputs

Both queues have completed. The [combined analysis](analysis/README.md) verifies
all 54 runs, 16,200 epoch orders, and 2,160 saved prediction sets. Windows and Mac
published 86 and 22 checkpoint explanation sets on the same 16 photos. The
[paper materials](../../paper/README.md) supply the completed table, figures,
captions, methods, and uncertainty notes for revising the provisional draft.
