# CNN and ViT: what are the models actually doing?

**Letting Claude Cook seminar update - Max Nguyen - October 28, 2026**

My project compares two separate cat-versus-non-cat classifiers: a small convolutional neural network (CNN) and a basic Vision Transformer (ViT). For this update, I used Codex agents to inspect the code, reproduce the saved results, and generate explanations of the checkpoints trained on 100,808 images. This is an audit of the October 14 models, not a new full training run.

The main finding is straightforward: **both models use the full image. Their weak performance is a learning/generalization problem, rather than a hidden crop of the middle 16 x 16 pixels.** The heatmaps show responses to object details and scene edges, including cases where those responses accompany the wrong class decision. They do not prove complete semantic understanding of cats.

## What was trained

| | CNN | ViT |
|---|---|---|
| Input | Full RGB image resized to 128 x 128 | The identical 128 x 128 full image |
| Representation | Three convolution/pooling blocks; final 128-channel, 16 x 16 spatial feature grid | 64 patches of 16 x 16 pixels, one learned class token, four transformer blocks |
| Decision | Global average pooling over all 256 spatial cells, then a linear classifier | Class token after attention across all 65 tokens |
| Trainable parameters | 93,730 | 900,482 |
| Initialization | Random weights | Random weights |
| Selected checkpoint | Epoch 2 | Epoch 5 |

There are two different meanings of "16 x 16." The ViT divides the input into an 8 x 8 grid of 16 x 16 pixel patches. Its class token is an extra learned vector, not a central image patch. The CNN's 16 x 16 output is a feature map covering the full input after three pooling operations. Neither is a center-only crop.

Both models trained for 10 epochs using seed 42, batch size 20, AdamW learning rate 0.0003, and weight decay 0.0001. Training applies horizontal flips and mild color jitter. Validation and test use deterministic whole-image resize and normalization. Resizing to a square can stretch the original aspect ratio. There are no cat bounding-box crops or pretrained weights.

| Split | Cats | Non-cats | Total |
|---|---:|---:|---:|
| Training | 49,808 | 51,000 | 100,808 |
| Validation | 350 | 66 | 416 |
| Test | 1,038 | 194 | 1,232 |

Ten epochs are 1,008,080 image presentations per model, not that many unique images. The downloaded training collection is a subset of 482,782 explicitly labeled source IDs, with possible availability/source bias.

## Did the code work?

The [architecture audit](architecture_audit.md) and [numeric evidence](architecture_audit.json) record nine passing architecture checks. Each trained model responded when each of the 64 input regions was individually perturbed. Changing the exterior while holding the middle 16 x 16 fixed changed the CNN logits by as much as 0.03889 and the ViT logits by 0.11055 on the fixed synthetic diagnostic input. The ViT patch convolution matched an explicit unfold-and-project implementation, and its token sequence had the expected 64 patches plus class token.

The real training loop produced finite gradients and updated 11 of 11 CNN parameter tensors and 56 of 56 ViT parameter tensors on a synthetic batch. Evaluation left parameters and BatchNorm buffers unchanged; checkpoint reload gave identical CPU outputs. The CNN's global pooling connects all 256 final spatial cells to its decision. These checks establish computational connectivity and the basic learning mechanics, not high recognition accuracy or a guarantee that every pixel matters for every image.

The audit also corrected a portability issue in historical absolute manifest paths and added frozen-manifest replay to evaluation. Saved manifests and their hashes remain unchanged. The original experiment records still describe the original Mac run. See [the architecture report](architecture_audit.md) for the separate portability checks and usage.

## The saved results reproduce exactly

Fresh Apple MPS inference on all 1,232 held-out test photos reproduced **every saved cat probability exactly** for both checkpoints, with no changed class predictions. Independent direct counting and pairwise AUC calculation also matched the saved metrics. The [evaluation audit](evaluation_audit.md) and [JSON](evaluation_audit.json) contain the exact values and hashes.

| Model | Accuracy | Balanced accuracy | Cat recall | Non-cat recall | Cat F1 | Macro F1 | ROC AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| CNN | 75.16% | 62.42% | 81.02% | 43.81% | 0.8461 | 0.6016 | 0.6845 |
| ViT | 72.97% | 56.72% | 80.44% | 32.99% | 0.8337 | 0.5557 | 0.6160 |
| Always cat | 84.25% | 50.00% | 100.00% | 0.00% | 0.9145 | 0.4573 | 0.5000 |

| Model | True non-cat, predicted non-cat | Non-cat called cat | Cat called non-cat | True cat, predicted cat |
|---|---:|---:|---:|---:|
| CNN | 85 | 109 | 197 | 841 |
| ViT | 64 | 130 | 203 | 835 |

The test set is 84.25% cats, so always guessing cat wins on raw accuracy while failing every non-cat. Balanced accuracy weights the two recalls equally; macro F1 also treats the classes equally. AUC measures ranking across thresholds. Both models have learned a signal, but neither is particularly strong at rejecting non-cats.

CNN's balanced-accuracy advantage is 5.70 percentage points. A 10,000-resample paired, stratified image bootstrap gives a 95% interval of +2.22 to +9.23 points. This interval conditions on the fixed checkpoints and observed collection. It does not cover training-seed variability, label errors, source bias, or repeated use of the same test set.

![Verified metrics and training curves](summary_metrics.png)

Training balanced accuracy rises from 67.89% to 73.25% for CNN and 62.25% to 69.06% for ViT. CNN validation balanced accuracy peaks at 60.80% in epoch 2 and ends at 59.80%; ViT peaks at 62.13% in epoch 5 and ends at 57.38%. Training metrics are measured while weights change and augmentation/dropout are active, whereas validation is deterministic evaluation on other images. The gap is not a pure overfitting estimate, but it shows that extra epochs under this recipe are not demonstrated to solve generalization.

## What the heatmaps mean

The [full 16-example gallery](gallery.html), [interpretation report](INTERPRETATION.md), [per-image scores](heatmap_examples.csv), and [numeric arrays and checks](interpretation_metrics.json) preserve all examples and method details. The illustrated examples were chosen deterministically to expose CNN/ViT true positives, true negatives, false positives, and false negatives. They are illustrations, not a representative prevalence sample.

Each row shows the full source photo, the exact resized input, CNN Grad-CAM, ViT attention rollout, and signed patch occlusion for each model. The cyan center square is only a reference; it does not restrict the model input.

- **CNN Grad-CAM:** positive spatial contributions to the cat-minus-non-cat logit margin. Negative evidence is suppressed, and the scale is normalized separately within each image. The method follows [Selvaraju et al., ICCV 2017](https://openaccess.thecvf.com/content_ICCV_2017/papers/Selvaraju_Grad-CAM_Visual_Explanations_ICCV_2017_paper.pdf).
- **ViT attention rollout:** routing from the class token through averaged attention heads and residual identity across all four layers. It is class agnostic and ignores signed token-feature transformations and MLP contributions. The explicit attention forward exactly reproduced the CPU model's logits across 46 analyzed images. The method follows [Abnar and Zuidema, ACL 2020](https://aclanthology.org/2020.acl-main.385/).
- **Patch occlusion:** replace one 16 x 16 patch by fixed mean RGB and measure original P(cat) minus masked P(cat). Red means removing the patch lowers the cat score; blue means removing it raises the score. This measures a response to a specific intervention, which can include artificial mask-boundary effects.

### A correct cat prediction can include background edges

![Cat beside a sink](heatmaps/01_00b6be538644be0b.png)

The light-colored cat beside a sink receives CNN P(cat)=0.789 and ViT P(cat)=0.819. CNN activation includes the head and the diagonal sink edge. Occlusion responses occur across the head, body, and edge. The behavior is spatially distributed; it does not isolate a semantic representation of "cat."

### Both models mistake a dog for a cat

![Dog at a window](heatmaps/05_014a106c70423f16.png)

For the brown-and-white dog facing a window, CNN P(cat)=0.832 and ViT P(cat)=0.691. CNN activation covers the dog's face/neck and window edges. Shared animal appearance and scene edges are plausible cues, but the panels do not establish the precise learned feature responsible for the error.

### Attractive-looking maps can accompany wrong decisions

![Flowers](heatmaps/03_0146ea9ba8c007b7.png)

For three white flowers among leaves, CNN P(cat)=0.366 is correct while ViT P(cat)=0.541 is wrong. Bright flower patches attract activation and routing. A visually plausible map does not validate the prediction.

![Cat on books](heatmaps/07_00567dcce4a5f7d9.png)

The gray cat on books is missed by both models: CNN P(cat)=0.413 and ViT P(cat)=0.445. CNN highlights ears and nearby body while ViT routing includes book text. Responding to part of a cat is insufficient for correct recognition.

### Visibility and negative evidence matter

![Cat in a carrier](heatmaps/08_01180d9b9f2237f6.png)

The cat behind a blue carrier grid receives CNN P(cat)=0.145 and ViT P(cat)=0.161. CNN highlights carrier edges. For ViT, masking several cat/grid patches raises P(cat), so those attended patches cannot simply be labeled positive cat evidence.

![Dark bird](heatmaps/09_09e617098f3a6a5b.png)

For the dark bird's eye and beak, both models correctly choose non-cat: CNN P(cat)=0.453 and ViT P(cat)=0.415. Facial details attract maps without being uniquely cat-specific.

### Are the maps more informative than arbitrary color patterns?

On a fixed random sample of 32 previously evaluated test images, balanced 16/16 by class, the top 16 of 64 patches were masked simultaneously and compared with five random masks of the same size. Values below are mean reductions in P(cat), in probability percentage points.

| Model and ranking | Top 25% deletion | Random 25% deletion | Additional drop |
|---|---:|---:|---:|
| CNN Grad-CAM | 39.87 | 30.00 | 9.87 |
| CNN single-patch occlusion | 40.35 | 30.00 | 10.35 |
| ViT attention rollout | 12.70 | 0.97 | 11.72 |
| ViT single-patch occlusion | 21.52 | 0.97 | 20.54 |

The rankings identify interventions with larger effects than random masks on this sample. However, CNN loses 30 points even with random deletion, showing substantial masking artifacts. Simultaneously deleting a quarter of an image is out of distribution, and individual-patch effects interact. This is limited intervention evidence, not a complete causal explanation.

A one-seed trained-versus-random-weight map check gave mean spatial correlation -0.037 for CNN Grad-CAM (30 finite comparisons; two random maps constant) and 0.199 for ViT rollout (32 comparisons). Maps change with weights, but this does not replace a full layerwise randomization study. No bounding-box/segmentation overlap or dataset-wide background-reliance frequency was measured.

## Why 100,000 images are not enough by themselves

The models are small and start from scratch; the ViT has roughly 9.6 times the CNN's parameter count but uses the same simple recipe. They receive low-resolution full scenes for ten epochs, with one seed and no architecture-specific tuning. The downloaded subset may differ in source or composition from held-out images. Only 66 validation negatives make checkpoint selection noisy: changing one negative prediction moves validation balanced accuracy by about 0.76 percentage points. These are constraints and plausible contributors, not a controlled causal attribution of the performance gap.

The current test set was reused across earlier training-size comparisons. Individual runs select checkpoints on validation, but future decisions informed by repeatedly inspecting these test results require a fresh final holdout. One experiment does not establish a general ranking of CNNs and ViTs.

## Next experiments

1. **Audit failure cases and labels.** Inspect a balanced set of errors, recording object size, occlusion, scene type, and source. Test background reliance rather than assuming it; do not relabel images merely to agree with a model.
2. **Add a pretrained baseline on the same image lists.** Compare frozen features with fine-tuning to test whether representation or optimization is the bottleneck before downloading many more photos.
3. **Improve validation and final evaluation.** Add validation negatives, choose thresholds and settings using validation only, repeat at least three seeds, and preserve a fresh final holdout.
4. **Test spatial preprocessing and independent recipes.** Compare aspect-ratio-preserving resize/crop or padding and higher resolution, particularly for small/occluded cats. Tune the scratch architectures separately, retaining this shared-recipe comparison as historical evidence.

## Evidence and reproducibility

Codex generated the audit scripts, tests, figures, and this synthesis. Existing model checkpoints and experiment histories were preserved. Both models' split manifests are byte-identical and match saved hashes; IDs are disjoint across splits; all frozen files are present. All 1,232 test photos were freshly decoded and rehashed against the historical audit. The full no-exact-duplicate result uses the saved October 14 audit of 102,456 byte hashes. Training photos were not all freshly decoded or rehashed during this audit, and near-duplicates or label correctness were not exhaustively checked.

```sh
python -m pip install -r requirements-analysis.txt
python -m evaluation.audit_saved_runs
python -m evaluation.interpret --out reports/interpretability_20261028
python -m unittest evaluation.test_architecture_audit evaluation.test_interpret -v
```

The private repository is [electrichunter1/cat-cnn-vit](https://github.com/electrichunter1/cat-cnn-vit). The scientific report omits machine setup completion claims; the cross-computer workflow and restoration instructions live in the repository's `docs/` directory.
