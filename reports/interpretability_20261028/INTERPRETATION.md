# What the saved CNN and ViT actually respond to

These are explanations of the **October 14 checkpoints trained on 100,808 images**, not a new training run. The same full photograph is resized to 128×128 for both models. The cyan square in each figure marks the middle 16×16 pixels only as a reference. The ViT uses **all 64 non-overlapping 16×16 patches**; none of these figures is produced from a center crop.

[Open the 16-example gallery](gallery.html) · [Selected-image scores](heatmap_examples.csv) · [Numeric evidence and method limits](interpretation_metrics.json) · [Deletion checks](heatmap_deletion.csv)

## Reading each panel

Each row shows the full source photograph, the actual resized input, CNN Grad-CAM, ViT attention rollout, and class-specific patch occlusion for both models.

**CNN Grad-CAM** measures positive spatial contributions to the **cat minus non-cat logit margin**, using gradients at the final 16×16 feature grid. Yellow is a high relative positive activation. It suppresses negative evidence, and its scale is normalized separately per image. The CNN's global-average-pooling and linear head make this last feature grid a natural location to inspect, but highlighting fur or a face does not establish a semantic representation of a cat.

**ViT rollout** averages the four attention heads in each layer, adds residual identity, row-normalizes, and composes all four layer matrices. It reads the class token's routing to all 64 input patches. It is **class agnostic**, ignores the signs and transformations of token features and the MLP's contribution, and should not be called a cat-evidence map. The explicit attention forward reproduced the uninstrumented CPU model's logits with maximum absolute error **0.0** over the 46 analyzed images, within a required tolerance of 0.00002.

**Occlusion** replaces one 16×16 input patch at a time by fixed mean RGB: `(0.485, 0.456, 0.406)`. The signed value is `P(cat, original) − P(cat, masked)`. **Red** means masking that patch lowers the cat score; **blue** means masking raises it. This directly tests the model's response to that intervention. Both models share the color scale within each row. A patch can influence a score through objects, background, texture, or the artificial mask boundary.

## Concrete examples from the actual figures

These descriptions were checked against the rendered image panels. They illustrate behavior, rather than estimate its frequency.

| Image | What is visible | CNN P(cat) | ViT P(cat) | Interpretation supported by the figure |
|---|---|---:|---:|---|
| [00b6be538644be0b](heatmaps/01_00b6be538644be0b.png) | Light-colored cat beside a sink | 0.789 | 0.819 | Both are correct. CNN positive activation includes the head and the diagonal sink edge; occlusion responds to patches across the head/body and edge. The model is not limited to the central square. Attention is scattered across distinct patches rather than forming a clean object silhouette. |
| [0146ea9ba8c007b7](heatmaps/03_0146ea9ba8c007b7.png) | Three white flowers among leaves | 0.366 | 0.541 | CNN is correct, ViT calls it a cat. Bright flowers attract activation/routing. Visually plausible heatmaps therefore do not guarantee a correct class decision. |
| [014a106c70423f16](heatmaps/05_014a106c70423f16.png) | Brown-and-white dog facing a window | 0.832 | 0.691 | Both falsely call it a cat. CNN activation covers the dog's face/neck and window edges. This is consistent with reliance on shared animal texture/shape and scene edges; it does not prove which learned feature caused the error. |
| [00567dcce4a5f7d9](heatmaps/07_00567dcce4a5f7d9.png) | Gray cat lying on books | 0.413 | 0.445 | Both miss the cat. CNN highlights the ears and nearby body while still predicting non-cat. ViT routing includes a patch over book text. Attending to part of a cat is insufficient for correct recognition. |
| [01180d9b9f2237f6](heatmaps/08_01180d9b9f2237f6.png) | Cat behind the grid of a blue carrier | 0.145 | 0.161 | Both confidently miss it. CNN activation emphasizes carrier edges; the grid and partial visibility plausibly complicate recognition. In the ViT occlusion panel, masking several cat/grid patches actually raises P(cat), which is incompatible with interpreting all attended cat patches as positive class evidence. |
| [09e617098f3a6a5b](heatmaps/09_09e617098f3a6a5b.png) | Close-up of a dark bird's eye and beak | 0.453 | 0.415 | Both correctly choose non-cat, despite CNN activation around the eye and ViT attention on the beak/eye. Saliency around an animal face is not uniquely cat-specific. |

The cautious conclusion is that both models use information at many image locations, including recognizable object details and background edges. The observed errors are **learning/generalization failures**, not evidence of a hidden center-only crop. These panels cannot determine how often the models rely on background, nor quantify overlap with actual cat boundaries; no bounding-box or segmentation-overlap evaluation was performed.

## Checks against arbitrary-looking heatmaps

A fixed random sample of **32 previously evaluated test images** contains 16 cats and 16 non-cats (seed 20261028). On each image, the top 16 of 64 patches were masked simultaneously, then compared with five independent random masks of 16 patches. All entries below are mean reductions in P(cat), in probability percentage points; they are not accuracy improvements.

| Model / ranking | Top 25% of patches | Random 25% | Additional drop over random |
|---|---:|---:|---:|
| CNN Grad-CAM | 39.87 pp | 30.00 pp | 9.87 pp |
| CNN single-patch occlusion | 40.35 pp | 30.00 pp | 10.35 pp |
| ViT attention rollout | 12.70 pp | 0.97 pp | 11.72 pp |
| ViT single-patch occlusion | 21.52 pp | 0.97 pp | 20.54 pp |

The maps rank interventions that affect their respective models more than random masks on this sample. **The CNN also loses 30 points under random masking**, so masking artifacts are substantial. Individual-patch effects interact, and masking 25% of an image is out of distribution. This supports local faithfulness under this particular intervention, not a complete causal explanation or object recognition guarantee.

A separate, one-seed random-weight check compared maps from trained and randomly initialized networks on the same 32 inputs. Mean Pearson spatial correlation was **−0.037 for CNN Grad-CAM** (30 finite comparisons; two random maps were constant) and **0.199 for ViT rollout** (32 comparisons). The maps change with learned weights, but this limited check does not replace a full layerwise randomization study.

## Reproducibility and scope

Run from the checkout with its Python environment:

```sh
python -m pip install -r requirements-analysis.txt
python -m evaluation.interpret --out reports/interpretability_20261028
python -m unittest evaluation.test_interpret -v
```

The three interpretation tests passed: equivalent ViT logits/attention dimensions, direct verification of occlusion sign and patch coordinates, and Grad-CAM hook cleanup with unchanged model state. The script never trains or edits checkpoint weights. It remaps historical absolute image paths to the current checkout using split/class/image ID, so the same run works on Windows after restoring photos.

Sixteen illustrations were chosen deterministically: the first two IDs in each CNN/ViT TP, TN, FP, FN category, deduplicated, then filled from the first remaining IDs. This intentionally exposes successes and failures. It is not a random or representative sample. The explanatory sample reuses a test set already inspected in previous experiments; do not tune a new model against these examples and then call the same test set untouched.

Full per-layer/head attention arrays, Grad-CAM grids, and signed probability/margin occlusion arrays are saved in the paired compressed `.npz` files. Checkpoint SHA-256 values, sample IDs, numerical-equivalence checks, per-image scores, and method limits are in `interpretation_metrics.json`. The illustrated live CPU probabilities differed from historical saved scores by at most 0.00000006 for CNN and 0.00000012 for ViT.

Methods: [Grad-CAM, Selvaraju et al. (ICCV 2017)](https://openaccess.thecvf.com/content_ICCV_2017/papers/Selvaraju_Grad-CAM_Visual_Explanations_ICCV_2017_paper.pdf); [attention rollout, Abnar and Zuidema (ACL 2020)](https://aclanthology.org/2020.acl-main.385/). The caution about attention weights follows the methodological issue discussed by [Jain and Wallace (NAACL 2019)](https://aclanthology.org/N19-1357/), whose experiments concerned NLP systems rather than this vision model.
