# Final actual heatmap, padding and identity review

**GO for using the audited maps and the qualified interpretations below. No concrete heatmap/provenance blocker found.** This clears the actual saved heatmap artifacts; final deck layout and whole-experiment certification remain with the coordinator. Production files were read only. No Mac training, model inference, original-corpus download or full-cache scan occurred.

Initial artifact commit: `2bfed5be8ce7fccd6c14b2bc11c081da343c631b`. Final handoff commit read: `d29e0f6bf1cb42e6377d6c689d56e4e71532457b`. All 18 artifact hashes in `ready-for-slides.json` match the local files. Four model/input combinations each retain the exact fixed order `[2,1340,129,0,732,1,3,4]` and fixed-list SHA `d084dbd4abdf16157a838865b71272ed6a2aba0b6aa13fa42af38aa27db3bafd`.

## What was independently verified here

All **32 actual NPZs** pass shape, finite-value, raw pixel hash, source label/target and selected CSV/methods checks. Raw cached pixels are byte-identical between the two trained-checkpoint arms when the tested input is held fixed. Every cropped/full-frame input pair differs, as expected. Full-frame NPZ dimensions, rectangles and padding arrays equal the actual portable source dimensions; every exterior pixel equals `(124,116,104)`. The whole source box is retained. Cropped controls correctly carry no fabricated original-image geometry or padding rectangle.

Stored attention is finite, nonnegative and row-normalized. Independent NumPy residual attention composition reproduces every saved rollout; maximum error **3.8546×10⁻⁸**. Recorded native/instrumented forward error is at most **8.3447×10⁻⁷**, below the unchanged `2×10⁻⁵` threshold. That native-forward comparison is Windows evidence; no model was replayed on this Mac. Selected saved/live scores independently recompute within **2.6822×10⁻⁷**, with all selected decisions unchanged.

The actual portable arrays contain 50,000 unique nonempty source filenames, labels and original dimensions. Their file hashes equal both input-domain manifest/identity-receipt bindings. All **400,000 rows across eight actual prediction CSVs** were checked for exact index/filename/label/target correspondence. Both source identity receipts retain complete 50,000-row coverage; original-source validation shard SHA/count/bytes match the earlier independent public-pin/footer audit. Checkpoint, audited-cache, prediction-CSV and source hashes agree across methods, matrix cells and the common selected-checkpoint references. Cross-input overrides are explicit. Historical reconstruction uses its recorded `tanh` replay; canonical full-frame replay uses exact GELU.

The full image cache, original JPEGs and direct native checkpoint replay remain Windows evidence. Geometry and saved-pixel hashes alone do not independently re-establish original-JPEG-to-cache decoding on this Mac. The earlier actual-data reviews and final Windows reviewers cover those boundaries.

## The two frozen failure examples

Case **2** is the dog photograph, source label 230; case **1340** is the tabby cat on a desk, source label 281. Both have original dimensions 500×375. The full-frame input fits the photo to 128×96, with 16 gray rows above and below: **25% padding**, 16 fully padded tiles and 48 content tiles.

The table reports uncalibrated softmax **P(cat)**, not a calibrated probability of correctness. The dog remains a false positive and the cat remains a false negative in every cell.

| Trained input → tested input | Dog CNN | Dog ViT | Cat CNN | Cat ViT |
|---|---:|---:|---:|---:|
| Crop → crop | 98.81% | 88.89% | 0.19% | 5.68% |
| Crop → full frame | 92.26% | 86.87% | 0.50% | 13.83% |
| Full frame → crop | 99.90% | 88.67% | 0.18% | 23.85% |
| Full frame → full frame | 99.32% | 88.50% | 7.95% | 29.96% |

No one of the **64 separately masked tiles** corrects either example for either model in any of the four cells. For corrected models on full-frame inputs, the dog remains at least 98.64% CNN /84.40% ViT under every single-tile mask; the cat never exceeds 10.31% CNN /40.33% ViT. These are separate masks, not a combined deletion experiment.

Visual inspection of actual maps shows CNN positive Grad-CAM around the dog's head and, in the corrected cat example, around the cat's head plus some desk/context regions. The model can highlight animal features while making the wrong final classification. Grad-CAM shows coarse **positive components of the cat-minus-noncat score**, with negative evidence clipped; it does not show the entire decision. There is no object-mask overlap/localization score here.

A useful plain-language illustration is the corrected ViT cat example: covering tile `(row3,column4)` around part of the cat's body raises P(cat) **29.96→40.33%**; covering desk/context tile `(row6,column6)` lowers it **29.96→19.23%**. Coordinates are zero-based 16×16 tiles on the actual input; region descriptions are visual, not segmentation labels. Attention passing through the cat's image does not mean the feature supports the cat decision. Masking also creates artificial edges/distribution changes, so it cannot prove the feature's real-world meaning.

## Padding numbers and what they mean

Compare old and corrected checkpoints on the **same full-frame pixels**:

| Example | Padding area | CNN positive-CAM padding proxy, old→corrected | ViT padding routing, old→corrected |
|---|---:|---:|---:|
| Dog 2 | 25% | 1.82→7.57% | 11.17→4.01% |
| Cat 1340 | 25% | 12.14→7.83% | 10.98→2.89% |

The CAM proxy uses the raw nonnegative 16×16 CAM, explicit half-pixel bilinear interpolation to 128×128 and the exact padding mask. It is a specified spatial visualization summary, not a causal fraction of the decision or a receptive-field footprint. ViT values are class-agnostic CLS-to-image-patch routing mass, conditional on ending at an image patch. Both cases align with patch boundaries, so their fully padded tile routing needs no mixed-tile allocation assumption.

For corrected models, the largest absolute response to masking **one fully padded tile** is:

| Example | CNN change | ViT change |
|---|---:|---:|
| Dog 2 | 0.00093 percentage points | 0.270 percentage points |
| Cat 1340 | 0.00898 percentage points | 0.823 percentage points |

Their largest content-tile changes are much larger: dog 0.680 CNN /4.092 ViT points; cat 3.040 CNN /10.730 ViT points. The persistent errors therefore are not explained simply by the maps being directed at gray bars. This is evidence about these saved inputs and separate masking interventions, not a proof that padding never matters.

Across the eight selected full-frame inputs, the corrected ViT's area-weighted padding-routing proxy is lower in **7/8** cases; case732 rises slightly (1.08→1.64%) with only one actual padded pixel row. That case has no wholly padded tile: its 26.3% mixed-tile routing must not be called 26.3% padding attribution. For case129 and case4 the boundary also crosses tiles, so the helper keeps exact mixed-tile mass separate and labels area allocation as a proxy.

CAM can paint the gray bars even on correctly rejected noncats: corrected case0 and case1 have 42.50% and 37.43% positive-CAM spatial mass in padding while P(cat) is only 5.05% and 4.30%. Their single-padding-tile changes stay small. This illustrates why a bright border is insufficient evidence that padding caused an answer. Across all eight selected corrected inputs, the largest pure-padding single-tile change is 0.0401 CNN /3.631 ViT percentage points. Pure-padding masking need not yield zero: stored padding is rounded uint8 mean RGB, while occlusion inserts exact normalized zero.

## Safe slide wording

“Both models use the full resized photo. CNN colors show coarse regions that support its cat score. ViT colors show how image tiles exchange information, which is not automatically evidence for a cat. We also covered one tile at a time: red means removing it lowered the cat score; blue means removing it raised the score. The dog and desk-cat failures persist after the full-frame fix, even though most routing in these examples stays inside the photo.”

Use the cleared strips with an **external legend**, preserving all five map columns, rather than the original legend-overlaid occlusion PNGs. Do not equate per-image normalized brightness between methods/examples; no semantic recognition or population-wide padding conclusion follows from this deliberately illustrative selection. Fixed common-input comparisons evaluate the changed trained checkpoint; changes in framing, scale, interpolation and historical/canonical numerics prevent attributing the result to cropping alone.

Machine-readable certificate: `final-map-audit-2bfed5b/summary.json`; case/padding/occlusion numbers: `final-map-audit-2bfed5b/interpretation-numbers.json`; all four detailed independent padding reports and geometry inputs are in that directory. Reproducible saved-array checker: `audit_actual_maps_2bfed5b.py`.
