# Explanations of the cached ImageNet test inputs

This is analysis of saved checkpoints. Figures show actual cached 128 x 128 inputs. A full-frame cache retains the entire resized photo with padding; original full-resolution files are separate. Cyan dashed rectangles mark photo bounds, with padding outside.

Five panels: actual cached input; CNN Grad-CAM of the cat-minus-noncat margin; **class-agnostic** ViT rollout; signed CNN occlusion; signed ViT occlusion.

Red occlusion means replacing that 16 x 16 patch by fixed mean RGB lowers P(cat); blue means it raises P(cat). Scores are uncalibrated. Bright attention is not automatically positive cat evidence. Masking can create artifacts.

Domestic-cat source labels 281–285 are positive. Other source labels are class negatives, not verified absence of cats in the scene. The supplied fixed list controls selection and order. This is not a representative prevalence sample.

Decisions use argmax of raw logits; exact raw-logit ties select non-cat. A stored softmax P(cat)=0.5 can be rounded from unequal logits. CSV boundary rows are flagged within two adjacent float32 values of 0.5, and selected saved predictions must match live raw-logit argmax. All-zero CNN Grad-CAM maps are explicitly flagged rather than displayed as meaningful localization.

See selected_examples.csv and methods_and_equivalence.json for exact index/source-label/score/provenance checks. Paired NPZs retain actual input pixels, numeric grids and all heads' attention.

Slide figures contain five equal square columns with no baked-in narrative labels. Their indices/outcomes are recorded in the JSON; if a requested FP/FN outcome does not exist, that is explicitly recorded.

## Cache index 2 · source class 230

![Matched model explanations](example_00000002.png)

## Cache index 1340 · source class 281

![Matched model explanations](example_00001340.png)

## Cache index 129 · source class 283

![Matched model explanations](example_00000129.png)

## Cache index 0 · source class 65

![Matched model explanations](example_00000000.png)

## Cache index 732 · source class 283

![Matched model explanations](example_00000732.png)

## Cache index 1 · source class 970

![Matched model explanations](example_00000001.png)

## Cache index 3 · source class 809

![Matched model explanations](example_00000003.png)

## Cache index 4 · source class 516

![Matched model explanations](example_00000004.png)
