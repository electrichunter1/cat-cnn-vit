# Matched occlusion figure

The figure uses all nine models at 19,994 training photos, seed 42, and epoch
300. It shows the first source-cat, dog, and other example in the frozen sample
order. The same prepared inputs and 16 × 16 pixel masking baseline apply to
every row. Red indicates a mask that lowers the cat score. Blue indicates a
mask that raises it. The shared nonlinear color scale clips at ±0.25. Cyan
outlines the photograph's content within the letterboxed input.

The source-cat example, raw ID 361077, carries ImageNet class 282 and visibly
depicts a tiger. This is a concrete annotation
limitation to discuss with the classification task. Cat scores close to zero
or one can also produce visually faint probability-change maps. The CSV gives
the actual score and signed range for every example across all 108 checkpoints.

The corresponding full galleries include all 16 examples and the model-specific
Grad-CAM or class-agnostic attention rollout. This common figure uses signed
occlusion so each row depicts the same measurement.
