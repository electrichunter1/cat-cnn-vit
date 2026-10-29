# Longer whole-photo DeiT and EfficientNet study

This is a prospectively frozen, exploratory 300-epoch study. Training and final result review are not yet complete. Prior 20-epoch results remain unchanged in the separate advanced_vit_comparison_20261029 report.

- Twelve fresh trajectories: DeiT-Tiny and EfficientNet-B0, 5,000 / 10,000 / 19,994 unique photos, seeds 42 and 123.
- Same 5,996 previously observed validation photos, 224px full-photo bicubic inputs, batch 64 and forty fixed validation looks per run. No new confirmation or official-test scoring.
- Fixed 300-epoch schedules from scratch; no outcome-based pruning. Five primary windows average epochs 18–20, 48–50, 98–100, 198–200 and 298–300.
- DeiT uses a whole-photo adaptation of the published recipe: scaled LR, five warmup epochs, stronger weight decay, no-decay token/norm/bias groups, stochastic depth, photometric jitter, weighted Mixup and smoothing. EfficientNet retains its selected recipe with a longer schedule.
- Raw models only. Earliest best validation checkpoint is a separate secondary result; both families get the same selection opportunities.

This compares tested training pipelines, not architecture alone, equal compute, optimal hyperparameters or fresh-test performance. Old-20 versus new-300 comparisons combine schedule, duration and DeiT recipe changes. Longer training is a hypothesis being measured, not a promised improvement.

The official recipe is documented at https://github.com/facebookresearch/deit/blob/main/main.py and https://arxiv.org/abs/2012.12877. The whole-photo and binary weighted-loss adaptations are explicit in protocol.json.
