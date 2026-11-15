"""Freeze the matched grid and validation-only historical learning-rate choices."""

import math
from .models import ARCHITECTURES

SIZES = (5000, 10000, 19994)
SEEDS = (42, 123)
MILESTONES = (20, 50, 100, 200, 300)
LOOKS = tuple(sorted(set(range(10, 301, 10)) | {m - d for m in MILESTONES for d in (1, 2)}))
# Selected by the earlier architecture screen's last-three tuning BA, before
# this study. These are transfer choices, not claimed optimal at 224px/300ep.
LEARNING_RATES = {"cnn32": .001, "cnn64": .0003, "cnn128": .0003,
                  "resnet18_half": .001, "vit128": .0001, "vit256": .0001,
                  "convstem_vit128": .001, "efficientnet_b0": .001,
                  "deit_tiny": .0000625}


def config(architecture, n, seed):
    if architecture not in ARCHITECTURES or n not in SIZES or seed not in SEEDS:
        raise ValueError("Configuration is outside the human-selected grid")
    return {"architecture": architecture, "train_size": n, "seed": seed,
            "epochs": 300, "horizon": 300, "batch_size": 64, "image_size": 224,
            "interpolation": "bicubic", "preprocessing": "full_photo_letterbox",
            "name": f"{architecture}_n{n}_seed{seed}_long300",
            "lr": LEARNING_RATES[architecture], "weight_decay": .0001}


def grid():
    return [config(a, n, s) for n in SIZES for s in SEEDS for a in ARCHITECTURES]


def learning_rate(cfg, epoch_index, batch_index, batches):
    if not 0 <= epoch_index < 300 or not 0 <= batch_index < batches:
        raise ValueError("Invalid scheduler position")
    peak, warm = cfg["lr"], 2.
    t = epoch_index + batch_index / batches
    if t < warm:
        return peak * (.1 + .9 * t / warm)
    return peak * (.1 + .9 * .5 * (1 + math.cos(math.pi * (t - warm) / (300 - warm))))
