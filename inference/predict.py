"""Predict cat vs not-cat for one image using a saved CNN or ViT checkpoint."""

# INFERENCE: a new photograph -> saved model -> cat/not_cat prediction.
# Input: checkpoint path and image path; a known answer/label is not required.
# Output: JSON containing the predicted label and two softmax scores.
# Reading map: main() loads weights -> prepares one image -> predicts -> names scores.
# This script uses the model; it neither trains it nor measures dataset accuracy.

import argparse
import json
from pathlib import Path

from PIL import Image
import torch

from data.cat_data import build_transform
from data.full_frame import checkpoint_preprocessing
from training.train import choose_device, load_checkpoint


def main():
    # SETTINGS + MODEL: load the same architecture and weights saved by train.py.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("image", type=Path)
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    args = parser.parse_args()
    device = choose_device(args.device)
    model, checkpoint = load_checkpoint(args.checkpoint, device)

    # DATA: prepare one photograph with the saved model's expected image size.
    # Match training's resize/normalization, with random augmentation switched off.
    preprocessing = checkpoint_preprocessing(checkpoint)
    transform = build_transform(checkpoint["model_config"]["image_size"], training=False,
                                preprocessing=preprocessing)
    with Image.open(args.image) as image:
        # unsqueeze adds a batch dimension: [3, H, W] -> [1, 3, H, W]. Even a
        # single-photo prediction must have the same input layout as training.
        tensor = transform(image.convert("RGB")).unsqueeze(0).to(device)
    # INFERENCE: gradients are unnecessary because there is no weight update.
    with torch.inference_mode():
        # Softmax turns two raw scores into values summing to 1. This does not
        # establish their reliability: an untested model can be confidently wrong.
        logits = model(tensor)
        predicted_index = int(logits.argmax(1)[0])
        probabilities = logits.softmax(1)[0].cpu().tolist()
    # OUTPUT: recover each score's label, then choose the label with the higher score.
    scores = {label: probabilities[index] for label, index in checkpoint["class_to_idx"].items()}
    predicted_label = next(label for label, index in checkpoint["class_to_idx"].items() if index == predicted_index)
    print(json.dumps({"prediction": predicted_label, "scores": scores, "preprocessing": preprocessing,
                      "note": "Softmax scores are not calibrated confidence estimates."}, indent=2))


if __name__ == "__main__":
    main()
