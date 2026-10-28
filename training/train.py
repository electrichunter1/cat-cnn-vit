"""Train either cat classifier on the same Open Images split and preprocessing."""

# TRAIN + VALIDATE: images -> model -> error -> updated weights -> validation.
# Input: labeled train/validation images and settings such as --model cnn or vit.
# Output: runs/<run>/{config.json, *_manifest.csv, history.jsonl, best.pt, last.pt}.
# Reading map: helpers below; main() connects DATA -> TRAIN -> VALIDATE -> SAVE.
# run_epoch() is the learning loop; load_checkpoint() is reused by the other scripts.

import argparse
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from models.cat_CNN import CatCNN
from models.cat_ViT import CatViT
from data.cat_data import build_dataset, dataset_summary, select_manifest
from evaluation.metrics import binary_roc_auc
from data.full_frame import full_frame_spec
from models.execution import EXACT_GELU, execution_policy, checkpoint_execution, validate_checkpoint_execution


ROOT = Path(__file__).resolve().parents[1]


# --- INFRASTRUCTURE: select the compute device and architecture ---

def choose_device(name="auto"):
    # A device is where tensor calculations run: CUDA = NVIDIA GPU,
    # MPS = Apple's GPU backend, CPU = the general-purpose processor.
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else (
            "mps" if torch.backends.mps.is_available() else "cpu"
        )
    if name == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS is unavailable; use --device cpu.")
    if name == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable; use --device cpu.")
    return torch.device(name)


def make_model(name, image_size=128):
    # One switch chooses the architecture; the data and training loop stay shared.
    # Constructing either model starts with random weights, not learned weights.
    if name == "cnn":
        return CatCNN(input_size=image_size, num_classes=2)
    if name == "vit":
        return CatViT(image_size=image_size, num_classes=2)
    raise ValueError(f"Unknown architecture: {name}")


# --- METRICS: summarize correct predictions and the two kinds of mistakes ---

def classification_metrics(confusion):
    """Rows are true classes; columns predicted classes. Cat is positive (1)."""
    # [[true negatives, false positives], [false negatives, true positives]]:
    # a false positive calls a not_cat image cat; a false negative misses a cat.
    tn, fp, fn, tp = confusion.flatten().tolist()
    # Recall asks "how many real cats were found?"; precision asks "how many
    # predicted cats were correct?". max(..., 1) avoids division by zero.
    recall = tp / max(tp + fn, 1)
    specificity = tn / max(tn + fp, 1)
    precision = tp / max(tp + fp, 1)
    return {
        "accuracy": (tp + tn) / max(tp + tn + fp + fn, 1),
        # Give cat recall and not_cat recall equal importance even when one class
        # is much more common. Ordinary accuracy can hide failure on the minority.
        "balanced_accuracy": (recall + specificity) / 2,
        "cat_precision": precision,
        "cat_recall": recall,
        "not_cat_recall": specificity,
        "cat_f1": 2 * tp / max(2 * tp + fp + fn, 1),
        "not_cat_f1": 2 * tn / max(2 * tn + fp + fn, 1),
        # Macro F1 gives both classes equal weight, useful for the cat-heavy test set.
        "macro_f1": (2 * tp / max(2 * tp + fp + fn, 1)
                     + 2 * tn / max(2 * tn + fp + fn, 1)) / 2,
        "confusion_matrix": confusion.tolist(),
    }


# --- TRAIN / VALIDATE / TEST: one shared pass over batches ---

def run_epoch(model, loader, device, class_weights=None, optimizer=None, predictions=None):
    # An epoch is one pass over the loader. Passing an optimizer enables learning;
    # omitting it measures predictions without changing model weights.
    training = optimizer is not None
    # This also switches dropout and BatchNorm between training/evaluation behavior.
    model.train(training)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    confusion = torch.zeros((2, 2), dtype=torch.long)
    loss_sum, loss_weight = 0.0, 0.0
    all_targets, all_scores = [], []
    with torch.set_grad_enabled(training):
        for images, targets in loader:
            # A batch is [B, 3, H, W]; targets is [B] with one 0/1 label per image.
            images, targets = images.to(device), targets.to(device)
            if training:
                # PyTorch accumulates gradients, so clear the previous batch first.
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            # Logits are two raw scores per image: [B, 2]. CrossEntropyLoss handles
            # the probability calculation internally; do not softmax them first.
            loss = criterion(logits, targets)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite loss encountered.")
            if training:
                # Backward computes how each weight affected the error. Clipping
                # limits the total gradient size; AdamW then updates the weights.
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            # Weighted cross-entropy is divided by the sum of example weights,
            # not batch size. Undo that mean to aggregate batches correctly.
            denominator = (class_weights[targets].sum().item()
                           if class_weights is not None else targets.numel())
            loss_sum += loss.item() * denominator
            loss_weight += denominator
            # Encode (true, predicted): (0,0)->0, (0,1)->1, (1,0)->2, (1,1)->3.
            # bincount then reshape builds [[TN, FP], [FN, TP]] for this batch.
            # argmax picks the larger score; detach removes gradient tracking
            # from these bookkeeping tensors, which are counted on the CPU.
            indices = 2 * targets.detach().cpu() + logits.argmax(1).detach().cpu()
            confusion += torch.bincount(indices, minlength=4).reshape(2, 2)
            # Retain one probability per image for ROC AUC. Detach ensures this
            # bookkeeping never keeps training gradients alive or changes learning.
            batch_targets = targets.detach().cpu().tolist()
            batch_scores = logits.detach().softmax(1)[:, 1].cpu().tolist()
            all_targets.extend(batch_targets)
            all_scores.extend(batch_scores)
            if predictions is not None:
                # Optional audit trail, in loader order. Evaluation uses no shuffle
                # so each prediction can be matched back to its original filename.
                batch_classes = logits.detach().argmax(1).cpu().tolist()
                predictions.extend({"target": target, "prediction": prediction,
                                    "cat_score": score}
                                   for target, prediction, score in
                                   zip(batch_targets, batch_classes, batch_scores))
    if not loss_weight:
        raise ValueError("The data loader is empty.")
    return {"loss": loss_sum / loss_weight, **classification_metrics(confusion),
            "roc_auc": binary_roc_auc(all_targets, all_scores)}


# --- SAVED ARTIFACTS: remember the data selection and reconstruct a model ---

def write_manifest(dataset, path):
    """Record the exact files used so later downloads cannot change a past run."""
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["path", "target"])
        for filename, target in dataset.samples:
            writer.writerow([str(filename), target])
    # This fingerprint detects changes to the CSV list, not to image pixel contents.
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_checkpoint(path, device):
    # Rebuild the architecture from its settings, then replace random weights
    # with saved weights. A checkpoint is data, not a separate model definition.
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    validate_checkpoint_execution(checkpoint)
    # model_config describes the layers; model_state_dict stores learned tensors
    # (plus buffers such as BatchNorm statistics). Both are needed to reload.
    model = make_model(**checkpoint["model_config"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device).eval()
    return model, checkpoint


# --- EXPERIMENT ENTRY POINT: connect all of the pieces above ---

def main():
    # SETTINGS: command-line options describe an experiment without editing layers.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("cnn", "vit"), required=True)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data/assets/downloaded_images")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--preprocessing", choices=("letterbox", "stretch"), default="letterbox",
                        help="Fit whole image with aspect-preserving padding; stretch is for historical replay.")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--train-per-class", type=int, help="Optional reproducible subset for quick experiments.")
    selection.add_argument("--train-manifest", type=Path,
                           help="Exact path,target CSV selected from the official training split.")
    parser.add_argument("--val-per-class", type=int, help="Optional validation subset for smoke checks.")
    parser.add_argument("--output", type=Path, help="New output directory; existing runs are never overwritten.")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.image_size) <= 0 or args.lr <= 0:
        parser.error("epochs, batch-size, image-size and lr must be positive")
    if args.num_workers < 0 or args.weight_decay < 0:
        parser.error("num-workers and weight-decay must be nonnegative")
    if args.model == "vit" and args.image_size % 16:
        parser.error("ViT image-size must be divisible by its patch size, 16")
    # Seeds make subset/shuffle/initialization choices repeatable. They do not
    # guarantee identical floating-point results across hardware or library versions.
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = choose_device(args.device)

    # DATA: separate official splits; batches are prepared by their own loaders.
    train_data = build_dataset(args.data_root, "train", args.image_size, args.train_per_class, args.seed,
                               preprocessing=args.preprocessing)
    if args.train_manifest is not None:
        train_data = select_manifest(train_data, args.train_manifest)
    # Validation guides model selection; the test split is kept outside this loop.
    val_data = build_dataset(args.data_root, "validation", args.image_size, args.val_per_class, args.seed,
                             preprocessing=args.preprocessing)
    generator = torch.Generator().manual_seed(args.seed)
    # Dataset chooses/loads one example; DataLoader batches examples. Workers
    # prepare images in parallel, while the selected device runs the model.
    loader_options = dict(batch_size=args.batch_size, num_workers=args.num_workers,
                          pin_memory=device.type == "cuda")
    train_loader = DataLoader(train_data, shuffle=True, generator=generator, **loader_options)
    val_loader = DataLoader(val_data, shuffle=False, **loader_options)

    # TRAIN SETUP: create the model, class penalties, and weight-update rule.
    model = make_model(args.model, args.image_size).to(device)
    counts = torch.bincount(torch.tensor(train_data.targets), minlength=2).float()
    # Inverse-frequency weights give the rarer class a larger penalty per mistake.
    # Counts come from this run's actual selection (all available files by default).
    # N / (2 * class_count) gives each class the same total weight over an epoch.
    weights = (counts.sum() / (2 * counts)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    # OUTPUT SETUP: config records the recipe; checkpoints later store the weights.
    output = args.output or ROOT / "runs" / f"{args.model}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    # Each run gets its own evidence: settings, exact image lists, metrics, weights.
    # Refusing an existing directory protects earlier experiments from overwrite.
    output.mkdir(parents=True, exist_ok=False)
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    config.update({"device_used": str(device), "torch_version": str(torch.__version__),
                   "parameters": sum(p.numel() for p in model.parameters()),
                   "class_to_idx": train_data.class_to_idx,
                   "class_weights": weights.cpu().tolist(),
                   "train": dataset_summary(train_data), "validation": dataset_summary(val_data),
                   "train_manifest_sha256": write_manifest(train_data, output / "train_manifest.csv"),
                   "validation_manifest_sha256": write_manifest(val_data, output / "validation_manifest.csv")})
    if args.preprocessing == "letterbox":
        config["preprocessing_spec"] = full_frame_spec(args.image_size)
        config["execution_semantics"] = EXACT_GELU
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    print(f"{args.model}: {config['parameters']:,} parameters on {device}; output: {output}", flush=True)
    print(f"Training: {len(train_data):,}, validation: {len(val_data):,}; classes: {train_data.class_to_idx}", flush=True)
    if train_data.missing_counts["cat"] or val_data.missing_counts["cat"]:
        print("Dataset preparation is incomplete: "
              f"{train_data.missing_counts['cat']:,} train cats and "
              f"{val_data.missing_counts['cat']:,} validation cats are missing. "
              "This run uses only the available files recorded in its manifests.", flush=True)
    best_score = -1.0
    for epoch in range(1, args.epochs + 1):
        start = time.monotonic()
        # TRAIN: this call receives the optimizer, so it changes model weights.
        with execution_policy(config.get("execution_semantics")):
            train_metrics = run_epoch(model, train_loader, device, weights, optimizer)
        train_seconds = time.monotonic() - start
        # VALIDATE: no optimizer; the model's weights stay fixed. Its unweighted
        # loss is not directly comparable to the class-weighted training loss above.
        with execution_policy(config.get("execution_semantics")):
            val_metrics = run_epoch(model, val_loader, device)
        record = {"epoch": epoch, "seconds": time.monotonic() - start,
                  "train_seconds": train_seconds,
                  "validation_seconds": time.monotonic() - start - train_seconds,
                  "train": train_metrics, "validation": val_metrics}
        with (output / "history.jsonl").open("a") as handle:
            handle.write(json.dumps(record) + "\n")
        # SAVE: retain the latest state and select the best using validation only.
        # Save enough to evaluate/predict later. Optimizer and random-generator
        # states are not saved, so this is not an exact training-resume checkpoint.
        checkpoint = {"model_config": {"name": args.model, "image_size": args.image_size},
                      "preprocessing": args.preprocessing,
                      "model_state_dict": model.state_dict(), "epoch": epoch,
                      "class_to_idx": train_data.class_to_idx, "metrics": record,
                      "training_config": config}
        if args.preprocessing == "letterbox":
            checkpoint["preprocessing_spec"] = config["preprocessing_spec"]
            checkpoint["execution_semantics"] = EXACT_GELU
        torch.save(checkpoint, output / "last.pt")
        # last.pt = most recent epoch; best.pt = highest validation balanced accuracy.
        # Selecting with test results instead would contaminate the final assessment.
        if val_metrics["balanced_accuracy"] > best_score:
            best_score = val_metrics["balanced_accuracy"]
            torch.save(checkpoint, output / "best.pt")
        print(f"Epoch {epoch}/{args.epochs}: train loss={train_metrics['loss']:.4f}, "
              f"val loss={val_metrics['loss']:.4f}, val balanced accuracy="
              f"{val_metrics['balanced_accuracy']:.3f} ({record['seconds']:.1f}s)", flush=True)
    # RELOAD CHECK: confirm the saved model produces finite scores of the right
    # shape. This checks the artifact's usability, not its predictive quality.
    restored, _ = load_checkpoint(output / "best.pt", device)
    images, _ = next(iter(val_loader))
    with torch.inference_mode(), checkpoint_execution(checkpoint):
        logits = restored(images[:2].to(device))
    if logits.shape != (min(2, images.shape[0]), 2) or not torch.isfinite(logits).all():
        raise RuntimeError("Checkpoint reload verification failed.")
    print(f"Saved and reloaded {output / 'best.pt'}. Test split was not evaluated.", flush=True)


if __name__ == "__main__":
    # Importing these helpers must not start training. This guard also matters
    # when macOS spawns DataLoader worker processes that import the module.
    main()
