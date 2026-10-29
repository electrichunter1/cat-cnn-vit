"""Explain matched CNN/ViT checkpoints on a frozen 128-pixel ImageNet cache.

Example (run in the repository, after training and test inference):
  python -m evaluation.imagenet_explain --cnn-checkpoint runs/cnn/best.pt \
    --vit-checkpoint runs/vit/best.pt --images cache/validation_images.npy \
    --labels cache/validation_labels.npy --cnn-predictions runs/cnn/predictions.csv \
    --vit-predictions runs/vit/predictions.csv --output reports/imagenet_explanations

Images must be uint8 NCHW .npy, N x 3 x 128 x 128; labels are original integer
ImageNet-1k labels in the standard zero-based order. Domestic cats are 281..285.
CSV columns: index,target,prediction,cat_score; source_label is optional.
No training occurs. Existing reports and checkpoints are never overwritten.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

from data.cat_data import CLASS_TO_IDX, NORMALIZE_MEAN, NORMALIZE_STD
from evaluation.interpret import gradcam, normalize, occlusion, predict, vit_rollout
from evaluation.metrics import binary_roc_auc
from training.train import choose_device, classification_metrics, load_checkpoint
from data.full_frame import checkpoint_preprocessing, letterbox_geometry, validate_full_frame_spec
from models.execution import checkpoint_execution, validate_checkpoint_execution

CAT_SOURCE_LABELS = (281, 282, 283, 284, 285)
CATEGORIES = ("TP", "TN", "FP", "FN")
# A stored float32 softmax can round to exactly 0.5 although raw logits differ.
# Use two representable float32 neighbors in each direction, not a broad
# tolerance that could hide an inconsistent CSV decision rule.
_half = np.float32(0.5)
SOFTMAX_BOUNDARY_LOWER = float(np.nextafter(np.nextafter(_half, np.float32(-np.inf)), np.float32(-np.inf)))
SOFTMAX_BOUNDARY_UPPER = float(np.nextafter(np.nextafter(_half, np.float32(np.inf)), np.float32(np.inf)))


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require_finite(name, *values):
    """NaN comparisons never establish numerical equivalence or valid maps."""
    for value in values:
        if isinstance(value, dict):
            require_finite(name, *value.values())
        elif isinstance(value, (tuple, list)):
            require_finite(name, *value)
        else:
            finite = bool(torch.isfinite(value).all()) if isinstance(value, torch.Tensor) else bool(np.isfinite(value).all())
            if not finite:
                raise RuntimeError(f"Nonfinite {name}; refusing comparison or export")


def load_cache(images_path, labels_path):
    """Validate metadata and labels without loading the whole image cache into RAM."""
    images = np.load(images_path, mmap_mode="r", allow_pickle=False)
    labels = np.load(labels_path, mmap_mode="r", allow_pickle=False)
    if not isinstance(images, np.ndarray) or images.ndim != 4 or images.shape[1:] != (3, 128, 128):
        raise ValueError("Image cache must have shape (N, 3, 128, 128)")
    if images.dtype != np.uint8:
        raise ValueError("Image cache must contain uint8 RGB pixels")
    if not len(images):
        raise ValueError("Image cache must not be empty")
    if not isinstance(labels, np.ndarray) or labels.ndim != 1 or labels.shape[0] != images.shape[0]:
        raise ValueError("Source-label cache must have shape (N,) matching the images")
    if labels.dtype.kind not in "iu":
        raise ValueError("Source-label cache must contain integer original class labels")
    if np.any(labels < 0) or np.any(labels > 999):
        raise ValueError("Expected original zero-based ImageNet-1k labels in [0, 999]")
    return images, labels


def load_predictions(path, source_labels):
    """Reject shifted indices, changed targets, duplicate rows, and invalid scores."""
    rows = {}
    required = {"index", "target", "prediction", "cat_score"}
    with Path(path).open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError(f"Prediction CSV needs columns {sorted(required)}")
        for line_number, row in enumerate(reader, 2):
            try:
                index = int(row["index"])
                target = int(row["target"])
                prediction = int(row["prediction"])
                score = float(row["cat_score"])
            except (TypeError, ValueError, KeyError) as error:
                raise ValueError(f"Malformed prediction at {path}:{line_number}") from error
            if not 0 <= index < len(source_labels):
                raise ValueError(f"Prediction index {index} is outside the provided image cache")
            if index in rows:
                raise ValueError(f"Repeated prediction index {index}")
            source_label = int(source_labels[index])
            expected_target = int(source_label in CAT_SOURCE_LABELS)
            if target not in (0, 1) or target != expected_target:
                raise ValueError(f"Binary target conflicts with source label at index {index}")
            if prediction not in (0, 1):
                raise ValueError(f"Prediction must be binary at index {index}")
            if not np.isfinite(score) or not 0.0 <= score <= 1.0:
                raise ValueError(f"Cat score must be finite and in [0, 1] at index {index}")
            boundary_case = SOFTMAX_BOUNDARY_LOWER <= score <= SOFTMAX_BOUNDARY_UPPER
            score_prediction_mismatch = prediction != int(score > 0.5)
            if score_prediction_mismatch and not boundary_case:
                raise ValueError(f"Prediction disagrees with raw-logit argmax outside the narrow softmax rounding boundary at index {index}")
            if "source_label" in row:
                try:
                    recorded_source = int(row["source_label"])
                except (TypeError, ValueError) as error:
                    raise ValueError(f"Malformed source_label at index {index}") from error
                if recorded_source != source_label:
                    raise ValueError(f"Recorded source_label conflicts with cache at index {index}")
            rows[index] = {"index": index, "target": target, "prediction": prediction,
                           "cat_score": score, "source_label": source_label,
                           "csv_softmax_boundary_case": bool(boundary_case),
                           "csv_score_prediction_rounding_mismatch": bool(score_prediction_mismatch)}
    if not rows:
        raise ValueError("Prediction CSV must not be empty")
    return rows


def outcome(row):
    return {(1, 1): "TP", (0, 0): "TN", (0, 1): "FP", (1, 0): "FN"}[
        (row["target"], row["prediction"])]


def select_indices(predictions, count):
    if set(predictions["cnn"]) != set(predictions["vit"]):
        raise ValueError("CNN and ViT prediction files must cover exactly the same cache indices")
    indices = sorted(predictions["cnn"])
    selected = []
    # A case already selected for one model can also cover the other model's category.
    for model in ("cnn", "vit"):
        for category in CATEGORIES:
            if any(outcome(predictions[model][index]) == category for index in selected):
                continue
            candidates = [index for index in indices if outcome(predictions[model][index]) == category]
            if candidates:
                selected.append(candidates[0])
    for index in indices:
        if len(selected) >= min(count, len(indices)):
            break
        if index not in selected:
            selected.append(index)
    # Four to eight cases can be needed to cover every available outcome. Require
    # enough slots rather than quietly dropping failure categories from the gallery.
    if len(selected) > count:
        raise ValueError(f"Need at least {len(selected)} examples to cover available CNN/ViT outcomes")
    return selected


def fixed_indices(predictions, path):
    """Use one recorded order for paired input/checkpoint comparison figures."""
    if len({frozenset(rows) for rows in predictions.values()}) != 1:
        raise ValueError("CNN and ViT prediction files must cover exactly the same cache indices")
    values = json.loads(Path(path).read_text(encoding="utf-8"))
    if (not isinstance(values, list) or not values or any(type(i) is not int for i in values)
            or len(set(values)) != len(values)):
        raise ValueError("Fixed indices must be a nonempty JSON list of unique integers")
    if any(set(values) - set(rows) for rows in predictions.values()):
        raise ValueError("Fixed indices must occur in every supplied prediction CSV")
    return values


def tensor_from_cache(images, indices, device="cpu"):
    # Copy only requested records from read-only memory maps. A uint8 CHW cache
    # avoids an unnecessary second image resize or access to uncropped originals.
    pixels = np.array(images[np.asarray(indices, dtype=np.int64)], copy=True)
    tensor = torch.from_numpy(pixels).to(device).float().div_(255.0)
    mean = tensor.new_tensor(NORMALIZE_MEAN).view(1, 3, 1, 1)
    std = tensor.new_tensor(NORMALIZE_STD).view(1, 3, 1, 1)
    return tensor.sub_(mean).div_(std)


def checked_checkpoint(path, expected_name, device="cpu"):
    model, checkpoint = load_checkpoint(path, device)
    if checkpoint["model_config"].get("name") != expected_name:
        raise ValueError(f"{path} must contain a {expected_name} checkpoint")
    if checkpoint["model_config"].get("image_size") != 128:
        raise ValueError("This explanation CLI expects 128 x 128 checkpoints")
    if checkpoint.get("class_to_idx") != CLASS_TO_IDX:
        raise ValueError("Checkpoint label map must be {'not_cat': 0, 'cat': 1}")
    return model, checkpoint


def figure(pixels, maps, path, caption=None, content_rectangle=None):
    """Five equal square panels; slide versions have no baked-in narrative labels."""
    require_finite("figure pixels/maps", pixels, maps)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm
    from matplotlib.patches import FancyBboxPatch, Rectangle

    title_space = 0.0 if caption is None else 0.20
    fig = plt.figure(figsize=(16, 3.2 * (1 + title_space)), facecolor="white")
    image_height = 1 / (1 + title_space)
    axes = [fig.add_axes([i * .2 + .001, .002, .198, image_height - .004]) for i in range(5)]
    rgb = pixels.transpose(1, 2, 0)
    for ax in axes:
        ax.imshow(rgb)
        ax.axis("off")
        ax.set_aspect("equal")
    cam = F.interpolate(torch.tensor(normalize(maps["cnn_gradcam"]))[None, None],
                        size=(128, 128), mode="bilinear", align_corners=False)[0, 0].numpy()
    axes[1].imshow(cam, cmap="inferno", alpha=.55, vmin=0, vmax=1)
    axes[2].imshow(normalize(maps["vit_rollout"]), extent=(-.5, 127.5, 127.5, -.5),
                   cmap="inferno", alpha=.55, vmin=0, vmax=1, interpolation="nearest")
    limit = max(float(np.abs(maps[name + "_occlusion"]).max()) for name in ("cnn", "vit")) or .01
    for ax, name in zip(axes[3:], ("cnn", "vit")):
        color_image = ax.imshow(maps[name + "_occlusion"], extent=(-.5, 127.5, 127.5, -.5),
                               cmap="RdBu_r", alpha=.7,
                               norm=TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit), interpolation="nearest")
    if content_rectangle is not None:
        g = content_rectangle
        if any(g[key] for key in ("left", "top", "right", "bottom")):
            for ax in axes:
                ax.add_patch(Rectangle((g["left"] - .5, g["top"] - .5),
                                       g["resized_width"], g["resized_height"],
                                       fill=False, edgecolor="cyan", linewidth=1, linestyle="--", zorder=3))
            axes[0].text(.02, .02, "Cyan: photo bounds", transform=axes[0].transAxes,
                         fontsize=8, color="black", bbox=dict(facecolor="white", alpha=.85, edgecolor="none"))
    axes[4].add_patch(FancyBboxPatch((.66, .045), .325, .39, transform=axes[4].transAxes,
                                    boxstyle="round,pad=0.008", facecolor="white", edgecolor="none", alpha=.92, zorder=4))
    cax = axes[4].inset_axes([.69, .085, .035, .29])
    cax.set_zorder(5)
    bar = fig.colorbar(color_image, cax=cax, ticks=[-limit, 0, limit])
    bar.ax.set_yticklabels([f"{-limit:.3f}", "0", f"+{limit:.3f}"])
    bar.ax.tick_params(labelsize=8, length=2, pad=2)
    bar.ax.set_ylabel("ΔP(cat)", fontsize=8, labelpad=2)
    bar.outline.set_linewidth(.5)
    if caption is not None:
        titles = ("Cached 128 × 128 input", "CNN Grad-CAM: cat margin", "ViT rollout: class agnostic",
                  "CNN patch occlusion", "ViT patch occlusion")
        for ax, title in zip(axes, titles):
            ax.set_title(title, fontsize=10, pad=7)
        fig.suptitle(caption, fontsize=11, y=.985)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def write_csv(path, records):
    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def validate_cache_contract(checkpoint, metadata, allow_cross_preprocessing=False, metadata_sha256=None):
    validate_checkpoint_execution(checkpoint)
    mode = checkpoint_preprocessing(checkpoint)
    protocol = checkpoint.get("training_config", {}).get("protocol", {})
    expected_source = {key: protocol[key] for key in ("dataset", "revision") if key in protocol}
    expected_spec = checkpoint.get("preprocessing_spec")
    if mode == "letterbox" and metadata is None:
        raise ValueError("Full-frame explanations require the actual cache audit/preprocessing spec")
    if expected_source and metadata is None:
        raise ValueError("ImageNet explanations require the actual audited cache provenance")
    if protocol.get("cache_audit_sha256") is not None and metadata_sha256 is None:
        raise ValueError("ImageNet checkpoint requires the actual cache audit hash")
    mismatch = []
    if metadata_sha256 is not None and protocol.get("cache_audit_sha256") is not None and metadata_sha256 != protocol["cache_audit_sha256"]:
        mismatch.append("cache_audit_sha256")
    if metadata is not None:
        for key, value in expected_source.items():
            if metadata.get(key) != value:
                mismatch.append(key)
        if mode == "letterbox" and metadata.get("preprocessing_spec") != expected_spec:
            mismatch.append("preprocessing_spec")
        if mode == "stretch" and not expected_source and checkpoint.get("training_config") and metadata.get("input_preprocessing") == "letterbox":
            mismatch.append("preprocessing_mode")
    if mismatch and not allow_cross_preprocessing:
        raise ValueError("Checkpoint/cache preprocessing contract differs; explicit --allow-cross-preprocessing is only for fixed-checkpoint input controls")
    return {"checkpoint_mode": mode, "expected_source": expected_source, "expected_spec": expected_spec,
            "expected_cache_audit_sha256": protocol.get("cache_audit_sha256"), "supplied_metadata_sha256": metadata_sha256,
            "cache_source": {key: metadata.get(key) for key in ("dataset", "revision", "input_preprocessing", "preprocessing_spec")} if metadata else None,
            "mismatched_fields": mismatch, "explicit_cross_preprocessing_override": bool(mismatch and allow_cross_preprocessing),
            "legacy_no_source_provenance": not bool(expected_source or expected_spec)}


def verify_cache_file(path, metadata):
    records = [record for split in metadata["splits"].values() for record in split["cache_files"]
               if Path(record["path"]).name == path.name]
    if len(records) != 1 or path.stat().st_size != records[0]["bytes"] or sha256(path) != records[0]["sha256"]:
        raise ValueError("Supplied cache file differs from audited bytes")


def cross_domain_evaluate(checkpoint_path, name, images, labels, indices, output, device_name, batch_size,
                          source_metadata=None, allow_cross_preprocessing=False, source_metadata_sha256=None):
    device = choose_device(device_name)
    model, checkpoint = checked_checkpoint(checkpoint_path, name, device)
    input_contract = validate_cache_contract(checkpoint, source_metadata, allow_cross_preprocessing,
                                             metadata_sha256=source_metadata_sha256)
    rows = []
    confusion = torch.zeros((2, 2), dtype=torch.int64)
    with torch.inference_mode(), checkpoint_execution(checkpoint):
        for start in range(0, len(indices), batch_size):
            current = indices[start:start + batch_size]
            logits = model(tensor_from_cache(images, current).to(device))
            scores = logits.softmax(1).cpu()
            require_finite("cross-domain logits/scores", logits, scores)
            predicted = logits.argmax(1).cpu().numpy()
            for index, pred, score in zip(current, predicted, scores[:, 1].numpy()):
                source_label = int(labels[index])
                target = int(source_label in CAT_SOURCE_LABELS)
                confusion[target, int(pred)] += 1
                rows.append({"index": index, "target": target, "prediction": int(pred),
                             "cat_score": float(score), "source_label": source_label})
    path = output / f"cross_domain_{name}_predictions.csv"
    write_csv(path, rows)
    metrics = classification_metrics(confusion)
    metrics["roc_auc"] = binary_roc_auc([r["target"] for r in rows], [r["cat_score"] for r in rows])
    return {"checkpoint": str(Path(checkpoint_path).resolve()), "checkpoint_sha256": sha256(checkpoint_path),
            "checkpoint_epoch": checkpoint.get("epoch"), "device": str(device), "images": len(rows),
            "metrics": metrics, "predictions_csv": path.name, "input_contract": input_contract,
            "scope": "Unmodified supplied cross-domain checkpoint scored on the same provided test indices; no fitting or threshold tuning."}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cnn-checkpoint", type=Path, required=True)
    parser.add_argument("--vit-checkpoint", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--cnn-predictions", type=Path, required=True)
    parser.add_argument("--vit-predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New output directory; existing directories are rejected")
    parser.add_argument("--examples", type=int, default=8)
    parser.add_argument("--fixed-indices", type=Path,
                        help="JSON list of unique cache indices, in fixed order, for paired comparison figures")
    parser.add_argument("--score-tolerance", type=float, default=2e-5)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--explanation-device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--rollout-gelu-approximation", choices=("none", "tanh"), default="none",
                        help="Reconstruction only; must pass unchanged-model logit equivalence. Windows fused CUDA forward uses tanh in the measured build.")
    parser.add_argument("--source-metadata", type=Path, help="Audited cache JSON, required for ImageNet checkpoints and bound to actual input files")
    parser.add_argument("--source-dimensions", type=Path, help="Audited oriented original width,height array for full-frame padding rectangles")
    parser.add_argument("--allow-cross-preprocessing", action="store_true",
                        help="Explicit fixed-checkpoint crop/full-frame input control; all mismatches are recorded")
    parser.add_argument("--cross-domain-cnn-checkpoint", type=Path)
    parser.add_argument("--cross-domain-vit-checkpoint", type=Path)
    parser.add_argument("--cross-domain-device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size for optional cross-domain inference")
    args = parser.parse_args(argv)
    if args.examples < 1 or args.threads < 1 or args.batch_size < 1:
        parser.error("examples, threads, and batch-size must be positive")
    if not np.isfinite(args.score_tolerance) or args.score_tolerance <= 0:
        parser.error("score-tolerance must be positive and finite")
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite existing explanation directory: {args.output}")
    start = time.time()
    torch.set_num_threads(args.threads)
    torch.backends.cuda.matmul.fp32_precision = "ieee"
    torch.backends.cudnn.conv.fp32_precision = "ieee"
    torch.backends.cudnn.benchmark = False
    images, labels = load_cache(args.images, args.labels)
    paths = {name: getattr(args, name + "_checkpoint") for name in ("cnn", "vit")}
    prediction_paths = {name: getattr(args, name + "_predictions") for name in paths}
    predictions = {name: load_predictions(path, labels) for name, path in prediction_paths.items()}
    fixed_selection_hash = sha256(args.fixed_indices) if args.fixed_indices else None
    selected = fixed_indices(predictions, args.fixed_indices) if args.fixed_indices else select_indices(predictions, args.examples)
    explanation_device = choose_device(args.explanation_device)
    loaded = {name: checked_checkpoint(path, name, explanation_device) for name, path in paths.items()}
    models = {name: pair[0] for name, pair in loaded.items()}
    checkpoints = {name: pair[1] for name, pair in loaded.items()}
    checkpoint_hashes = {name: sha256(path) for name, path in paths.items()}
    source_metadata = None
    source_metadata_hash = None
    if args.source_metadata is not None:
        source_metadata = json.loads(args.source_metadata.read_text(encoding="utf-8"))
        source_metadata_hash = sha256(args.source_metadata)
    contracts = {name: validate_cache_contract(checkpoints[name], source_metadata, args.allow_cross_preprocessing,
                                              metadata_sha256=source_metadata_hash) for name in paths}
    if source_metadata is not None:
        verify_cache_file(args.images, source_metadata)
        verify_cache_file(args.labels, source_metadata)
    dimensions = None
    identities = None
    if any(c["checkpoint_mode"] == "letterbox" for c in contracts.values()) or (source_metadata and source_metadata.get("input_preprocessing") == "letterbox"):
        if source_metadata.get("input_preprocessing") == "letterbox":
            validate_full_frame_spec(source_metadata.get("preprocessing_spec"))
            if args.source_dimensions is None:
                raise ValueError("Full-frame input explanations require --source-dimensions")
            verify_cache_file(args.source_dimensions, source_metadata)
            dimensions = np.load(args.source_dimensions, mmap_mode="r", allow_pickle=False)
            if dimensions.shape != (len(images), 2) or dimensions.dtype.kind not in "iu" or not (dimensions > 0).all():
                raise ValueError("Invalid full-frame source dimensions")
            identity_path = args.images.with_name(args.images.name.replace("-images.npy", "-source-identities.npy"))
            verify_cache_file(identity_path, source_metadata)
            identities = np.load(identity_path, mmap_mode="r", allow_pickle=False)
            if identities.shape != (len(images),) or identities.dtype.kind != "S" or (identities == b"").any():
                raise ValueError("Invalid full-frame source identities")
    for name in paths:
        if checkpoints[name].get("execution_semantics", {}).get("gelu_approximation") == "none" and args.rollout_gelu_approximation != "none":
            raise ValueError("Canonical exact-GELU checkpoint requires exact rollout reconstruction")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    evidence, slide_data = [], {}
    max_rollout_error = 0.0
    for index in selected:
        x = tensor_from_cache(images, [index], explanation_device)
        pixels = np.array(images[index], copy=True)
        maps = {}
        with checkpoint_execution(checkpoints["cnn"]):
            cam, cnn_logits = gradcam(models["cnn"], x)
        with checkpoint_execution(checkpoints["vit"]):
            rollout, vit_logits, attention = vit_rollout(models["vit"], x, args.rollout_gelu_approximation)
            normal_vit_logits = predict(models["vit"], x)[0]
        require_finite(f"Grad-CAM, rollout, native/instrumented logits and attention at index {index}",
                       cam, cnn_logits, rollout, vit_logits, normal_vit_logits, attention)
        rollout_error = float((vit_logits - normal_vit_logits).abs().max())
        if not np.isfinite(rollout_error) or rollout_error > 2e-5:
            raise RuntimeError(f"Instrumented ViT forward is not equivalent at cache index {index}: {rollout_error}")
        max_rollout_error = max(max_rollout_error, rollout_error)
        maps.update(cnn_gradcam=cam, vit_rollout=rollout)
        row = {"index": index, "source_label": int(labels[index]),
               "target": int(int(labels[index]) in CAT_SOURCE_LABELS),
               "input_pixel_sha256": hashlib.sha256(pixels.tobytes()).hexdigest(),
               "rollout_max_logit_abs_error": rollout_error,
               "cnn_gradcam_all_zero": bool(np.max(cam) <= 0)}
        if identities is not None:
            row["source_identity"] = identities[index].decode("ascii")
        row["content_rectangle_and_padding"] = letterbox_geometry(*map(int, dimensions[index])) if dimensions is not None else None
        for name in paths:
            with checkpoint_execution(checkpoints[name]):
                score_map, margin_map, logits = occlusion(models[name], x)
            require_finite(f"{name} occlusion maps/logits at index {index}", score_map, margin_map, logits)
            live_score = float(logits.softmax(1)[0, 1])
            require_finite(f"{name} live score at index {index}", live_score)
            saved = predictions[name][index]
            live_prediction = int(logits.argmax(1)[0])
            if live_prediction != saved["prediction"]:
                raise RuntimeError(f"Saved prediction disagrees with replayed raw-logit argmax for {name} index {index}: saved={saved['prediction']}, live={live_prediction}. A rounded softmax score alone cannot resolve this boundary.")
            score_error = abs(live_score - saved["cat_score"])
            if not np.isfinite(score_error) or score_error > args.score_tolerance:
                raise RuntimeError(f"Checkpoint/cache/prediction mismatch for {name} index {index}: |ΔP(cat)|={score_error}")
            if name == "cnn":
                torch.testing.assert_close(cnn_logits, logits, atol=2e-5, rtol=1e-5)
            maps[name + "_occlusion"] = score_map
            maps[name + "_occlusion_margin"] = margin_map
            row.update({name + "_category": outcome(saved), name + "_saved_prediction": saved["prediction"],
                        name + "_live_prediction": live_prediction,
                        name + "_csv_softmax_boundary_case": saved["csv_softmax_boundary_case"],
                        name + "_csv_score_prediction_rounding_mismatch": saved["csv_score_prediction_rounding_mismatch"],
                        name + "_saved_cat_score": saved["cat_score"],
                        name + "_live_cat_score": live_score, name + "_score_abs_error": score_error})
        stem = f"example_{index:08d}"
        row["figure"] = stem + ".png"
        row["arrays"] = stem + ".npz"
        exported_geometry = {}
        if dimensions is not None:
            g = row["content_rectangle_and_padding"]
            exported_geometry = {"source_dimensions_wh": np.asarray(dimensions[index], dtype=np.int32),
                                 "content_rect_xyxy": np.array([g["left"], g["top"], g["left"] + g["resized_width"], g["top"] + g["resized_height"]], dtype=np.int32),
                                 "padding_ltrb": np.array([g["left"], g["top"], g["right"], g["bottom"]], dtype=np.int32)}
        np.savez_compressed(output / row["arrays"], **maps, input_rgb_uint8=pixels,
                            source_label=np.int64(labels[index]), binary_target=np.int64(row["target"]),
                            vit_attention=np.asarray(attention), **exported_geometry)
        caption = (f"Cache index {index} · source class {int(labels[index])} · binary truth {row['target']} · "
                   f"CNN P(cat) {row['cnn_live_cat_score']:.3f} ({row['cnn_category']}) · "
                   f"ViT {row['vit_live_cat_score']:.3f} ({row['vit_category']})")
        figure(pixels, maps, output / row["figure"], caption, row["content_rectangle_and_padding"])
        evidence.append(row)
        slide_data[index] = (pixels, maps)
        print(f"Explained cache index {index} ({len(evidence)}/{len(selected)})", flush=True)
    slide_cases = []
    for wanted in ([None] * min(2, len(selected)) if args.fixed_indices else ("FP", "FN")):
        if args.fixed_indices:
            index = selected[len(slide_cases) % len(selected)]
        else:
            ranked = sorted(selected, key=lambda index: (
                -sum(outcome(predictions[name][index]) == wanted for name in paths), index))
            ranked = [index for index in ranked if index not in [r["index"] for r in slide_cases]] or ranked
            index = ranked[0]
        filename = f"slide_case{len(slide_cases) + 1}.png"
        pixels, maps = slide_data[index]
        geometry = letterbox_geometry(*map(int, dimensions[index])) if dimensions is not None else None
        figure(pixels, maps, output / filename, content_rectangle=geometry)
        slide_cases.append({"file": filename, "index": index, "preferred_outcome": wanted,
                            "cnn_category": outcome(predictions["cnn"][index]),
                            "vit_category": outcome(predictions["vit"][index]),
                            "preferred_outcome_available": any(outcome(predictions[n][index]) == wanted for n in paths)})
    write_csv(output / "selected_examples.csv", evidence)
    cross_domain = {}
    for name in paths:
        path = getattr(args, "cross_domain_" + name + "_checkpoint")
        if path is not None:
            cross_domain[name] = cross_domain_evaluate(path, name, images, labels,
                                                       sorted(predictions[name]), output,
                                                       args.cross_domain_device, args.batch_size,
                                                       source_metadata, args.allow_cross_preprocessing,
                                                       source_metadata_sha256=source_metadata_hash)
    if any(sha256(path) != checkpoint_hashes[name] for name, path in paths.items()):
        raise RuntimeError("A supplied checkpoint changed during explanation")
    if args.fixed_indices and sha256(args.fixed_indices) != fixed_selection_hash:
        raise RuntimeError("Fixed comparison index list changed during explanation")
    result = {
        "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "device_for_explanations": str(explanation_device), "torch_version": str(torch.__version__),
        "numerical_precision": "FP32; CUDA matrix multiplication and cuDNN convolution use IEEE precision; no autocast",
        "cache": {"images": str(args.images.resolve()), "labels": str(args.labels.resolve()),
                  "shape": list(images.shape), "image_dtype": str(images.dtype), "label_dtype": str(labels.dtype),
                  "comparison_prediction_rows": len(predictions["cnn"]),
                  "source_metadata": source_metadata,
                  "source_metadata_sha256": source_metadata_hash,
                  "scope": "Actual cached 128x128 RGB inputs; full-frame caches retain the entire resized photo with padding. Original full-resolution source files are separate."},
        "binary_task": {"positive_source_classes_zero_based": list(CAT_SOURCE_LABELS),
                        "negative_scope": "Other ImageNet source classes; not independently verified absence of domestic cats in the scene.",
                        "decision_rule": "argmax of raw [not_cat, cat] logits; exact raw-logit ties select not_cat. Stored P(cat)=0.5 can be rounded and does not establish a raw-logit tie.",
                        "class_to_idx": CLASS_TO_IDX},
        "checkpoints": {name: {"path": str(path.resolve()), "sha256": checkpoint_hashes[name],
                                "epoch": checkpoints[name].get("epoch"), "model_config": checkpoints[name]["model_config"]}
                        for name, path in paths.items()},
        "prediction_csv_sha256": {name: sha256(path) for name, path in prediction_paths.items()},
        "checkpoint_cache_contracts": contracts,
        "execution_semantics": {name: checkpoints[name].get("execution_semantics", "historical default") for name in paths},
        "selection": ("Explicit fixed cache indices, in supplied order; reuse this list for paired input/checkpoint controls. Illustrative, not a prevalence sample."
                      if args.fixed_indices else "Ascending cache indices; cover each available CNN/ViT TP,TN,FP,FN outcome, then fill to requested count. Deliberately illustrative, not a prevalence sample."),
        "fixed_indices_file_sha256": fixed_selection_hash,
        "selected_cache_indices_in_order": selected,
        "columns_left_to_right": ["cached input", "CNN Grad-CAM", "ViT attention rollout", "CNN signed patch occlusion", "ViT signed patch occlusion"],
        "methods": {"preprocessing": "uint8 RGB /255, then the existing ImageNet mean/std normalization; no extra crop or resize",
                    "gradcam": "Positive Grad-CAM at final CNN feature grid, targeting cat logit minus not_cat logit; per-image scaled for display; negative evidence clipped.",
                    "rollout": "Class-agnostic mean-head attention + residual identity, row-normalized and composed across all four layers; CLS-to-patches. Ignores signed feature transformations and MLP attribution.",
                    "rollout_gelu_approximation": args.rollout_gelu_approximation,
                    "rollout_numeric_scope": "Only the instrumented reconstruction selects this GELU formula; original model, checkpoint, test predictions and training are unchanged. Every example must match untouched native forward within the original logit tolerance.",
                    "occlusion": "Replace one of all 64 non-overlapping 16 x 16 patches by fixed normalized zero (mean RGB). Signed original P(cat) minus masked P(cat); red lowers, blue raises cat score. Both models share symmetric scale within each figure.",
                    "probabilities": "Softmax scores are uncalibrated; a visual map is not proof of semantic recognition or a complete causal explanation."},
        "padding_display": "Dashed cyan rectangle marks resized photo bounds in full-frame figures; outside is fixed padding, not source-image content. Padding responses are not object localization.",
        "equivalence": {"rollout_max_logit_abs_error": max_rollout_error, "rollout_logit_tolerance": 2e-5,
                        "prediction_score_tolerance": args.score_tolerance,
                        "csv_softmax_rounding_boundary": {"lower_inclusive": SOFTMAX_BOUNDARY_LOWER,
                                                          "upper_inclusive": SOFTMAX_BOUNDARY_UPPER,
                                                          "scope": "Two adjacent representable float32 values on each side of 0.5. A score/prediction disagreement is accepted only here; selected examples must still match replayed raw-logit argmax."},
                        "csv_boundary_cases": {name: {"count": sum(row["csv_softmax_boundary_case"] for row in predictions[name].values()),
                                                       "indices": [index for index, row in sorted(predictions[name].items()) if row["csv_softmax_boundary_case"]],
                                                       "score_prediction_mismatch_count": sum(row["csv_score_prediction_rounding_mismatch"] for row in predictions[name].values()),
                                                       "selected_verified_count": sum(row[name + "_csv_softmax_boundary_case"] for row in evidence)}
                                               for name in paths},
                        "saved_live_prediction_disagreements_on_examples": {name: sum(row[name + "_saved_prediction"] != row[name + "_live_prediction"] for row in evidence) for name in paths}},
        "selected_examples": evidence, "slide_cases": slide_cases, "cross_domain": cross_domain,
        "limitations": ["Selected successes/errors do not estimate population behavior frequencies.",
                        "Masking changes the input distribution and can introduce artificial edge effects.",
                        "Color scales are display normalized; Grad-CAM and rollout scales are not absolute or comparable across examples.",
                        "No object-boundary localization metric, calibration study, or new training is performed.",
                        "Post-hoc inspection reuses test data; future tuning needs an independent final holdout."],
        "elapsed_seconds": time.time() - start,
    }
    (output / "methods_and_equivalence.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    lines = ["# Explanations of the cached ImageNet test inputs", "",
             "This is analysis of saved checkpoints. Figures show actual cached 128 x 128 inputs. A full-frame cache retains the entire resized photo with padding; original full-resolution files are separate. Cyan dashed rectangles mark photo bounds, with padding outside.", "",
             "Five panels: actual cached input; CNN Grad-CAM of the cat-minus-noncat margin; **class-agnostic** ViT rollout; signed CNN occlusion; signed ViT occlusion.", "",
             "Red occlusion means replacing that 16 x 16 patch by fixed mean RGB lowers P(cat); blue means it raises P(cat). Scores are uncalibrated. Bright attention is not automatically positive cat evidence. Masking can create artifacts.", "",
             ("Domestic-cat source labels 281–285 are positive. Other source labels are class negatives, not verified absence of cats in the scene. "
              + ("The supplied fixed list controls selection and order." if args.fixed_indices else "The selection intentionally spans available successes/failures.")
              + " This is not a representative prevalence sample."), "",
             "Decisions use argmax of raw logits; exact raw-logit ties select non-cat. A stored softmax P(cat)=0.5 can be rounded from unequal logits. CSV boundary rows are flagged within two adjacent float32 values of 0.5, and selected saved predictions must match live raw-logit argmax. All-zero CNN Grad-CAM maps are explicitly flagged rather than displayed as meaningful localization.", "",
             "See selected_examples.csv and methods_and_equivalence.json for exact index/source-label/score/provenance checks. Paired NPZs retain actual input pixels, numeric grids and all heads' attention.", "",
             "Slide figures contain five equal square columns with no baked-in narrative labels. Their indices/outcomes are recorded in the JSON; if a requested FP/FN outcome does not exist, that is explicitly recorded.", ""]
    for row in evidence:
        lines += [f"## Cache index {row['index']} · source class {row['source_label']}", "", f"![Matched model explanations]({row['figure']})", ""]
    (output / "README.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"output": str(output), "examples": len(evidence),
                      "rollout_max_logit_abs_error": max_rollout_error, "elapsed_seconds": time.time() - start}, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
