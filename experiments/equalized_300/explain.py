"""Replay one completed run and produce matched, numeric checkpoint explanations."""

import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
import torch

from models.execution import EXACT_GELU, execution_policy
from .data import SharedData, read, save, sha
from .models import ARCHITECTURES, make_model
from .worker import awake, evaluate, host_lock

PATCH_PIXELS = 16
REPLAY_ATOL = 2e-5
TRANSFORMERS = {"vit128", "vit256", "convstem_vit128", "deit_tiny"}
CHECKPOINTS = {"selected_best": "best.pt", "epoch_300": "model-e0300.pt"}


def checked_logits(logits, batch):
    if logits.shape != (batch, 2) or logits.dtype != torch.float32 or not torch.isfinite(logits).all():
        raise ValueError("Expected finite FP32 two-class raw logits")
    return logits


def parity(expected, actual, atol=REPLAY_ATOL):
    checked_logits(expected, len(expected))
    checked_logits(actual, len(expected))
    error = float((expected - actual).abs().max())
    disagreements = int((expected.argmax(1) != actual.argmax(1)).sum())
    if error > atol or disagreements:
        raise ValueError(f"Replay differs: max logit error={error:.8g}, disagreements={disagreements}")
    return {"max_logit_error": error, "argmax_disagreements": disagreements}


@torch.inference_mode()
def patch_occlusion(model, x, raw_logits, batch_size=16):
    if x.ndim != 4 or x.shape[0] != 1 or any(d % PATCH_PIXELS for d in x.shape[-2:]):
        raise ValueError("Occlusion needs one full image tiled by 16-pixel windows")
    height, width = (d // PATCH_PIXELS for d in x.shape[-2:])
    baseline = raw_logits.softmax(1)[0, 1]
    masked = []
    for start in range(0, height * width, batch_size):
        indices = range(start, min(start + batch_size, height * width))
        variants = x.repeat(len(indices), 1, 1, 1).contiguous(memory_format=torch.channels_last)
        for position, patch in enumerate(indices):
            row, column = divmod(patch, width)
            r, c = row * PATCH_PIXELS, column * PATCH_PIXELS
            variants[position, :, r:r + PATCH_PIXELS, c:c + PATCH_PIXELS] = 0
        masked.append(checked_logits(model(variants), len(indices)))
    masked = torch.cat(masked)
    scores = masked.softmax(1)[:, 1]
    return (baseline - scores).reshape(height, width), masked.reshape(height, width, 2)


def gradcam(model, architecture, x):
    layer_name = "stages" if architecture == "resnet18_half" else "features"
    seen = []
    layer = model.get_submodule(layer_name)
    handle = layer.register_forward_hook(lambda _m, _inputs, value: seen.append(value))
    try:
        with torch.enable_grad():
            logits = checked_logits(model(x.detach().requires_grad_(True)), len(x))
            if len(seen) != 1 or seen[0].ndim != 4:
                raise ValueError(f"{layer_name} did not produce one spatial activation")
            features = seen[0]
            margin = (logits[:, 1] - logits[:, 0]).sum()
            derivative, = torch.autograd.grad(margin, features)
            heat = (features * derivative.mean(dim=(2, 3), keepdim=True)).sum(1).relu().detach()
            return heat, logits.detach(), layer_name
    finally:
        handle.remove()


def combine_attention(attention, grid):
    if not attention:
        raise ValueError("No attention matrices captured")
    tokens = 1 + grid * grid
    identity = torch.eye(tokens, dtype=torch.float32, device=attention[0].device)
    total = identity
    for weights in attention:
        if (weights.ndim != 4 or weights.shape[-2:] != (tokens, tokens)
                or not torch.isfinite(weights).all() or (weights < 0).any()
                or not torch.allclose(weights.sum(-1), torch.ones_like(weights[..., 0]), atol=2e-5, rtol=0)):
            raise ValueError("Bad attention tensor or unnormalized rows")
        average = weights.mean(1) + identity
        total = (average / average.sum(-1, keepdim=True)) @ total
    heat = total[:, 0, 1:]
    return (heat / heat.sum(1, keepdim=True)).reshape(-1, grid, grid)


@torch.inference_mode()
def rollout(model, architecture, x):
    attention = []
    if architecture == "deit_tiny":
        with ExitStack() as stack:
            for block in model.blocks:
                if block.attn.fused_attn:
                    raise ValueError("DeiT rollout requires unfused native attention")
                hook = block.attn.attn_drop.register_forward_hook(
                    lambda _m, _inputs, value: attention.append(value))
                stack.callback(hook.remove)
            logits = checked_logits(model(x), len(x))
        if len(attention) != len(model.blocks) or model.num_prefix_tokens != 1:
            raise ValueError("Could not capture every DeiT attention layer")
        return combine_attention(attention, model.patch_embed.grid_size[0]), logits

    patches = model.patch_embedding(x)
    if patches.shape[-2] != patches.shape[-1]:
        raise ValueError("Expected a square patch grid")
    tokens = torch.cat((model.class_token.expand(len(x), -1, -1),
                        patches.flatten(2).transpose(1, 2)), 1)
    tokens = model.embedding_dropout(tokens + model.position_embedding)
    for block in model.encoder:
        if not block.norm_first:
            raise ValueError("Rollout expects pre-normalized transformer blocks")
        normalized = block.norm1(tokens)
        output, weights = block.self_attn(normalized, normalized, normalized, need_weights=True,
                                          average_attn_weights=False)
        tokens = tokens + block.dropout1(output)
        hidden = block.linear1(block.norm2(tokens))
        tokens = tokens + block.dropout2(block.linear2(block.dropout(block.activation(hidden))))
        attention.append(weights)
    logits = checked_logits(model.head(model.norm(tokens[:, 0])), len(x))
    return combine_attention(attention, patches.shape[-1]), logits


def map_flags(maps):
    flat = maps.reshape(len(maps), -1)
    finite = np.isfinite(flat).all(axis=1)
    if not finite.all():
        raise ValueError("Nonfinite explanation values")
    return {"nonfinite": (~finite).tolist(), "constant": (np.ptp(flat, axis=1) <= 1e-12).tolist()}


def freeze_inputs(data, sample_path):
    sample = read(sample_path)
    if sample["cache_receipt_sha256"] != sha(data.folder / "receipt.json"):
        raise ValueError("Sample and loaded cache differ")
    examples = sample["examples"]
    ids = np.asarray([entry["raw_id"] for entry in examples], dtype=np.int64)
    if len(ids) != 16 or len(np.unique(ids)) != 16 or not np.isin(ids, data.tune_ids).all():
        raise ValueError("Sample must be the frozen 16 tuning photos")
    location = np.searchsorted(data.ids, ids)
    images = data.images[torch.as_tensor(location, device=data.device)].cpu().numpy()
    bounds = np.asarray([entry["content_bounds_xyxy"] for entry in examples], dtype=np.int64)
    for i, (entry, image) in enumerate(zip(examples, images, strict=True)):
        x0, y0, x1, y1 = bounds[i]
        if (not (0 <= x0 < x1 <= 224 and 0 <= y0 < y1 <= 224) or
                data.classes[location[i]] != entry["source_label"] or
                hashlib.sha256(image.tobytes()).hexdigest() != entry["prepared_sha256"]):
            raise ValueError(f"Frozen example does not match: {entry['raw_id']}")
    return ids, location, images, bounds


def replay(data, model, run, look, result, stage):
    name = look["prediction_path"]
    original_path = run / name
    if (name != f"predictions-e{look['epoch']:04d}.npz"
            or sha(original_path) != look["prediction_sha256"]
            or result["files_sha256"][name] != look["prediction_sha256"]):
        raise ValueError("Saved raw predictions failed the result binding")
    path = stage / "full_replay.npz"
    metrics = evaluate(model, data, path)
    with np.load(original_path, allow_pickle=False) as original, np.load(path, allow_pickle=False) as fresh:
        if not all(np.array_equal(original[key], fresh[key])
                   for key in ("raw_ids", "source_labels", "targets", "predictions")):
            raise ValueError("Full validation replay changed identity, labels or decisions")
        if not np.array_equal(fresh["raw_ids"], data.tune_ids) or len(data.tune_ids) != 5996:
            raise ValueError("Full replay coverage failed")
        numeric = parity(torch.from_numpy(original["logits"]), torch.from_numpy(fresh["logits"]))
        score_error = float(np.abs(original["scores"] - fresh["scores"]).max())
        if not np.isfinite(score_error) or score_error > 1e-5:
            raise ValueError("Full replay probability comparison failed")
        if abs(metrics["balanced_accuracy"] - look["metrics"]["balanced_accuracy"]) > 1e-12:
            raise ValueError("Full replay changed balanced accuracy")
        proof = {**numeric, "rows": 5996, "batches": 94, "last_batch": 44,
                 "dtype": "float32", "device": str(data.device), "max_score_error": score_error,
                 "original_prediction_sha256": sha(original_path), "replay_sha256": sha(path),
                 "balanced_accuracy": metrics["balanced_accuracy"]}
        return fresh["logits"].copy(), proof


def explain(run, data, sample, destination):
    result = read(run / "result.json")
    cfg = result["config"]
    architecture = cfg["architecture"]
    if (architecture not in ARCHITECTURES or result["complete"] is not True or result["trained_epochs"] != 300
            or run.name != cfg["name"] or not result["no_confirmation_or_official_test_access"]):
        raise ValueError("Expected a complete frozen 300-epoch cell")
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    data.select(cfg["train_size"])
    ids, loc, pixels, bounds = freeze_inputs(data, sample)
    replay_rows = {int(row): pos for pos, row in enumerate(data.tune_ids)}
    stages = Path(tempfile.mkdtemp(prefix=".explain-", dir=destination.parent))
    for checkpoint_kind, filename in CHECKPOINTS.items():
        stage = stages / checkpoint_kind
        stage.mkdir()
        epoch = result["best"]["epoch"] if checkpoint_kind == "selected_best" else 300
        look, = (row for row in result["looks"] if row["epoch"] == epoch)
        path = run / filename
        digest = sha(path)
        if digest != result["files_sha256"][filename]:
            raise ValueError("Checkpoint hash does not match result")
        # New-worker metadata contains PyTorch's string-like TorchVersion.
        # Permit that benign metadata type while keeping the weights-only
        # loader; the checkpoint's byte hash was verified immediately above.
        with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if checkpoint["epoch"] != epoch or checkpoint["config"] != cfg:
            raise ValueError("Checkpoint epoch or configuration does not match result")
        model = make_model(architecture).to(data.device, memory_format=torch.channels_last)
        model.load_state_dict(checkpoint["model"], strict=True)
        model.eval()
        with execution_policy(EXACT_GELU):
            logits, replay_proof = replay(data, model, run, look, result, stage)
            raw, spatial, occlusions, masked_logits, precision = [], [], [], [], []
            layer = None
            for raw_id, position in zip(ids, loc, strict=True):
                x, _ = data.batch([position])
                with torch.no_grad():
                    ordinary = checked_logits(model(x), 1)
                row = replay_rows[int(raw_id)]
                expected = torch.as_tensor(logits[row:row + 1], device=data.device)
                map_input = x
                selected = slice(0, 1)
                parity_detail = {}
                singleton_error = float((expected - ordinary).abs().max())
                if singleton_error > REPLAY_ATOL:
                    if not torch.equal(expected.argmax(1), ordinary.argmax(1)):
                        raise ValueError("Single-image execution changes the replay decision")
                    # CUDA kernels can differ by input batch shape. Reuse the exact
                    # unmodified validation batch when the singleton is out of tolerance.
                    batch_start = row // 64 * 64
                    batch_offset = row - batch_start
                    if data.tune_loc[row] != position:
                        raise ValueError("Explanation row does not match the validation batch")
                    map_input, _ = data.batch(data.tune_loc[batch_start:batch_start + 64])
                    selected = slice(batch_offset, batch_offset + 1)
                    with torch.inference_mode():
                        ordinary = checked_logits(model(map_input), len(map_input))[selected]
                    parity_detail = {"singleton_max_logit_error": singleton_error,
                                     "singleton_argmax_disagreements": 0,
                                     "explanation_batch_size": len(map_input),
                                     "explanation_batch_row": batch_offset}
                batch_parity = parity(expected, ordinary)
                if architecture in TRANSFORMERS:
                    heat, instrumented = rollout(model, architecture, map_input)
                    method = "class-agnostic attention rollout"
                else:
                    heat, instrumented, layer = gradcam(model, architecture, map_input)
                    method = "cat-margin Grad-CAM"
                tool_parity = parity(ordinary, instrumented[selected])
                drop, changed = patch_occlusion(model, x, ordinary)
                precision.append({"batch_shape_parity": batch_parity,
                                  "instrumentation_parity": tool_parity, **parity_detail})
                raw.append(ordinary.cpu().numpy()[0])
                spatial.append(heat[selected].cpu().numpy()[0])
                occlusions.append(drop.cpu().numpy())
                masked_logits.append(changed.cpu().numpy())
        arrays = {"prepared_uint8_nchw": pixels, "raw_ids": ids, "source_labels": data.classes[loc],
                  "content_bounds_xyxy": bounds, "logits": np.stack(raw), "occlusion_delta_p_cat": np.stack(occlusions),
                  "model_specific_map": np.stack(spatial), "occluded_logits": np.stack(masked_logits)}
        scores = torch.from_numpy(arrays["logits"]).softmax(1)[:, 1].numpy()
        arrays.update(score_cat=scores, predictions=arrays["logits"].argmax(1))
        np.savez_compressed(stage / "maps.npz", **arrays)
        receipt = {"schema": "equalized-300-checkpoint-explanations-v1", "complete": True, "run": run.name,
                   "architecture": architecture, "checkpoint_kind": checkpoint_kind,
                   "checkpoint_sha256": digest, "epoch": epoch, "result_sha256": sha(run / "result.json"),
                   "sample_sha256": sha(sample), "method": method, "spatial_target": layer,
                   "occlusion": {"patch_pixels": [16, 16], "grid": [14, 14],
                                 "replacement_rgb_unit": [.485, .456, .406],
                                 "sign": "original P(cat) minus occluded P(cat)"},
                   "maps_sha256": sha(stage / "maps.npz"), "full_replay": replay_proof,
                   "sample_logits_parity": precision, "raw_ids": ids.tolist(),
                   "scores_cat": scores.tolist(), "predictions": arrays["predictions"].tolist(),
                   "map_flags": {method: map_flags(arrays["model_specific_map"]),
                                 "occlusion": map_flags(arrays["occlusion_delta_p_cat"])},
                   "source_sha256": sha(Path(__file__))}
        save(stage / "receipt.json", receipt)
        print(json.dumps({"run": run.name, "checkpoint": checkpoint_kind, "full_replay": replay_proof}), flush=True)
    stages.rename(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--sample", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True, nargs="+")
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--host", choices=("windows", "mac"), required=True)
    args = parser.parse_args()
    device = torch.device("cuda" if args.host == "windows" else "mps")
    if ((device.type == "cuda" and not torch.cuda.is_available()) or
            (device.type == "mps" and not torch.backends.mps.is_available())):
        parser.error(f"Required {device.type} accelerator unavailable")
    with host_lock(args.work, args.host), awake(device):
        data = SharedData(args.cache, device)
        for run in args.run:
            out = args.work / "explanations" / run.name
            if out.exists():
                for kind in CHECKPOINTS:
                    folder = out / kind
                    receipt = read(folder / "receipt.json")
                    if (not receipt["complete"] or sha(folder / "maps.npz") != receipt["maps_sha256"]
                            or sha(folder / "full_replay.npz") != receipt["full_replay"]["replay_sha256"]
                            or sha(run / "result.json") != receipt["result_sha256"]
                            or sha(args.sample) != receipt["sample_sha256"]):
                        raise ValueError(f"Completed output does not validate: {folder}")
                continue
            explain(run, data, args.sample, out)


if __name__ == "__main__":
    main()
