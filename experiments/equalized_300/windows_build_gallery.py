"""Bind each pair of model maps and render a readable, fixed-order gallery."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .data import read, save, sha

KINDS = ("selected_best", "epoch_300")
OFF_WHITE = (248, 249, 250)
INK = (26, 37, 53)
SIGNED_LIMIT = .25
SIGNED_SOFTENING = .01
SIGNED_STOPS = ((49, 91, 164), (245, 247, 249), (171, 37, 62))
SPATIAL_STOPS = ((32, 19, 70), (178, 49, 91), (255, 242, 145))
TILE = 140
GAP = 8
CARD_W = 3 * TILE + 2 * GAP


def colorize(values, stops):
    levels = np.asarray(stops)
    inputs = np.linspace(0., 1., len(levels))
    return np.stack([np.interp(values, inputs, channel) for channel in levels.T], axis=-1)


def photo_with_bounds(photo, coords):
    image = Image.fromarray(photo.transpose(1, 2, 0)).resize((TILE, TILE), Image.Resampling.BICUBIC)
    draw = ImageDraw.Draw(image)
    b = np.asarray(coords) * (TILE - 1) / 224
    draw.rectangle(tuple(b), outline=(35, 230, 210), width=1)
    return image


def render_map(photo, coords, signal, signed, constant):
    background = photo_with_bounds(photo, coords)
    if constant:
        return background
    if signed:
        ratio = np.arcsinh(np.clip(signal, -SIGNED_LIMIT, SIGNED_LIMIT) / SIGNED_SOFTENING)
        ratio /= np.arcsinh(SIGNED_LIMIT / SIGNED_SOFTENING)
        color = colorize((ratio + 1.) / 2., SIGNED_STOPS)
        alpha = np.sqrt(np.abs(ratio)) * .80
        filter_mode = Image.Resampling.NEAREST
    else:
        ratio = (signal - signal.min()) / np.ptp(signal)
        color = colorize(ratio, SPATIAL_STOPS)
        alpha = ratio * .74
        filter_mode = Image.Resampling.BILINEAR
    rgba = np.concatenate((color, (alpha * 255.)[..., None]), axis=2).astype(np.uint8)
    mask = Image.fromarray(rgba).resize(background.size, filter_mode)
    background.paste(mask, mask=mask.getchannel("A"))
    # Restore the photo content boundary above the overlay.
    draw = ImageDraw.Draw(background)
    b = np.asarray(coords) * (TILE - 1) / 224
    draw.rectangle(tuple(b), outline=(35, 230, 210), width=1)
    return background


def render(receipt, maps, examples, destination):
    font = ImageFont.load_default(size=16)
    small = ImageFont.load_default(size=13)
    title = ImageFont.load_default(size=26)
    width = 2 * CARD_W + 72
    height = 137 + 8 * 209
    canvas = Image.new("RGB", (width, height), OFF_WHITE)
    draw = ImageDraw.Draw(canvas)
    draw.text((24, 18), f'{receipt["run"]}  |  {receipt["checkpoint_kind"].replace("_", " ")}',
              font=title, fill=INK)
    draw.text((24, 51), f'Epoch {receipt["epoch"]} | Cyan outline = photo bounds | P(cat) is a model score',
              font=font, fill=INK)
    draw.text((24, 76), "Occlusion: original minus masked P(cat). Blue = masking raises the score. Red = masking lowers it.",
              font=small, fill=INK)
    ramp = colorize(np.tile(np.linspace(0., 1., 169), (10, 1)), SIGNED_STOPS).astype(np.uint8)
    canvas.paste(Image.fromarray(ramp), (139, 104))
    draw.text((24, 101), "Delta P(cat)  -0.25", font=small, fill=INK)
    draw.text((314, 101), "+0.25   |   Nonlinear color scale; clipped ends   |   Model map scaled per image", font=small, fill=INK)
    method = receipt["method"]
    for index, example in enumerate(examples):
        x, y = 24 + (index % 2) * (CARD_W + 24), 137 + (index // 2) * 209
        prediction = "cat" if maps["predictions"][index] else "non-cat"
        draw.text((x, y), f'Label: {example["stratum"]} #{example["raw_id"]}  |  Pred: {prediction}  |  '
                          f'P(cat) {maps["score_cat"][index]:.4f}', font=font, fill=INK)
        pixels, bounds = maps["prepared_uint8_nchw"][index], maps["content_bounds_xyxy"][index]
        flags = receipt["map_flags"]
        tiles = [
            (photo_with_bounds(pixels, bounds), "Prepared 224 px input"),
            (render_map(pixels, bounds, maps["occlusion_delta_p_cat"][index], True, flags["occlusion"]["constant"][index]),
             "Signed patch occlusion"),
            (render_map(pixels, bounds, maps["model_specific_map"][index], False, flags[method]["constant"][index]), method),
        ]
        for column, (image, label) in enumerate(tiles):
            left = x + column * (TILE + GAP)
            canvas.paste(image, (left, y + 25))
            if column and flags["occlusion" if column == 1 else method]["constant"][index]:
                draw.rectangle((left + 1, y + 143, left + TILE - 1, y + 164), fill=OFF_WHITE)
                draw.text((left + 4, y + 146), "Constant map", font=small, fill=INK)
            if label == "class-agnostic attention rollout":
                label = "Attention rollout\n(class agnostic)"
            draw.multiline_text((left, y + TILE + 29), label, font=small, fill=INK, spacing=1)
    canvas.save(destination, quality=91, optimize=True)


def validate(directory, sample_path):
    receipt = read(directory / "receipt.json")
    if (receipt["complete"] is not True or receipt["sample_sha256"] != sha(sample_path)
            or receipt["maps_sha256"] != sha(directory / "maps.npz")
            or receipt["full_replay"]["replay_sha256"] != sha(directory / "full_replay.npz")
            or receipt["full_replay"]["rows"] != 5996 or receipt["full_replay"]["argmax_disagreements"] != 0):
        raise ValueError(f"Direct result or replay binding failed: {directory}")
    with np.load(directory / "maps.npz", allow_pickle=False) as source:
        maps = {key: source[key] for key in source.files}
    examples = read(sample_path)["examples"]
    expected_ids = [entry["raw_id"] for entry in examples]
    expected_labels = [entry["source_label"] for entry in examples]
    expected_bounds = [entry["content_bounds_xyxy"] for entry in examples]
    if (maps["raw_ids"].tolist() != expected_ids or maps["source_labels"].tolist() != expected_labels
            or maps["content_bounds_xyxy"].tolist() != expected_bounds
            or [hashlib.sha256(p.tobytes()).hexdigest() for p in maps["prepared_uint8_nchw"]]
            != [entry["prepared_sha256"] for entry in examples]):
        raise ValueError("Maps differ from frozen example inputs")
    for key in ("logits", "occluded_logits", "occlusion_delta_p_cat", "model_specific_map", "score_cat"):
        if maps[key].dtype != np.float32 or not np.isfinite(maps[key]).all():
            raise ValueError(f"Map/logit validity: {key}")
    if (maps["occlusion_delta_p_cat"].shape != (16, 14, 14)
            or maps["occluded_logits"].shape != (16, 14, 14, 2)
            or maps["logits"].shape != (16, 2) or receipt["raw_ids"] != expected_ids
            or maps["predictions"].tolist() != maps["logits"].argmax(axis=1).tolist()
            or maps["score_cat"].tolist() != receipt["scores_cat"]
            or maps["predictions"].tolist() != receipt["predictions"]):
        raise ValueError("Map/logit shapes or saved scores/decisions changed")
    def cat_score(logits):
        stable = logits.astype(np.float64) - logits.max(axis=-1, keepdims=True)
        exp = np.exp(stable)
        return exp[..., 1] / exp.sum(axis=-1)
    drop = cat_score(maps["logits"])[:, None, None] - cat_score(maps["occluded_logits"])
    if (not np.allclose(drop, maps["occlusion_delta_p_cat"], atol=1e-6, rtol=0)
            or not np.allclose(cat_score(maps["logits"]), maps["score_cat"], atol=1e-6, rtol=0)):
        raise ValueError("Raw logits cannot reconstruct saved probabilities and signed maps")
    return receipt, maps, examples


def export(root, sample, output):
    output.mkdir(parents=True, exist_ok=True)
    index = []
    for run in sorted(p for p in root.iterdir() if p.is_dir()):
        for kind in KINDS:
            source = run / kind
            receipt, maps, examples = validate(source, sample)
            if receipt["run"] != run.name or receipt["checkpoint_kind"] != kind:
                raise ValueError("Wrong run or checkpoint kind")
            name = f"{run.name}_{kind}"
            jpg = output / f"{name}.jpg"
            packed = output / f"{name}.npz"
            binding = output / f"{name}.json"
            render(receipt, maps, examples, jpg)
            pixels = maps.pop("prepared_uint8_nchw")
            np.savez_compressed(packed, **maps)
            prepared = output / "prepared-photos.npz"
            if not prepared.exists():
                np.savez_compressed(prepared, prepared_uint8_nchw=pixels, raw_ids=maps["raw_ids"],
                                    content_bounds_xyxy=maps["content_bounds_xyxy"])
            export_binding = {
                "receipt": receipt, "verified_source_receipt_sha256": sha(source / "receipt.json"),
                "gallery_jpeg_sha256": sha(jpg), "compact_maps_sha256": sha(packed),
                "shared_pixels_sha256": sha(prepared),
            }
            save(binding, export_binding)
            index.append({"run": run.name, "kind": kind, "epoch": receipt["epoch"], "jpeg": jpg.name,
                          "maps": packed.name, "binding": binding.name, "binding_sha256": sha(binding)})
    save(output / "index.json", {"sample_sha256": sha(sample), "checkpoint_sets": len(index), "items": index})
    intro = ("# Matched checkpoint explanations\n\n"
             "Every checkpoint uses the same frozen 16 tuning photos. Labels come from the ImageNet source class and can disagree with the depicted content. See the checkpoint cards for cat scores, "
             "signed patch occlusion, a model-specific explanation, and visible content bounds.\n\n")
    links = "\n".join(f'- {x["run"]}, {x["kind"]}, epoch {x["epoch"]} '
                      f'[{x["kind"]} figure]({x["jpeg"]}) · [numeric maps]({x["maps"]}) · [receipt]({x["binding"]})'
                      for x in index)
    (output / "README.md").write_text(intro + links + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--explanations", type=Path, required=True)
    parser.add_argument("--sample", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    export(args.explanations, args.sample, args.output)
