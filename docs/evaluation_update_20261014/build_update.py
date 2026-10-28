"""Refresh the existing training/evaluation slides from saved experiment results.

This only prepares reviewable native Google Slides requests. It does not train
models or write to Google Drive. Existing objects, fonts, and tables are reused.
"""
import copy
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
deck = json.loads((HERE / "presentation.json").read_text())
slides = {s["objectId"]: s for s in deck["slides"]}
objects = {}
for slide in deck["slides"]:
    for element in slide.get("pageElements", []):
        objects[element["objectId"]] = element
    for element in slide.get("slideProperties", {}).get("notesPage", {}).get("pageElements", []):
        objects[element["objectId"]] = element

requests = []
expected = {}
original_runs = {}


def replace_text(object_id, value, cell=None, bold_prefix=None):
    """Keep the existing text/paragraph styles, rebuilding ranges if lengths change."""
    element = objects[object_id]
    text = (element["table"]["tableRows"][cell[0]]["tableCells"][cell[1]]["text"]
            if cell else element["shape"].get("text", {}))
    runs = text.get("textElements", [])
    key = object_id + (f":{cell[0]},{cell[1]}" if cell else "")
    original_runs[key] = copy.deepcopy(runs)
    expected[key] = value
    location = {"cellLocation": {"rowIndex": cell[0], "columnIndex": cell[1]}} if cell else {}
    requests.extend([
        {"deleteText": {"objectId": object_id, **location, "textRange": {"type": "ALL"}}},
        {"insertText": {"objectId": object_id, **location, "insertionIndex": 0, "text": value}},
    ])
    # A single character is one UTF-16 code unit for all text authored here.
    assert all(ord(c) <= 0xffff for c in value)
    styles = [r["textRun"].get("style", {}) for r in runs if "textRun" in r]
    if not styles:
        return
    base = copy.deepcopy(styles[-1] if bold_prefix else styles[0])
    allowed = {"fontFamily", "weightedFontFamily", "fontSize", "bold", "italic",
               "foregroundColor", "underline", "strikethrough", "baselineOffset", "smallCaps"}
    base = {k: v for k, v in base.items() if k in allowed}
    ranges = [(0, len(value), base)]
    if bold_prefix:
        assert value.startswith(bold_prefix)
        # Reconstruct the original bold kicker and regular body separately.
        prefix_style = {k: v for k, v in styles[0].items() if k in allowed}
        ranges = [(0, len(bold_prefix), prefix_style), (len(bold_prefix), len(value), base)]
    for start, end, style in ranges:
        if end > start and style:
            requests.append({"updateTextStyle": {"objectId": object_id, **location,
                "textRange": {"type": "FIXED_RANGE", "startIndex": start, "endIndex": end},
                "style": style, "fields": ",".join(style)}})
    paragraphs = [r["paragraphMarker"].get("style", {}) for r in runs if "paragraphMarker" in r]
    if paragraphs and paragraphs[0] and value:
        style = {k: v for k, v in paragraphs[0].items() if k != "spacingMode"}
        requests.append({"updateParagraphStyle": {"objectId": object_id, **location,
            "textRange": {"type": "FIXED_RANGE", "startIndex": 0, "endIndex": len(value)},
            "style": style, "fields": ",".join(style)}})


def geometry(object_id, *, y=None, height=None):
    element = objects[object_id]
    transform = copy.deepcopy(element["transform"])
    assert transform["unit"] == "EMU"
    if y is not None:
        transform["translateY"] = y * 12700
    if height is not None:
        transform["scaleY"] = height * 12700 / element["size"]["height"]["magnitude"]
    requests.append({"updatePageElementTransform": {"objectId": object_id,
        "applyMode": "ABSOLUTE", "transform": transform}})


s9 = "max_20261007_2"
s10 = "max_20261007_3"
replace_text(s9 + "_title", "Buzz: Training on 100,000 images")
replace_text(s9 + "_body", "1 epoch = 5,000 batches of 20 images.\n"
             "10 epochs = 50,000 weight updates.\n"
             "Each of the 100,000 images is used 10 times:\n"
             "1,000,000 image uses, still 100,000 unique.")
geometry(s9 + "_body", height=68)
geometry(s9 + "_val_label", y=276)
geometry(s9 + "_val", y=300, height=98)
replace_text(s9 + "_val", "After each epoch, predict on 416 separate\n"
             "images and compare with their known labels.\n"
             "No weight updates. Keep the best balanced\n"
             "accuracy: CNN epoch 2; ViT epoch 9.\n"
             "Test those saved weights once on 1,232 other\n"
             "images, never used to train or select.")
replace_text(s9 + "_timing", "Train + validate: ≈23 min/model (Apple M4 Max).\n"
             "Test: 5.3s CNN / 4.9s ViT.")
for col, value in enumerate(["Training", "49,808", "50,192", "100,000"]):
    if col:
        replace_text(s9 + "_table", value, cell=(1, col))
for col, width in enumerate([101, 68, 75, 76]):
    requests.append({"updateTableColumnProperties": {"objectId": s9 + "_table",
        "columnIndices": [col], "tableColumnProperties": {"columnWidth": {"magnitude": width, "unit": "PT"}},
        "fields": "columnWidth"}})

metrics = {}
for row, model in enumerate(["cnn", "vit"], 1):
    m = json.loads((ROOT / f"runs/{model}_100000_images_seed42_20261013/test/metrics.json").read_text())
    metrics[model] = m
    assert m["images"] == 1232
    for col, key in enumerate(["accuracy", "balanced_accuracy", "cat_f1", "macro_f1", "roc_auc"], 1):
        value = f"{m[key]:.2%}" if col <= 2 else f"{m[key]:.4f}"
        replace_text(s10 + "_table", value, cell=(row, col))
replace_text(s10 + "_title", "Buzz: Evaluation after 100,000 images")
replace_text(s10 + "_subtitle", "TP = true positive; TN = true negative; FP = false positive; FN = false negative.\n"
             "N = TP + TN + FP + FN = 1,232 test images; positive means cat.")
replace_text(s10 + "_baseline", "Chance: fair-coin accuracy / balanced accuracy ≈50%; random-score AUC ≈0.50.\n"
             "Here, CNN has higher AUC; ViT has higher balanced accuracy and macro F1.\n"
             "“Always cat” gets 84.25% accuracy: most test images are cats. Neither model beats that.")
replace_text(s10 + "_next", "Next: repeat each size with 3 random seeds; compare the mean and variation.\n"
             "Tune on validation; use a fresh final holdout before making stronger claims.", bold_prefix="Next:")
replace_text(s10 + "_footer", "One seed; unequal model sizes; no 1M-image run  |  Slides created with the help of AI.")

notes9 = """DATA AND COMPARISON DESIGN — UPDATED OCTOBER 14, 2026
Both models completed training from scratch on the same frozen list of exactly 100,000 unique images: 49,808 cats and 50,192 explicitly labeled non-cats. Validation has 416 images (350 cats and 66 non-cats); test has 1,232 images (1,038 cats and 194 non-cats). All three use the official Open Images splits. Train, validation, and test image IDs are disjoint. The image audit found no exact duplicate files; it does not comprehensively detect near-duplicates.

WHERE THE DATA COMES FROM
The labels come from Open Images V7 human-verified image-level annotation CSVs. Cat is category /m/01yrx. Confidence 1 means cat is explicitly present; confidence 0 means explicitly absent. An unlisted cat label is not evidence of non-cat. The photos were downloaded using the CVDF mirror and official source image metadata. Training uses 128 × 128 RGB images with random horizontal flips and mild color changes, followed by tensor conversion and normalization. Validation and test use deterministic resizing and normalization without random augmentation.

WHAT HAPPENS IN ONE BATCH
Predict on 20 labeled images using the current weights. Compare predictions with the known labels using cross-entropy loss. This run uses inverse-frequency class weights to account for the slight imbalance: w_c = 100,000 / (2 × n_c). The mean loss is a weighted mean: L = -sum_i w_(y_i) log p_i(y_i) / sum_i w_(y_i). Clear previous gradients, backpropagate this loss, clip the gradient norm to 1, and call AdamW once. That optimizer call is one weight update. The next batch uses the updated weights.

AdamW keeps running averages of gradients and squared gradients, scales each parameter's step, and applies separate weight decay: θ_t = (1 - ηλ)θ_(t-1) - η m̂_t / (sqrt(v̂_t) + ε). Learning rate η = 0.0003; weight decay λ = 0.0001. The purpose is to reduce loss; a particular step does not guarantee better predictions on every image. This is neural-network optimization using backpropagation, not gradient boosting or XGBoost. No pretrained weights were used.

EPOCHS, IMAGE USES, AND WEIGHT UPDATES
One epoch visits all 100,000 source images once, in 5,000 groups of 20. Each group gives one optimizer update. Ten epochs therefore give 50,000 updates and 1,000,000 image uses per model. Each source image is used ten times. The weights carry forward between batches and epochs; the model does not restart. Shuffled order and random augmentation can make repeated input views differ. These repeated uses do not create new unique images.
An update changes learned numbers in convolution filters, dense layers, attention projections, embeddings, and other trainable parameters. It is not a black-and-white photo filter or a new image transformation. Augmentation separately changes the input view. Filter counts and architecture stay fixed.

VALIDATION SELECTS THE EPOCH
After every epoch, pause learning, predict on the 416 validation images, and compare with their known labels. Evaluation mode disables dropout and freezes BatchNorm running statistics. There is no backward pass or optimizer step. Select the saved weights with the highest validation balanced accuracy; the earliest epoch wins a tie. CNN selected epoch 2 (58.79% validation balanced accuracy); ViT selected epoch 9 (64.07%). Both runs still completed ten epochs. The chosen checkpoints contain 10,000 CNN and 45,000 ViT updates, respectively; the final checkpoints contain 50,000 updates each. Validation influences model selection, so it is not an independent final test. This is one fixed validation split, not k-fold cross-validation.

TESTING THE CHOSEN MODEL
Load each validation-selected checkpoint and score all 1,232 test images once, without changing weights. Test batch size is 64; this differs from training batch size 20 and performs no learning. Predict cat when its softmax probability exceeds 0.50; exact ties choose non-cat. Use the decisions for accuracy and F1, and continuous cat scores for ROC AUC. Test labels do not choose the checkpoint or this run's settings. Both test files have the same manifest hash, and every prediction is saved.

COMPUTE AND CONTROLS
CNN: 93,730 trainable parameters. ViT: 900,482. Seed 42, image size 128 × 128, AdamW, and the same image lists and augmentation policy were used for both. Training and validation ran on Apple M4 Max using MPS, with two data-loader workers. CNN train + validation: 23.02 minutes; ViT: 22.96 minutes. Test: 5.34 seconds CNN and 4.94 seconds ViT. Timings include data loading and metrics; training totals exclude setup and checkpoint writes, while test timings exclude model loading.

WHY THERE IS NO ONE-MILLION-IMAGE RUN
The current source annotations contain only 482,782 distinct explicitly labeled training IDs: 56,747 cats and 426,035 non-cats. This is an upper bound, because some photos are no longer downloadable. Thus one million unique examples are unavailable from this labeled source. Repeating images over epochs does not meet a one-million-unique-image target. Some cat originals remain unavailable, so we do not claim to have downloaded every cat image.

EVIDENCE
reports/cnn_vs_vit_100000_20261013/REPORT.md, plan.json, train_manifest.csv, image_audit.json, label_audit.json, verification.json; runs/cnn_100000_images_seed42_20261013/ and runs/vit_100000_images_seed42_20261013/, including config.json, history.jsonl, best.pt and test/metrics.json. Source code: training/train.py, data/cat_data.py, evaluation/evaluate.py, evaluation/metrics.py. Dataset documentation: https://storage.googleapis.com/openimages/web/download_v7.html
"""

notes10 = """HOW TO READ THIS UPDATED EVALUATION
These are test results after training each model on 100,000 unique images, using validation to choose an epoch. The test set is the same 1,232 images used in the smaller experiments. Cat is the positive class. The models predict cat if P(cat) > 0.50; exact ties choose non-cat.

TP = true positive: an actual cat predicted as cat.
TN = true negative: an actual non-cat predicted as non-cat.
FP = false positive: an actual non-cat predicted as cat.
FN = false negative: an actual cat predicted as non-cat.
Positive names the cat class; true means the prediction agrees with the known label.

METRIC FORMULAS AND MEANING
N = TP + TN + FP + FN = 1,232.
Accuracy = (TP + TN)/N: the fraction of all predictions that are correct.
Cat recall = TP/(TP + FN): the fraction of actual cats found.
Non-cat recall = TN/(TN + FP): the fraction of non-cats correctly rejected.
Balanced accuracy = 0.5 × [cat recall + non-cat recall]. It gives each class equal weight despite having many more cats in test.
Cat precision = TP/(TP + FP): the fraction of cat predictions that are actually cats.
Cat F1 = 2TP/(2TP + FP + FN): the harmonic mean of cat precision and recall.
Non-cat F1 = 2TN/(2TN + FP + FN).
Macro F1 = 0.5 × [cat F1 + non-cat F1]: equal weighting of each class's F1.
Percentages are used for accuracy and balanced accuracy; F1 and ROC AUC use a 0–1 scale.

ROC AUC = (wins + 0.5 × ties)/(number of cats × number of non-cats). There are 1,038 × 194 = 201,372 cat/non-cat pairs. A win means the real cat receives a higher cat score than the non-cat; tied scores count half. AUC assesses ranking across thresholds, rather than one yes/no cutoff. AUC 0.50 is chance ranking and 1.00 is perfect ranking. It cannot be computed from a single confusion matrix alone.

CURRENT RESULTS AND WORKED EXAMPLES
CNN: TP 967; TN 36; FP 158; FN 71. Accuracy = (967 + 36)/1,232 = 81.41%. Balanced accuracy = 0.5 × (967/1,038 + 36/194) = 55.86%. Cat F1 = 1,934/(1,934 + 158 + 71) = 0.8941. Non-cat F1 = 72/(72 + 158 + 71) = 0.2392. Macro F1 = 0.5667. ROC AUC from the saved scores = 0.6765.
ViT: TP 839; TN 75; FP 119; FN 199. Accuracy 74.19%; balanced accuracy 59.74%; cat F1 0.8407; non-cat F1 0.3205; macro F1 0.5806; ROC AUC 0.6377.

COMPARING WITH CHANCE AND WITH ALWAYS CAT
A fair coin has expected accuracy and balanced accuracy of 50%. Scores unrelated to the class have expected ROC AUC 0.50. There is no universal random-guessing F1 baseline; it depends on class prevalence and the guessing rule.
Always predict cat: TP 1,038; TN 0; FP 194; FN 0. This gives 84.25% accuracy, cat F1 0.9145, macro F1 0.4573, balanced accuracy 50%, and constant-score AUC 0.50. Its high accuracy comes entirely from the cat-heavy test set.
Both models have lower ordinary accuracy than always cat, but higher balanced accuracy, macro F1, and AUC in this run. CNN has higher accuracy, cat F1, and AUC than ViT. ViT has higher balanced accuracy and macro F1. CNN identifies only 18.56% of non-cats correctly; ViT identifies 38.66%. Thus the models trade cat recall against non-cat recall. AUC measures ranking rather than the behavior at the fixed 0.50 cutoff, so it need not pick the same winner as balanced accuracy. Neither model is an overall winner on every criterion, and these one-run differences are not claims of statistical significance.

RESULTS AT ALL TRAINING SIZES
All runs have ten epochs and use the same 416 validation and 1,232 test images. Each size starts from fresh weights.
"""
rows = list(csv.DictReader((ROOT / "reports/cnn_vs_vit_100000_20261013/scaling_results.csv").open()))
for r in rows:
    notes10 += (f"{int(r['training_images']):,} images — {r['model'].upper()}: "
                f"accuracy {float(r['accuracy']):.2%}; balanced accuracy {float(r['balanced_accuracy']):.2%}; "
                f"cat F1 {float(r['cat_f1']):.4f}; macro F1 {float(r['macro_f1']):.4f}; "
                f"ROC AUC {float(r['roc_auc']):.4f}; selected epoch {r['selected_epoch']}.\n")
notes10 += """
From 10,000 to 100,000 images, CNN balanced accuracy fell 7.31 percentage points; macro F1 rose 0.0061 and AUC fell 0.0014. ViT balanced accuracy rose 1.48 percentage points; macro F1 rose 0.0667 and AUC rose 0.0173. More data did not improve every metric under this recipe.

LIMITS OF THE COMPARISON
There is only one seed per size and architecture. The architectures have unequal parameter counts, and a shared recipe may suit them differently. Ten epochs on more images also means more optimizer updates: 50, 500, 5,000, and 50,000 updates per full model run at the four sizes. The earlier runs sampled from 6,166 downloaded non-cats; the expanded pool has 51,000. Subsets are not required to be nested. Therefore changes across sizes do not isolate data quantity: update count and the available negative-image pool change too. Within each size, CNN and ViT use exactly the same saved image lists. Validation/test sets are relatively small, and exact duplicate checks do not rule out all near-duplicates.

NEXT STEPS — PROPOSED, NOT YET RUN
Repeat each setting with three random seeds, keeping identical image lists for the two models within each paired comparison. This checks sensitivity to initialization, training order, and augmentation. Report the mean and standard deviation of balanced accuracy, macro F1 and ROC AUC, together with counts, runtime, and parameter counts. Tune learning rate, training duration, or a decision threshold on validation only. Because this test set has already been inspected across several experiments, reserve a fresh final holdout before stronger claims. A broader study should also compare models with matched capacity or matched compute. A one-million-unique-image run was not possible with this source's 482,782 explicitly labeled training IDs.

EVIDENCE
reports/cnn_vs_vit_100000_20261013/scaling_results.csv, REPORT.md, verification.json, test_metrics_by_dataset_size.png, learning_curves.png; both 100,000-image run directories' test/metrics.json and test/predictions.csv. Historical 100-image results are retained as historical rows above; the visible evaluation table now shows the 100,000-image models.
"""

for slide_id, note in [(s9, notes9), (s10, notes10)]:
    note_id = slides[slide_id]["slideProperties"]["notesPage"]["notesProperties"]["speakerNotesObjectId"]
    replace_text(note_id, note.strip())

plan = {
    "target": deck["presentationId"],
    "source_revision": deck["revisionId"],
    "source_render": "renders/before/presentation.pdf",
    "slides": [
        {"id": s9, "narrative_role": "Explain data, batch updates, epochs, validation and test for the latest experiment",
         "exemplar": s9, "method": "edit existing objects", "media": "Keep all native flow boxes, arrows and table; update content and local geometry for fit"},
        {"id": s10, "narrative_role": "Replace the old evaluation with current measured metrics, formulas, interpretation and next steps",
         "exemplar": s10, "method": "edit existing objects", "media": "Keep existing native metric table and formula text boxes"}],
    "preserve": "Slides 1–8, all slide IDs/order, Georgia typography, colors, formulas and AI acknowledgement",
    "notes": "Replace obsolete speaker notes with current explanations and all-size metric history",
}
for name, obj in [("edit-plan.json", plan), ("original-text-runs.json", original_runs),
                  ("requests.json", requests), ("expected-text.json", expected)]:
    (HERE / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")
print(json.dumps({"requests": len(requests), "text_targets": len(expected), "updated_slide_ids": [s9, s10]}))
