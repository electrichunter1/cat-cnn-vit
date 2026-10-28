"""Prepare native Slides requests for three drafts in the copied class deck.

This only writes JSON locally. The Google Drive connector applies those requests
to the explicitly recorded copy, with a revision guard. The source deck is read-only.
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCE = "15DNiEtKPlZYME8mbBu7bS6XWgnjVQf1MrGwzZhRnCxo"
COPY = "1dKHXRsTwhK8JDLHtMz8vhNaPxgs81p4qa0fnF4aVymQ"
before = json.loads((ROOT / "raw-copy-before.json").read_text())["structuredContent"]
assert before["presentationId"] == COPY and COPY != SOURCE
exemplar = "h487717a13f8e5c7a_0_10"
slide_ids = [f"max_20261007_{n}" for n in range(1, 4)]
plan = {
    "source_presentation_id": SOURCE, "copy_presentation_id": COPY,
    "source_slide_count": 7, "final_slide_count": 10,
    "source_deck_action": "read only", "existing_copy_slides_action": "preserve all seven",
    "render_fallback": "PDF export did not materialize locally; native thumbnail previews inspected instead",
    "slides": [
        {"id": slide_ids[0], "role": "Weekly implementation progress and architecture comparison"},
        {"id": slide_ids[1], "role": "Training design and exact train/validation/test counts"},
        {"id": slide_ids[2], "role": "Measured results, class imbalance, limitations and next steps"},
    ],
}
for slide in plan["slides"]:
    slide.update({"exemplar": exemplar, "layout": "p4", "method": "duplicate exemplar",
                  "title_placeholder": "keep and replace text", "body_placeholder": "keep and replace text",
                  "media_slots": [], "style": "White background, Arial 28 pt title and 18 pt body, inherited theme colors"})
(ROOT / "draft-plan.json").write_text(json.dumps(plan, indent=2) + "\n")

requests = []
# Duplicate the linked, visually inspected text exemplar. Its text runs are
# uniformly styled, so replacing full placeholder text preserves the hierarchy.
for slide in slide_ids:
    requests.append({"duplicateObject": {"objectId": exemplar, "objectIds": {
        exemplar: slide, "h487717a13f8e5c7a_0_11": slide + "_title",
        "h487717a13f8e5c7a_0_12": slide + "_body",
    }}})


def text_box(object_id, text, size, headings=()):
    requests.extend([
        {"deleteText": {"objectId": object_id, "textRange": {"type": "ALL"}}},
        {"insertText": {"objectId": object_id, "insertionIndex": 0, "text": text}},
        {"deleteParagraphBullets": {"objectId": object_id, "textRange": {"type": "ALL"}}},
        {"updateTextStyle": {"objectId": object_id, "textRange": {"type": "ALL"},
            "style": {"fontFamily": "Arial", "fontSize": {"magnitude": size, "unit": "PT"},
                      "bold": False}, "fields": "fontFamily,fontSize,bold"}},
        {"updateParagraphStyle": {"objectId": object_id, "textRange": {"type": "ALL"},
            "style": {"lineSpacing": 110, "spaceAbove": {"magnitude": 0, "unit": "PT"},
                      "spaceBelow": {"magnitude": 2, "unit": "PT"},
                      "indentStart": {"magnitude": 0, "unit": "PT"},
                      "indentEnd": {"magnitude": 0, "unit": "PT"},
                      "indentFirstLine": {"magnitude": 0, "unit": "PT"}},
            "fields": "lineSpacing,spaceAbove,spaceBelow,indentStart,indentEnd,indentFirstLine"}},
    ])
    for heading in headings:
        start = text.index(heading)
        requests.append({"updateTextStyle": {"objectId": object_id,
            "textRange": {"type": "FIXED_RANGE", "startIndex": start, "endIndex": start + len(heading)},
            "style": {"bold": True}, "fields": "bold"}})


def move_body(slide, y, height):
    # The duplicated placeholder's unscaled base is 3,000,000 EMU square.
    requests.append({"updatePageElementTransform": {"objectId": slide + "_body", "applyMode": "ABSOLUTE",
        "transform": {"scaleX": 670.9133858268 * 12700 / 3000000,
                      "scaleY": height * 12700 / 3000000,
                      "translateX": 24.5433070866, "translateY": y, "unit": "PT"}}})


def table(slide, rows, widths, y=99, height=145):
    table_id = slide + "_table"
    nrows, ncols = len(rows), len(rows[0])
    requests.append({"createTable": {"objectId": table_id, "rows": nrows, "columns": ncols,
        "elementProperties": {"pageObjectId": slide,
            "size": {"width": {"magnitude": sum(widths), "unit": "PT"},
                     "height": {"magnitude": height, "unit": "PT"}},
            "transform": {"scaleX": 1, "scaleY": 1, "translateX": 30, "translateY": y, "unit": "PT"}}}})
    for col, width in enumerate(widths):
        requests.append({"updateTableColumnProperties": {"objectId": table_id, "columnIndices": [col],
            "tableColumnProperties": {"columnWidth": {"magnitude": width, "unit": "PT"}}, "fields": "columnWidth"}})
    requests.extend([
        {"updateTableRowProperties": {"objectId": table_id,
            "tableRowProperties": {"minRowHeight": {"magnitude": height / nrows, "unit": "PT"}}, "fields": "minRowHeight"}},
        {"updateTableCellProperties": {"objectId": table_id,
            "tableCellProperties": {"contentAlignment": "MIDDLE"}, "fields": "contentAlignment"}},
        {"updateTableCellProperties": {"objectId": table_id,
            "tableRange": {"location": {"rowIndex": 0, "columnIndex": 0}, "rowSpan": 1, "columnSpan": ncols},
            "tableCellProperties": {"tableCellBackgroundFill": {"solidFill": {"color": {"rgbColor": {"red": 0.94, "green": 0.94, "blue": 0.94}}, "alpha": 1}}},
            "fields": "tableCellBackgroundFill"}},
        {"updateTableBorderProperties": {"objectId": table_id, "borderPosition": "ALL",
            "tableBorderProperties": {"tableBorderFill": {"solidFill": {"color": {"rgbColor": {"red": 0.8, "green": 0.8, "blue": 0.8}}, "alpha": 1}},
                                      "weight": {"magnitude": 0.5, "unit": "PT"}, "dashStyle": "SOLID"},
            "fields": "tableBorderFill,weight,dashStyle"}},
    ])
    for row, values in enumerate(rows):
        for col, value in enumerate(values):
            loc = {"rowIndex": row, "columnIndex": col}
            requests.extend([
                {"insertText": {"objectId": table_id, "cellLocation": loc, "text": value, "insertionIndex": 0}},
                {"updateTextStyle": {"objectId": table_id, "cellLocation": loc, "textRange": {"type": "ALL"},
                    "style": {"fontFamily": "Arial", "fontSize": {"magnitude": 18, "unit": "PT"},
                              "bold": row == 0, "foregroundColor": {"opaqueColor": {"themeColor": "DARK2"}}},
                    "fields": "fontFamily,fontSize,bold,foregroundColor"}},
                {"updateParagraphStyle": {"objectId": table_id, "cellLocation": loc, "textRange": {"type": "ALL"},
                    "style": {"alignment": "START" if col == 0 else "CENTER", "lineSpacing": 100,
                              "spaceAbove": {"magnitude": 0, "unit": "PT"}, "spaceBelow": {"magnitude": 0, "unit": "PT"}},
                    "fields": "alignment,lineSpacing,spaceAbove,spaceBelow"}},
            ])


titles = ["Max Nguyen: cat image classifiers", "Max Nguyen: 100-image experiment", "Max Nguyen: results and next steps"]
bodies = [
    "BUILT WITH CODEX\nTwo PyTorch models for cat vs. non-cat, trained from scratch.\n\n"
    "MODELS\nCNN: local filters (93,730 parameters)\nViT: patches + attention (900,482 parameters)\n\n"
    "CODE + INFERENCE\nOrganized and commented files by stage.\nSaved models can classify a new photograph.",
    "TRAIN: 10 epochs, batches of 20, same images and seed\n"
    "1 epoch = one pass through all 100 training images.\n"
    "VALIDATE: choose the best checkpoint for each model.\n"
    "TEST: score both on all 1,232 separate test images.",
    "PROBLEM: 84% of test images are cats. Accuracy can mislead.\n"
    "Both models are near chance on balanced accuracy.\n"
    "NEXT: larger subsets, repeated seeds, and my own photos.",
]
for slide, title, body in zip(slide_ids, titles, bodies):
    text_box(slide + "_title", title, 28)
    headings = [h for h in ("BUILT WITH CODEX", "MODELS", "CODE + INFERENCE", "TRAIN:", "VALIDATE:", "TEST:", "PROBLEM:", "NEXT:") if h in body]
    text_box(slide + "_body", body, 18, headings)

table(slide_ids[1], [["Split", "Cats", "Non-cats", "Total"], ["Training", "50", "50", "100"],
                    ["Validation", "350", "66", "416"], ["Test", "1,038", "194", "1,232"]], [240, 140, 140, 140])
move_body(slide_ids[1], 263, 112)
table(slide_ids[2], [["Model", "Accuracy", "Balanced\naccuracy", "Macro F1", "ROC AUC"],
                    ["CNN", "78.98%", "54.20%", "0.546", "0.585"],
                    ["ViT", "51.06%", "49.58%", "0.437", "0.527"],
                    ["Always cat", "84.25%", "50.00%", "0.457", "0.500"]], [170, 120, 130, 120, 120], height=157)
move_body(slide_ids[2], 277, 100)

notes = [
    "This week I used Codex as a coding collaborator to organize and comment the project and run an initial architecture comparison. "
    "Both models use PyTorch and start from random weights, with no pretrained model. "
    "The CNN uses three convolution blocks to learn local patterns. The ViT divides each 128 by 128 RGB image into 64 patches of 16 by 16 pixels, "
    "adds a class token, and uses four transformer blocks. The ViT has about 9.6 times as many parameters, so this experiment does not isolate architecture from capacity. "
    "The code folders separate data, models, training, evaluation, inference, and saved runs. A saved checkpoint can predict cat or non-cat for a JPEG or PNG. "
    "I have not yet demonstrated it on my own new photo. The local collection contains 57,622 labeled images, but 6,939 expected training cat images remain unavailable. "
    "Sources: models/cat_CNN.py, models/cat_ViT.py, inference/predict.py, and the October 7 comparison report in the local project.",
    "Both runs use the exact same 100 unique training images, chosen with seed 42: 50 cats and 50 explicit non-cats. "
    "An epoch means one pass through those images. Ten epochs give 1,000 image presentations, with training augmentation, and 50 optimizer updates per full run. "
    "The official validation and test splits stay separate from training. Validation chooses the checkpoint with highest balanced accuracy: CNN epoch 9 and ViT epoch 7. "
    "Both use 128 by 128 RGB inputs, AdamW, learning rate 0.0003, and weight decay 0.0001. "
    "Training plus validation took about 3 minutes 50 seconds per model on an Apple M4 Max using MPS. "
    "Testing all 1,232 images took 5.2 seconds for CNN and 5.4 seconds for ViT. These are elapsed times including data loading, not isolated GPU benchmarks. "
    "Source: reports/cnn_vs_vit_100_images_20261007/plan.json and comparison/comparison.json, plus each run's config.json and history.jsonl.",
    "CNN performed better than ViT in this particular pilot, but both learned limited discrimination. "
    "There are 1,038 cats and 194 non-cats in the test split. Predicting cat every time scores 84.25 percent accuracy, "
    "which beats both models on raw accuracy while completely missing non-cats. Balanced accuracy averages the two class recalls. "
    "Macro F1 averages the F1 score of each class. ROC AUC measures whether cats tend to receive higher cat scores than non-cats, with 0.5 indicating chance ranking. "
    "Cat-class F1 is 0.8787 for CNN and 0.6404 for ViT, compared with 0.9145 for the always-cat baseline. "
    "CNN catches 938 of 1,038 cats but only 35 of 194 non-cats. ViT catches 537 cats and 92 non-cats. "
    "This is one seed and only 100 training images, with different model capacities. Larger fixed subsets and repeated seeds are proposed next experiments, not completed work. "
    "Try new photos as a qualitative demonstration. Use validation for future tuning and reserve a fresh final holdout for claims after repeated comparisons. "
    "Source: reports/cnn_vs_vit_100_images_20261007/comparison/comparison.json and the two test/predictions.csv files.",
]
(ROOT / "speaker-notes.json").write_text(json.dumps(dict(zip(slide_ids, notes)), indent=2) + "\n")
(ROOT / "draft-requests.json").write_text(json.dumps({"presentation_id": COPY,
    "write_control": {"requiredRevisionId": before["revisionId"]}, "requests": requests}, indent=2) + "\n")
print(json.dumps({"copy": COPY, "new_slides": slide_ids, "requests": len(requests)}))
