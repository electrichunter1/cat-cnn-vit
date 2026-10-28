#!/usr/bin/env python3
"""Create downloader-ready cat and not-cat lists for each dataset split."""

# INPUT: the human-verified train, validation, and test annotation CSVs.
# PROCESS: select explicit positive/negative cat labels and remove repeated IDs.
# OUTPUT: six text manifests, each containing SPLIT/IMAGE_ID entries.

import csv
from pathlib import Path


CAT_LABEL = "/m/01yrx"

# Open Images identifies categories with codes; this one means "cat".
# We filter existing annotations here, without downloading or training anything.
DATASETS = {
    "train": "oidv7-train-annotations-human-imagelabels.csv",
    "validation": "oidv7-val-annotations-human-imagelabels.csv",
    "test": "oidv7-test-annotations-human-imagelabels.csv",
}


# --- Read one split's annotations and separate its two label groups ---

def get_cat_image_ids(csv_path: Path) -> tuple[list[str], list[str]]:
    """Return unique IDs explicitly labeled as cat and not-cat."""
    cat_positive_image_ids = []
    cat_negative_image_ids = []
    seen = set()

    with csv_path.open("r", newline="", encoding="utf-8") as csv_file:
        reader = csv.DictReader(csv_file)

        for row in reader:
            # Confidence is the dataset's explicit yes/no annotation for this
            # category. An absent cat annotation is not proof of "not cat".
            is_cat = row["LabelName"] == CAT_LABEL
            is_positive = float(row["Confidence"]) == 1.0
            is_negative = float(row["Confidence"]) == 0.0
            image_id = row["ImageID"]

            if is_cat and is_positive and image_id not in seen:
                # Keep each photo once within this source file. The first
                # matching annotation wins if the source repeats its ID.
                cat_positive_image_ids.append(image_id)
                seen.add(image_id)
            elif is_cat and is_negative and image_id not in seen:
                cat_negative_image_ids.append(image_id)
                seen.add(image_id)

    return cat_positive_image_ids, cat_negative_image_ids


# --- Write identities in the format accepted by the image downloader ---

def write_image_ids(output_path: Path, split: str, image_ids: list[str]) -> None:
    """Write image IDs in the SPLIT/IMAGE_ID format used by the downloader."""
    with output_path.open("w", encoding="utf-8") as output_file:
        # These manifests are lists of identities, not image files. Preserve
        # the official split so training and final testing stay separate.
        for image_id in image_ids:
            output_file.write(f"{split}/{image_id}\n")


def main() -> None:
    # --- Repeat the same read/filter/write steps for each official split ---
    data_dir = Path(__file__).resolve().parent / "assets"

    for split, filename in DATASETS.items():
        cat_ids, not_cat_ids = get_cat_image_ids(data_dir / filename)

        cat_output = data_dir / f"{split}_cat.txt"
        not_cat_output = data_dir / f"{split}_not_cat.txt"
        write_image_ids(cat_output, split, cat_ids)
        write_image_ids(not_cat_output, split, not_cat_ids)

        print(f"{split}: wrote {len(cat_ids):,} IDs to {cat_output.name}")
        print(f"{split}: wrote {len(not_cat_ids):,} IDs to {not_cat_output.name}")


if __name__ == "__main__":
    # Importing either helper does not regenerate the manifests.
    main()
