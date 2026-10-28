"""Shared, manifest-checked cat/not-cat data for the CNN and ViT.

The original Open Images train/validation/test split is preserved. Only images
already downloaded into their correct split and class directories are loaded.
"""

# DATA: photographs on disk -> checked examples -> tensors for either model.
# Input: data/assets/*.txt manifests and assets/downloaded_images/<split>/<class>/*.jpg.
# Output: a CatDataset yielding (image [3, H, W], label 0 or 1); no training here.
# Reading map: file checks -> CatDataset -> image transforms -> build_dataset.
# Start at build_dataset() to follow how these pieces are assembled.

import csv
from pathlib import Path, PurePosixPath
import random
import re
import warnings

from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.transforms import InterpolationMode
from data.full_frame import FullFrameResize


# These integers also name the two output columns of either model. Keeping the
# mapping explicit prevents folder order from silently reversing their meaning.
CLASS_TO_IDX = {"not_cat": 0, "cat": 1}
SPLITS = ("train", "validation", "test")
# Fixed, conventional RGB scaling constants; using them does not load pretrained
# weights. Every model and prediction uses the same input scale.
NORMALIZE_MEAN = (0.485, 0.456, 0.406)
NORMALIZE_STD = (0.229, 0.224, 0.225)


# --- DATA: find files and check their official labels/splits ---

def _resolve_roots(data_root):
    # Accept a convenient folder supplied by the user, then locate both the JPGs
    # and the text manifests (the authoritative lists of image IDs and labels).
    root = Path(data_root).expanduser().resolve()
    for candidate in (root / "data" / "assets", root / "assets"):
        if (candidate / "downloaded_images").is_dir():
            return candidate / "downloaded_images", candidate
    if root.name == "downloaded_images":
        return root, root.parent
    if (root / "downloaded_images").is_dir():
        return root / "downloaded_images", root
    if (root / "ImageLabels" / "downloaded_images").is_dir():
        return root / "ImageLabels" / "downloaded_images", root / "ImageLabels"
    raise FileNotFoundError(f"Cannot find downloaded_images under {root}")


def _read_manifests(manifest_root):
    """Reject conflicting labels and cross-split IDs before creating a dataset."""
    manifests = {}
    # One image ID must belong to exactly one (split, label) pair. Otherwise the
    # same photograph could teach the model and also appear in its evaluation.
    owners = {}
    for split in SPLITS:
        for label in CLASS_TO_IDX:
            path = manifest_root / f"{split}_{label}.txt"
            ids = set()
            with path.open(encoding="utf-8") as handle:
                for line_number, line in enumerate(handle, 1):
                    entry = line.strip()
                    if not entry:
                        continue
                    # Accept only a split name plus a 16-digit hexadecimal image ID;
                    # this checks the manifest's format, not the photograph's contents.
                    match = re.fullmatch(r"(train|validation|test)/([0-9a-fA-F]{16})(?:\.jpg)?", entry)
                    if match is None or match.group(1) != split:
                        raise ValueError(f"Invalid manifest entry at {path}:{line_number}: {entry!r}")
                    image_id = match.group(2).lower()
                    owner = (split, label)
                    if image_id in owners and owners[image_id] != owner:
                        raise ValueError(
                            f"Conflicting label or split leakage for {image_id}: "
                            f"{owners[image_id]} and {owner}"
                        )
                    owners[image_id] = owner
                    ids.add(image_id)
            manifests[(split, label)] = ids
    return manifests, owners


# --- DATA: load one example on demand ---

class CatDataset(Dataset):
    """ImageFolder-like dataset with an explicit, architecture-independent label map."""

    def __init__(self, samples, transform, split, data_root, available_counts, missing_counts, ignored_count):
        # Store paths and labels here, not all image pixels. The DataLoader later
        # asks __getitem__ for individual examples and stacks them into batches.
        self.samples = samples
        self.imgs = self.samples
        self.targets = [target for _, target in samples]
        self.class_to_idx = CLASS_TO_IDX.copy()
        self.classes = list(CLASS_TO_IDX)
        self.transform = transform
        self.split = split
        self.data_root = str(data_root)
        self.available_counts = available_counts
        self.missing_counts = missing_counts
        self.ignored_count = ignored_count

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, target = self.samples[index]
        try:
            with Image.open(path) as image:
                # RGB guarantees three channels even for grayscale/RGBA files.
                # The returned image tensor has shape [3, height, width].
                image = image.convert("RGB")
                image = self.transform(image)
        except (OSError, ValueError) as error:
            raise RuntimeError(f"Could not decode image {path}: {error}") from error
        return image, target


# --- DATA: turn a photograph into the model's numeric input ---

def build_transform(image_size=128, training=False, preprocessing="stretch"):
    """Share identical resize/normalization between datasets and prediction."""
    if not isinstance(image_size, int) or image_size <= 0:
        raise ValueError("image_size must be a positive integer")
    if preprocessing not in ("stretch", "letterbox"):
        raise ValueError("preprocessing must be letterbox or historical stretch")
    # New training uses letterbox. Explicit stretch remains available to replay
    # old checkpoints exactly; neither operation crops the source photograph.
    operations = ([FullFrameResize(image_size)] if preprocessing == "letterbox" else
                  [transforms.Resize((image_size, image_size), interpolation=InterpolationMode.BILINEAR)])
    if training:
        # Random variations teach tolerance to flips and small lighting changes.
        # Validation/test/prediction omit these so their inputs stay repeatable.
        operations.extend([
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
        ])
    # For these RGB images, ToTensor maps pixels from 0..255 into 0..1, then
    # Normalize applies (channel_value - mean) / standard_deviation.
    operations.extend([transforms.ToTensor(), transforms.Normalize(NORMALIZE_MEAN, NORMALIZE_STD)])
    result = transforms.Compose(operations)
    result.preprocessing = preprocessing
    return result


# --- DATA: assemble a split without moving images between splits ---

def build_dataset(data_root, split, image_size=128, limit_per_class=None, seed=42, preprocessing="stretch"):
    """Build one official split, optionally selecting a seeded subset per class.

    ``data_root`` accepts the project root, data, assets, or downloaded_images.
    The former ImageLabels layout is also accepted for external datasets.
    Missing downloads are reported in ``dataset_summary`` but are not required;
    both classes must have at least one available image. Evaluation transforms
    are deterministic; only training images receive flip/color augmentation.
    """
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    if not isinstance(image_size, int) or image_size <= 0:
        raise ValueError("image_size must be a positive integer")
    if limit_per_class is not None and (not isinstance(limit_per_class, int) or limit_per_class <= 0):
        raise ValueError("limit_per_class must be a positive integer or None")
    image_root, manifest_root = _resolve_roots(data_root)
    manifests, owners = _read_manifests(manifest_root)
    samples, available_counts, missing_counts = [], {}, {}
    ignored_count = 0
    for label, target in CLASS_TO_IDX.items():
        folder = image_root / split / label
        expected = manifests[(split, label)]
        available = {}
        for path in sorted(folder.glob("*.jpg")):
            image_id = path.stem.lower()
            owner = owners.get(image_id)
            if owner is not None and owner != (split, label):
                raise ValueError(f"Misplaced image {path}: its manifest assigns it to {owner}")
            if image_id not in expected:
                # A file existing on disk is not enough: it must have a listed
                # label. A missing cat annotation is not assumed to mean not_cat.
                ignored_count += 1
                continue
            if image_id in available:
                raise ValueError(f"Duplicate image ID {image_id} in {folder}")
            available[image_id] = path
        paths = sorted(available.values())
        # Availability is measured before an optional experiment subset is chosen.
        # Missing downloads are excluded, never replaced with invented examples.
        available_counts[label] = len(paths)
        missing_counts[label] = len(expected) - len(paths)
        if not paths:
            raise ValueError(f"No manifest-listed JPG images for {split}/{label} in {folder}")
        if limit_per_class is not None and len(paths) > limit_per_class:
            # Both architectures can select the same examples using the same seed
            # and available files. A seed alone cannot freeze future downloads.
            paths = sorted(random.Random(f"{seed}:{split}:{label}").sample(paths, limit_per_class))
        samples.extend((str(path), target) for path in paths)
    if ignored_count:
        warnings.warn(f"Ignored {ignored_count} JPG files absent from the manifests in {split}", stacklevel=2)

    return CatDataset(
        samples, build_transform(image_size, training=split == "train", preprocessing=preprocessing), split, image_root,
        available_counts, missing_counts, ignored_count,
    )


# --- DATA: expose counts for the run's config.json ---

def dataset_summary(dataset):
    """Return JSON-serializable counts distinguishing loaded and missing files."""
    return {
        "split": dataset.split,
        "preprocessing": getattr(dataset.transform, "preprocessing", "stretch"),
        "data_root": dataset.data_root,
        "total": len(dataset),
        "class_to_idx": dataset.class_to_idx.copy(),
        # class_counts describes this run's selection; available_counts describes
        # everything found on disk, which may be larger when a subset is requested.
        "class_counts": {label: dataset.targets.count(index) for label, index in dataset.class_to_idx.items()},
        "available_counts": dataset.available_counts.copy(),
        "missing_counts": dataset.missing_counts.copy(),
        "ignored_files": dataset.ignored_count,
    }


def select_manifest(dataset, manifest_path):
    """Select an exact saved list from an already label-checked dataset.

    This lets a larger experiment freeze its image list before either model
    trains. It also supports explicit class counts when downloads do not permit
    a perfectly equal split. A CSV cannot introduce new files, change labels,
    borrow validation/test images, or repeat an image to inflate the count.

    Historical CSVs record absolute paths from the computer that made the run.
    When that prefix differs, an exact ``downloaded_images/split/class/id.jpg``
    suffix is resolved beneath this dataset's image root. Paths already beneath
    the current root and ``split/class/id.jpg`` relative paths also work. The
    source CSV remains unchanged, preserving its historical SHA-256 fingerprint.
    """
    allowed = {str(Path(path).resolve()): target for path, target in dataset.samples}
    image_root = Path(dataset.data_root).resolve()
    samples, seen = [], set()
    with Path(manifest_path).open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != ["path", "target"]:
            raise ValueError("Image manifest must have exactly the columns path,target")
        for row in reader:
            raw_path = row["path"]
            # A manifest is an image selection, never a request to traverse the
            # filesystem. Normalize separators so Windows CSVs work on macOS too.
            parts = PurePosixPath(raw_path.replace("\\", "/")).parts
            if ".." in parts:
                raise ValueError(f"Parent traversal is not allowed in manifest paths: {raw_path}")
            path = str(Path(raw_path).expanduser().resolve())
            if path not in allowed:
                markers = [index for index, part in enumerate(parts)
                           if part == "downloaded_images"]
                if len(markers) > 1:
                    raise ValueError(f"Ambiguous downloaded_images path in manifest: {raw_path}")
                suffix = parts[markers[0] + 1:] if markers else parts
                if (len(suffix) == 3 and suffix[0] in SPLITS
                        and suffix[1] in CLASS_TO_IDX
                        and re.fullmatch(r"[0-9a-fA-F]{16}\.jpg", suffix[2])):
                    candidate = Path(dataset.data_root).joinpath(*suffix).resolve()
                    # Reject symlink escapes as well as explicit '..' segments.
                    if not candidate.is_relative_to(image_root):
                        raise ValueError(f"Manifest image escapes the dataset root: {raw_path}")
                    path = str(candidate)
            if path in allowed and not Path(path).is_relative_to(image_root):
                raise ValueError(f"Manifest image escapes the dataset root: {raw_path}")
            if path not in allowed:
                raise ValueError(f"Manifest image is not in the checked {dataset.split} split: {path}")
            target = int(row["target"])
            if target != allowed[path]:
                raise ValueError(f"Manifest label conflicts with the official label: {path}")
            if path in seen:
                raise ValueError(f"Repeated image in manifest: {path}")
            seen.add(path)
            samples.append((path, target))
    if {target for _, target in samples} != set(CLASS_TO_IDX.values()):
        raise ValueError("The selected manifest must contain both classes")
    return CatDataset(samples, dataset.transform, dataset.split, dataset.data_root,
                      dataset.available_counts, dataset.missing_counts, dataset.ignored_count)
