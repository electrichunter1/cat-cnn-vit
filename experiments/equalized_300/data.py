"""Hash-verified shared train/tune pixels; no confirmation/test loading."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch


FOLDS_SHA256 = "3c5490552bb1da3904f9c17a384e201d0ec53e7a5811541e9066e86d399f7d9f"
FILENAMES = ("images.npy", "raw_ids.npy", "source_labels.npy", "folds.npz")


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def verify_cache(folder):
    folder = Path(folder)
    receipt = read(folder / "receipt.json")
    if not receipt.get("complete"):
        raise ValueError("Incomplete transfer receipt")
    files = receipt.get("files", {})
    for name in FILENAMES:
        record = files.get(name)
        expected = record.get("sha256") if isinstance(record, dict) else record
        if not expected or sha(folder / name) != expected:
            raise ValueError(f"Transferred file hash differs: {name}")
    if sha(folder / "folds.npz") != FOLDS_SHA256:
        raise ValueError("Training folds differ from the shared frozen grid")
    images = np.load(folder / "images.npy", mmap_mode="r", allow_pickle=False)
    ids = np.load(folder / "raw_ids.npy", allow_pickle=False)
    labels = np.load(folder / "source_labels.npy", allow_pickle=False)
    with np.load(folder / "folds.npz", allow_pickle=False) as archive:
        folds = {name: archive[name] for name in archive.files}
    if set(folds) != {"tune", "train_5000", "train_10000", "train_19994"}:
        raise ValueError("Unexpected folds: confirmation/test must be excluded")
    if images.dtype != np.uint8 or images.shape != (25990, 3, 224, 224):
        raise ValueError("Expected the exact 25,990-row uint8 NCHW 224px cache")
    if ids.shape != labels.shape or ids.shape != (25990,) or ids.dtype.kind not in "iu":
        raise ValueError("Invalid source identity or label shapes")
    if not np.array_equal(ids, np.unique(ids)) or labels.dtype.kind not in "iu" or not np.all((0 <= labels) & (labels < 1000)):
        raise ValueError("Source IDs must be sorted unique and labels in 0..999")
    for n in (5000, 10000, 19994):
        train = folds[f"train_{n}"]
        if len(train) != n or len(np.unique(train)) != n or np.intersect1d(train, folds["tune"]).size:
            raise ValueError("Fold size/uniqueness/disjointness failed")
    if len(folds["tune"]) != 5996 or len(np.unique(folds["tune"])) != 5996:
        raise ValueError("Validation fold changed")
    if not np.isin(folds["train_5000"], folds["train_10000"]).all() or not np.isin(folds["train_10000"], folds["train_19994"]).all():
        raise ValueError("Training sizes must be nested")
    expected_ids = np.union1d(folds["train_19994"], folds["tune"])
    if not np.array_equal(expected_ids, ids):
        raise ValueError("Pixel-cache source IDs do not match the allowed folds")
    for n, expected in ((5000, (1000, 2000, 2000)), (10000, (2000, 4000, 4000)), (19994, (3997, 7997, 8000))):
        selected = labels[np.searchsorted(ids, folds[f"train_{n}"])]
        cats = np.isin(selected, range(281, 286))
        dogs = (selected >= 151) & (selected <= 268)
        if (int(cats.sum()), int(dogs.sum()), int((~cats & ~dogs).sum())) != expected:
            raise ValueError(f"Training class counts changed for n={n}")
    return receipt, images, ids, labels, folds


class SharedData:
    def __init__(self, folder, device):
        self.folder, self.device = Path(folder), torch.device(device)
        self.receipt, pixels, self.ids, self.classes, self.folds = verify_cache(folder)
        # Keep uint8 pixels on the accelerator, with conversion/augmentation per
        # batch; this avoids repeated image decoding and host transfers.
        self.images = torch.from_numpy(np.array(pixels, copy=True)).to(self.device)
        self.targets = torch.as_tensor(np.isin(self.classes, range(281, 286)).astype(np.int64), device=self.device)
        self.mean = torch.tensor((.485, .456, .406), device=self.device)[None, :, None, None]
        self.std = torch.tensor((.229, .224, .225), device=self.device)[None, :, None, None]

    def select(self, n):
        if n not in (5000, 10000, 19994):
            raise ValueError("Unknown training size")
        self.train_ids = self.folds[f"train_{n}"]
        self.train_loc = np.searchsorted(self.ids, self.train_ids)
        self.train_targets = np.isin(self.classes[self.train_loc], range(281, 286)).astype(np.int64)
        self.tune_ids = self.folds["tune"]
        self.tune_loc = np.searchsorted(self.ids, self.tune_ids)
        return self

    def batch(self, locations, generator=None):
        index = torch.as_tensor(locations, device=self.device, dtype=torch.int64)
        x = self.images[index].float().div_(255)
        if generator is not None:
            # A dedicated CPU stream is portable across MPS/CUDA; full photo
            # coverage and the NumPy sampling order are separately audited.
            r = torch.rand((len(x), 4), generator=generator).to(self.device)
            x = torch.where((r[:, 0] < .5)[:, None, None, None], x.flip(-1), x)
            for op in torch.randperm(3, generator=generator).tolist():
                factor = (.9 + .2 * r[:, op + 1])[:, None, None, None]
                if op == 0:
                    x = (x * factor).clamp_(0, 1)
                else:
                    gray = (x * x.new_tensor((.2989, .587, .114))[None, :, None, None]).sum(1, keepdim=True)
                    baseline = gray.mean((-2, -1), keepdim=True) if op == 1 else gray
                    x = (factor * x + (1 - factor) * baseline).clamp_(0, 1)
        return ((x - self.mean) / self.std).contiguous(memory_format=torch.channels_last), self.targets[index]
