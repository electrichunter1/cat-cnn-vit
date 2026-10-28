"""Verify frozen photograph bytes inside split GitHub-release archives."""
from pathlib import Path
import argparse
import hashlib
import io
import json
import sys
import tarfile

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.restore_dataset import JoinedParts, ROOT, safe_member_path, verified_parts


def audit_archive(folder, historical_path):
    manifest, parts = verified_parts(folder)
    historical = json.loads(Path(historical_path).read_text(encoding="utf-8"))
    expected = {}
    for record in historical["files"]:
        name = record["path"].replace("\\", "/").split("/downloaded_images/", 1)[1]
        if name in expected:
            raise ValueError(f"Repeated historical image: {name}")
        expected[name] = record["sha256"]
    if len(expected) != manifest["jpg_count"]:
        raise ValueError("Historical image count and archive manifest differ")
    seen, members = set(), set()
    counts = {split: 0 for split in ("train", "validation", "test")}
    prefix = "data/assets/downloaded_images/"
    with JoinedParts(parts) as joined, io.BufferedReader(joined) as stream:
        with tarfile.open(fileobj=stream, mode="r|gz") as archive:
            for member in archive:
                name = safe_member_path(member).as_posix()
                if member.isdir():
                    continue
                key = name.casefold()
                if key in members:
                    raise ValueError(f"Repeated or case-aliased archive member: {name}")
                members.add(key)
                if not name.startswith(prefix) or not name.endswith(".jpg"):
                    continue
                image = name[len(prefix):]
                if image not in expected or image in seen:
                    raise ValueError(f"Unexpected or repeated photograph: {image}")
                with archive.extractfile(member) as handle:
                    actual = hashlib.file_digest(handle, "sha256").hexdigest()
                if actual != expected[image]:
                    raise ValueError(f"Photograph SHA-256 differs from historical evidence: {image}")
                split = image.split("/", 1)[0]
                if split not in counts:
                    raise ValueError(f"Unexpected photograph split: {split}")
                seen.add(image)
                counts[split] += 1
    if seen != set(expected):
        raise ValueError(f"Archive contains {len(seen)} of {len(expected)} expected photographs")
    return {
        "archive_parts": len(parts), "archive_bytes": sum(p.stat().st_size for p in parts),
        "photographs_verified": len(seen), "split_counts": counts,
        "comparison": "Every JPG SHA-256 read from the serialized archive matches the October14 fully decoded image audit",
        "fresh_full_decode": False, "all_parts_sha256_verified": True,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive_dir", type=Path)
    parser.add_argument("--historical-audit", type=Path,
                        default=ROOT / "reports/cnn_vs_vit_all_images_20261014/image_audit.json")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "reports/interpretability_20261028/archive_verification.json")
    args = parser.parse_args()
    result = audit_archive(args.archive_dir, args.historical_audit)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
