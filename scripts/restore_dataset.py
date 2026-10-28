"""Download, verify and restore the frozen dataset from this private GitHub release.

Run with Python 3.12+: python scripts/restore_dataset.py --download
GitHub CLI must be signed in to an account with access to this repository.
Archive parts stay in ignored work/dataset-release for resume and verification.
"""
from __future__ import annotations
import argparse
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parents[1]
REPO = "electrichunter1/cat-cnn-vit"
TAG = "dataset-20261028"


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verified_parts(folder, *, verbose=False):
    """Validate the release manifest and part hashes before reading the tar."""
    folder = Path(folder)
    manifest = json.loads((folder / "dataset-archive.json").read_text(encoding="utf-8"))
    if manifest["repository"] != REPO or manifest["release"] != TAG:
        raise ValueError("Archive manifest identifies a different dataset")
    if type(manifest.get("jpg_count")) is not int or manifest["jpg_count"] < 0:
        raise ValueError("Archive manifest must record a nonnegative JPG count")
    records = manifest.get("parts")
    if not isinstance(records, list) or not records:
        raise ValueError("Archive manifest must list at least one part")
    parts, seen = [], set()
    for record in records:
        name = record["name"]
        # Use one portable filename grammar, including when verifying on macOS.
        if not isinstance(name, str) or not re.fullmatch(r"dataset\.tar\.gz\.part-[a-z]+", name):
            raise ValueError("Unsafe archive part name")
        if name in seen:
            raise ValueError(f"Repeated archive part: {name}")
        seen.add(name)
        if (type(record.get("bytes")) is not int or record["bytes"] < 1
                or not isinstance(record.get("sha256"), str)
                or not re.fullmatch(r"[0-9a-f]{64}", record["sha256"])):
            raise ValueError(f"Invalid size or SHA-256 in archive manifest: {name}")
        path = folder / name
        if path.stat().st_size != record["bytes"] or digest(path) != record["sha256"]:
            raise ValueError(f"Archive part failed verification: {name}; remove it and retry download")
        parts.append(path)
        if verbose:
            print(f"Verified {name}", flush=True)
    total = sum(record["bytes"] for record in records)
    if "total_archive_bytes" in manifest and manifest["total_archive_bytes"] != total:
        raise ValueError("Archive part sizes do not match total_archive_bytes")
    return manifest, parts


def safe_member_path(member):
    """Accept only portable regular files/directories beneath data/assets."""
    raw = member.name
    path = PurePosixPath(raw)
    # Backslashes, drive/ADS colons and Windows device/alias filenames must be
    # rejected on every OS, rather than changing meaning after a Windows clone.
    reserved = {"CON", "PRN", "AUX", "NUL"}
    reserved.update(f"{prefix}{n}" for prefix in ("COM", "LPT") for n in range(1, 10))
    if ("\\" in raw or "\x00" in raw or ".." in path.parts
            or any(":" in part or part.endswith((".", " "))
                   or part.split(".", 1)[0].upper() in reserved for part in path.parts)):
        raise ValueError(f"Unsafe member: {raw}")
    if not (member.isdir() or member.isfile()):
        raise ValueError(f"Unexpected member type: {raw}")
    if path == PurePosixPath("data") and member.isdir():
        return path
    if path.parts[:2] != ("data", "assets"):
        raise ValueError(f"Unsafe member: {raw}")
    return path


class JoinedParts(io.RawIOBase):
    def __init__(self, paths):
        self.paths = iter(paths)
        self.current = None

    def readable(self):
        return True

    def readinto(self, buffer):
        if self.closed:
            raise ValueError("I/O operation on closed archive parts")
        if not len(buffer):
            return 0
        while True:
            if self.current is None:
                try:
                    self.current = next(self.paths).open("rb")
                except StopIteration:
                    return 0
            n = self.current.readinto(buffer)
            if n:
                return n
            self.current.close()
            self.current = None

    def close(self):
        if self.current is not None:
            self.current.close()
        super().close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--archive-dir", type=Path, default=ROOT / "work/dataset-release")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    folder = args.archive_dir.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    # This Mac has a root-owned legacy ~/.config. Its CLI config is stored here;
    # the token itself remains in the native keychain. Windows uses normal gh.
    mac_config = Path.home() / "Library/Application Support/GitHub CLI"
    if "GH_CONFIG_DIR" not in env and (mac_config / "hosts.yml").exists():
        env["GH_CONFIG_DIR"] = str(mac_config)
    if args.download:
        subprocess.run(["gh", "release", "download", TAG, "--repo", REPO,
                        "--dir", str(folder), "--skip-existing"], check=True, env=env)
    manifest, parts = verified_parts(folder, verbose=True)
    if args.verify_only:
        print("All archive parts match the recorded SHA-256 hashes.")
        return
    # Extract into staging first. Never overwrite an existing file that differs.
    # Python's data filter and our prefix/type checks reject path traversal/links.
    with tempfile.TemporaryDirectory(prefix="dataset-restore-", dir=folder) as tmp:
        stage = Path(tmp)
        seen = {}
        with JoinedParts(parts) as joined, io.BufferedReader(joined) as stream:
            with tarfile.open(fileobj=stream, mode="r|gz") as archive:
                for member in archive:
                    p = safe_member_path(member)
                    if p == PurePosixPath("data") and member.isdir():
                        continue
                    key = p.as_posix().casefold()
                    if key in seen:
                        if seen[key] == (p.as_posix(), True) and member.isdir():
                            continue
                        raise ValueError(f"Repeated or case-aliased archive member: {member.name}")
                    seen[key] = (p.as_posix(), member.isdir())
                    archive.extract(member, stage, filter="data")
        files = sorted(p for p in (stage / "data/assets").rglob("*") if p.is_file())
        image_root = Path("data/assets/downloaded_images")
        expected = {p.relative_to(stage / image_root).as_posix().casefold()
                    for p in files if p.is_relative_to(stage / image_root) and p.suffix.lower() == ".jpg"}
        if len(expected) != manifest["jpg_count"]:
            raise ValueError(f"Archive JPG count {len(expected)} differs from frozen {manifest['jpg_count']}")
        existing = {p.relative_to(ROOT / image_root).as_posix().casefold()
                    for p in (ROOT / image_root).rglob("*") if p.is_file() and p.suffix.lower() == ".jpg"}
        if existing - expected:
            raise ValueError("Existing JPG files outside the frozen archive are preserved; use a clean checkout to restore")
        for source in files:
            target = ROOT / source.relative_to(stage)
            if not target.resolve().is_relative_to(ROOT.resolve()):
                raise ValueError(f"Destination escapes the checkout: {target}")
            if target.is_symlink():
                raise ValueError(f"Refusing to replace a symbolic link: {target}")
            if target.exists() and (not target.is_file() or digest(target) != digest(source)):
                raise ValueError(f"Existing file differs; preserved without overwrite: {target}")
        added = 0
        for source in files:
            target = ROOT / source.relative_to(stage)
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                destination = target.open("xb")
            except FileExistsError:
                if not target.is_file() or target.is_symlink() or digest(target) != digest(source):
                    raise ValueError(f"Existing file differs; preserved without overwrite: {target}")
                continue
            try:
                with destination, source.open("rb") as incoming:
                    shutil.copyfileobj(incoming, destination, length=1024 * 1024)
            except BaseException:
                target.unlink(missing_ok=True)
                raise
            source.unlink()  # Only the disposable staged copy; archive parts remain intact.
            added += 1
    count = sum(p.is_file() and p.suffix.lower() == ".jpg"
                for p in (ROOT / "data/assets/downloaded_images").rglob("*"))
    if count != manifest["jpg_count"]:
        raise ValueError(f"Restored JPG count {count} differs from frozen {manifest['jpg_count']}")
    print(f"Restored {added} missing files; {count:,} JPG images available.")


if __name__ == "__main__":
    main()
