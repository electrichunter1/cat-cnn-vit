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


class JoinedParts(io.RawIOBase):
    def __init__(self, paths):
        self.paths = iter(paths)
        self.current = None

    def readable(self):
        return True

    def readinto(self, buffer):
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
    manifest = json.loads((folder / "dataset-archive.json").read_text())
    if manifest["repository"] != REPO or manifest["release"] != TAG:
        raise ValueError("Archive manifest identifies a different dataset")
    parts = []
    for record in manifest["parts"]:
        name = record["name"]
        if Path(name).name != name or not name.startswith("dataset.tar.gz.part-"):
            raise ValueError("Unsafe archive part name")
        path = folder / name
        if path.stat().st_size != record["bytes"] or digest(path) != record["sha256"]:
            raise ValueError(f"Archive part failed verification: {name}; remove it and retry download")
        parts.append(path)
        print(f"Verified {name}", flush=True)
    if args.verify_only:
        print("All archive parts match the recorded SHA-256 hashes.")
        return
    # Extract into staging first. Never overwrite an existing file that differs.
    # Python's data filter and our prefix/type checks reject path traversal/links.
    with tempfile.TemporaryDirectory(prefix="dataset-restore-", dir=folder) as tmp:
        stage = Path(tmp)
        with JoinedParts(parts) as joined, io.BufferedReader(joined) as stream:
            with tarfile.open(fileobj=stream, mode="r|gz") as archive:
                for member in archive:
                    p = PurePosixPath(member.name)
                    if p == PurePosixPath("data") and member.isdir():
                        continue
                    if p.parts[:2] != ("data", "assets") or ".." in p.parts:
                        raise ValueError(f"Unsafe member: {member.name}")
                    if not (member.isdir() or member.isfile()):
                        raise ValueError(f"Unexpected member type: {member.name}")
                    archive.extract(member, stage, filter="data")
        files = sorted(p for p in (stage / "data/assets").rglob("*") if p.is_file())
        for source in files:
            target = ROOT / source.relative_to(stage)
            if not target.resolve().is_relative_to(ROOT.resolve()):
                raise ValueError(f"Destination escapes the checkout: {target}")
            if target.is_symlink():
                raise ValueError(f"Refusing to replace a symbolic link: {target}")
            if target.exists() and digest(target) != digest(source):
                raise ValueError(f"Existing file differs; preserved without overwrite: {target}")
        added = 0
        for source in files:
            target = ROOT / source.relative_to(stage)
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(source), target)
                added += 1
    count = len(list((ROOT / "data/assets/downloaded_images").rglob("*.jpg")))
    if count != manifest["jpg_count"]:
        raise ValueError(f"Restored JPG count {count} differs from frozen {manifest['jpg_count']}")
    print(f"Restored {added} missing files; {count:,} JPG images available.")


if __name__ == "__main__":
    main()
