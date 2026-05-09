#!/usr/bin/env python3
"""
Downloads the Battlecode 2025 desktop replay client for the requested host OS
and unpacks it into /scaffold/client/. Intended to run inside the Docker image:

    docker compose run --rm client-download linux
    docker compose run --rm client-download win
    docker compose run --rm client-download mac

Unlike the scaffold's run.py, which auto-detects via platform.system() (so
always "linux" inside a Linux container), this script takes the target
platform as an explicit argument — a Windows teammate can run the Linux
container and still get their Windows client binary.
"""
import argparse
import json
import os
import shutil
import stat
import sys
import urllib.request
import zipfile
from pathlib import Path


VERSION_API = "https://api.battlecode.org/api/episode/e/bc25python/?format=json"
DOWNLOAD_BASE = "https://releases.battlecode.org"


class ZipFileWithPermissions(zipfile.ZipFile):
    """Preserve file permissions and symlinks from the zip (same logic as run.py)."""

    def _extract_member(self, member, targetpath, pwd):
        if not isinstance(member, zipfile.ZipInfo):
            member = self.getinfo(member)
        targetpath = super()._extract_member(member, targetpath, pwd)
        attr = member.external_attr >> 16
        if stat.S_ISLNK(attr):
            with self.open(member) as source:
                link_target = source.read().decode("utf-8")
            os.unlink(targetpath)
            os.symlink(link_target, targetpath)
        elif attr:
            os.chmod(targetpath, attr)
        return targetpath


def get_latest_version() -> str:
    with urllib.request.urlopen(VERSION_API) as r:
        return json.loads(r.read())["release_version_client"]


def download(platform: str, dest: Path) -> None:
    version = get_latest_version()
    filename = f"battlecode25-client-{platform}-tauri-{version}.zip"
    url = f"{DOWNLOAD_BASE}/maven/org/battlecode/battlecode25-client-{platform}-tauri/{version}/{filename}"
    print(f"Downloading {platform} client v{version}")
    print(f"  from {url}")

    tmp_zip = Path("/tmp") / filename
    with urllib.request.urlopen(url) as r, open(tmp_zip, "wb") as f:
        shutil.copyfileobj(r, f)

    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    with ZipFileWithPermissions(tmp_zip, "r") as z:
        z.extractall(dest)
    tmp_zip.unlink()

    print(f"Installed to {dest}")
    print(f"  (run the native executable from your host OS, not from the container)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "platform",
        choices=["linux", "win", "mac"],
        help="Target host OS (not the container's OS)",
    )
    parser.add_argument(
        "--dest",
        type=Path,
        default=Path("/scaffold/client"),
        help="Install directory (default: /scaffold/client)",
    )
    args = parser.parse_args()

    try:
        download(args.platform, args.dest)
    except urllib.error.HTTPError as e:
        print(f"HTTP error: {e}", file=sys.stderr)
        sys.exit(1)
