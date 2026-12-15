"""
Download the pre-built OpenHGR demo executable for this operating system from
the project's GitHub Releases (no extra dependencies).

    openhgr-download-demo [--dest FOLDER] [--tag v0.1.0]
or
    from openhgr.download import download_demo; download_demo()
"""
from __future__ import annotations

import argparse
import platform
import stat
import urllib.request
from pathlib import Path

REPO = "yaseen21khan/openhgr"

ASSET_BY_OS = {
    "Windows": "OpenHGR_Demo.exe",
    "Darwin": "OpenHGR_Demo_macos",
    "Linux": "OpenHGR_Demo_linux",
}


def download_demo(dest_folder: str | Path = ".", tag: str | None = None, repo: str = REPO) -> Path:
    """Download the executable for the current OS into dest_folder and return its path."""
    system = platform.system()
    if system not in ASSET_BY_OS:
        raise RuntimeError(f"Unsupported operating system: {system}")
    asset = ASSET_BY_OS[system]
    where = f"download/{tag}" if tag else "latest/download"
    url = f"https://github.com/{repo}/releases/{where}/{asset}"

    dest = Path(dest_folder)
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / asset
    print(f"Downloading {url} ...")
    urllib.request.urlretrieve(url, path)
    if system in ("Darwin", "Linux"):
        path.chmod(path.stat().st_mode | stat.S_IEXEC)

    print(f"Saved to {path.resolve()}")
    if system == "Windows":
        print("Run it by double-clicking. The .exe is unsigned: if SmartScreen warns,")
        print("choose 'More info' -> 'Run anyway'.")
    else:
        print(f"Run it from a terminal: ./{asset}")
    return path


def main() -> None:
    ap = argparse.ArgumentParser(description="Download the OpenHGR demo executable.")
    ap.add_argument("--dest", default=".", help="target folder (default: current folder)")
    ap.add_argument("--tag", default=None, help="release tag, e.g. v0.1.0 (default: latest)")
    ap.add_argument("--repo", default=REPO, help="GitHub <owner>/<repository>")
    args = ap.parse_args()
    download_demo(args.dest, args.tag, args.repo)


if __name__ == "__main__":
    main()
