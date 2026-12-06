#!/usr/bin/env python3
"""Download FEVER train/dev files and the preprocessed Wikipedia dump."""
from __future__ import annotations

import argparse
import shutil
import urllib.request
import zipfile
from pathlib import Path

URLS = {
    "train.jsonl": "https://fever.ai/download/fever/train.jsonl",
    "shared_task_dev.jsonl": "https://fever.ai/download/fever/shared_task_dev.jsonl",
    "wiki-pages.zip": "https://fever.ai/download/fever/wiki-pages.zip",
}


def download(url: str, destination: Path, force: bool = False) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size > 0 and not force:
        print(f"[skip] {destination} already exists ({destination.stat().st_size:,} bytes)")
        return

    if destination.exists():
        destination.unlink()

    print(f"[download] {url}\n         -> {destination}")
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request) as response, destination.open("wb") as out:
        total = int(response.headers.get("Content-Length", "0"))
        copied = 0
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
            copied += len(chunk)
            if total:
                pct = 100.0 * copied / total
                print(f"\r         {copied / (1024**3):.2f} GiB / {total / (1024**3):.2f} GiB ({pct:.1f}%)", end="")
            else:
                print(f"\r         {copied / (1024**3):.2f} GiB", end="")
    print()
    if destination.stat().st_size == 0:
        raise RuntimeError(f"Downloaded an empty file: {destination}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--skip-wikipedia", action="store_true", help="Download only train/dev JSONL files.")
    parser.add_argument("--force", action="store_true", help="Redownload existing files.")
    parser.add_argument("--no-extract", action="store_true", help="Keep wiki-pages.zip without extracting it.")
    args = parser.parse_args()

    names = ["train.jsonl", "shared_task_dev.jsonl"]
    if not args.skip_wikipedia:
        names.append("wiki-pages.zip")

    for name in names:
        download(URLS[name], args.data_dir / name, force=args.force)

    if not args.skip_wikipedia and not args.no_extract:
        archive = args.data_dir / "wiki-pages.zip"
        extracted = args.data_dir / "wiki-pages-extracted"
        marker = extracted / ".extracted"
        if marker.exists() and not args.force:
            print(f"[skip] Wikipedia archive already extracted at {extracted}")
        else:
            if extracted.exists():
                shutil.rmtree(extracted)
            extracted.mkdir(parents=True, exist_ok=True)
            print(f"[extract] {archive} -> {extracted}")
            with zipfile.ZipFile(archive) as zf:
                zf.extractall(extracted)
            marker.write_text("ok\n", encoding="utf-8")
            print("[done] Wikipedia dump extracted")

    print("\nExpected files:")
    print(f"  {args.data_dir / 'train.jsonl'}")
    print(f"  {args.data_dir / 'shared_task_dev.jsonl'}")
    if not args.skip_wikipedia and not args.no_extract:
        print(f"  {args.data_dir / 'wiki-pages-extracted'}")


if __name__ == "__main__":
    main()
