"""Download NHANES XPT files listed in a URL manifest.

The official NHANES component filenames vary by cycle. Export/copy the required
file URLs from the CDC continuous-NHANES cycle pages into a two-column CSV:
``filename,url``. This downloader preserves those filenames under data/raw/nhanes.
"""

from __future__ import annotations

import argparse
import csv
import shutil
import urllib.request
from pathlib import Path


def download(manifest: Path, output_dir: Path, overwrite: bool = False) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    with manifest.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or set(rows[0]) != {"filename", "url"}:
        raise ValueError("manifest must contain exactly the columns filename,url")
    for row in rows:
        target = output_dir / Path(row["filename"]).name
        if target.exists() and not overwrite:
            print(f"skip existing {target}")
            continue
        print(f"download {row['url']}")
        with urllib.request.urlopen(row["url"]) as response, target.open("wb") as destination:
            shutil.copyfileobj(response, destination)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("data/raw/nhanes"))
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    download(args.manifest, args.output_dir, args.overwrite)
