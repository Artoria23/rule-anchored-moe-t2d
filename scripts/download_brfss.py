"""Download the four official BRFSS annual XPT archives used by this project."""

from __future__ import annotations

import argparse
import shutil
import urllib.request
import zipfile
from pathlib import Path


URLS = {
    2015: "https://www.cdc.gov/brfss/annual_data/2015/files/LLCP2015XPT.zip",
    2017: "https://www.cdc.gov/brfss/annual_data/2017/files/LLCP2017XPT.zip",
    2019: "https://www.cdc.gov/brfss/annual_data/2019/files/LLCP2019XPT.zip",
    2021: "https://www.cdc.gov/brfss/annual_data/2021/files/LLCP2021XPT.zip",
}


def download(output_dir: Path, overwrite: bool = False) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for year, url in URLS.items():
        archive = output_dir / f"LLCP{year}XPT.zip"
        year_dir = output_dir / str(year)
        if archive.exists() and not overwrite:
            print(f"skip existing {archive}")
        else:
            print(f"download {url}")
            with urllib.request.urlopen(url) as response, archive.open("wb") as destination:
                shutil.copyfileobj(response, destination)
        year_dir.mkdir(exist_ok=True)
        with zipfile.ZipFile(archive) as bundle:
            bundle.extractall(year_dir)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("data/raw/brfss"))
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    download(args.output_dir, args.overwrite)
