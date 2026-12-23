"""Create strict BRFSS time-out-of-sample splits from a harmonised CSV."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from data_utils import (
    BRFSS_FEATURES,
    TARGET,
    assign_rule_label,
    impute_from_training,
    require_columns,
    validate_binary_target,
    write_group_splits,
)


def build(input_path: Path, output_dir: Path) -> None:
    frame = pd.read_csv(input_path)
    require_columns(frame, [TARGET, *BRFSS_FEATURES, "source_year"], input_path)
    validate_binary_target(frame)
    frame = frame.dropna(subset=[TARGET, "Age", "BMI"]).copy()
    frame["source_year"] = frame["source_year"].astype(int)
    years = set(frame["source_year"].unique())
    required_years = {2015, 2017, 2019, 2021}
    if not required_years.issubset(years):
        raise ValueError(f"input must contain years {sorted(required_years)}; found {sorted(years)}")
    frame["rule_label"] = assign_rule_label(frame)
    splits = {
        "train": frame.loc[frame["source_year"].isin([2015, 2017])].copy(),
        "val": frame.loc[frame["source_year"] == 2019].copy(),
        "test": frame.loc[frame["source_year"] == 2021].copy(),
    }
    splits = impute_from_training(splits, BRFSS_FEATURES)
    write_group_splits(
        splits,
        output_dir,
        BRFSS_FEATURES,
        "g{group}_{split}.csv",
        extra_columns=["source_year"],
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Harmonised BRFSS CSV")
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed/brfss_oot"))
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    build(args.input, args.output_dir)
