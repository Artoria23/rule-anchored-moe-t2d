"""Create temporal NHANES splits from a harmonised multi-cycle CSV."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from data_utils import (
    NHANES_FEATURES,
    TARGET,
    assign_rule_label,
    impute_from_training,
    require_columns,
    validate_binary_target,
    write_group_splits,
)


CYCLE_TO_SPLIT = {
    "C": "train", "D": "train", "E": "train", "F": "train", "G": "train",
    "H": "val", "I": "test", "J": "test",
    "2003-2004": "train", "2005-2006": "train", "2007-2008": "train",
    "2009-2010": "train", "2011-2012": "train", "2013-2014": "val",
    "2015-2016": "test", "2017-2018": "test",
}


def build(input_path: Path, output_dir: Path) -> None:
    frame = pd.read_csv(input_path)
    require_columns(frame, [TARGET, *NHANES_FEATURES, "source_cycle"], input_path)
    validate_binary_target(frame)
    frame = frame.dropna(subset=[TARGET, "Age", "BMI"]).copy()
    frame["source_cycle"] = frame["source_cycle"].astype(str).str.strip()
    unknown = sorted(set(frame["source_cycle"]) - set(CYCLE_TO_SPLIT))
    if unknown:
        raise ValueError(f"unknown NHANES cycle labels: {unknown}")
    frame["rule_label"] = assign_rule_label(frame)
    # Keep all groups and mask invalid LBXIN measurements (μU/mL) before pooling training rows.
    frame.loc[~frame["FastingInsulin"].between(0.5, 400), "FastingInsulin"] = np.nan
    frame["split"] = frame["source_cycle"].map(CYCLE_TO_SPLIT)
    splits = {name: frame.loc[frame["split"] == name].copy() for name in ("train", "val", "test")}
    splits = impute_from_training(splits, NHANES_FEATURES)
    write_group_splits(
        splits,
        output_dir,
        NHANES_FEATURES,
        "nhanes_g{group}_{split}.csv",
        extra_columns=["source_cycle"],
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Harmonised NHANES CSV")
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed/nhanes"))
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    build(args.input, args.output_dir)
