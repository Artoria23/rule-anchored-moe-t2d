"""Prepare BRFSS inputs for the main notebook from the harmonized CSV in DATA.md.

Split each subgroup 40/30/30 by outcome stratification. G1 and G2 use 2015.
G0 pools 2015, 2017, 2019 and 2021 at natural prevalence by default. This pooled
split does not reconstruct the historical G0 assignments made wave by wave.
The study had 995 positives in 46,162 training rows (2.16%) and 745 positives
in each of the 34,622-row validation and test sets (2.15%).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from data_utils import (
    BRFSS_FEATURES,
    TARGET,
    assign_rule_label,
    impute_from_training,
    require_columns,
    stratified_three_way,
    validate_binary_target,
)


NAMES = {
    0: {"train": "g0_train_expanded_natural.csv", "val": "g0_val_expanded.csv", "test": "g0_test_expanded.csv"},
    1: {"train": "g1_train_carved.csv", "val": "g1_val_carved.csv", "test": "g1_test_2015.csv"},
    2: {"train": "g2_train_carved.csv", "val": "g2_val_carved.csv", "test": "g2_test_2015.csv"},
}


def downsample_to_prevalence(frame: pd.DataFrame, prevalence: float | None, seed: int) -> pd.DataFrame:
    if prevalence is None:
        return frame
    if not 0 < prevalence < 1:
        raise ValueError("--g0-target-prevalence must be between zero and one")
    positive = frame.loc[frame[TARGET] == 1]
    negative = frame.loc[frame[TARGET] == 0]
    required_negative = int(round(len(positive) * (1.0 - prevalence) / prevalence))
    if required_negative > len(negative):
        raise ValueError("requested G0 prevalence would require more negative rows than available")
    sampled_negative = negative.sample(n=required_negative, random_state=seed, replace=False)
    return pd.concat([positive, sampled_negative]).sample(frac=1.0, random_state=seed).reset_index(drop=True)


def build(input_path: Path, output_dir: Path, seed: int, g0_target_prevalence: float | None) -> None:
    frame = pd.read_csv(input_path)
    require_columns(frame, [TARGET, *BRFSS_FEATURES, "source_year"], input_path)
    validate_binary_target(frame)
    frame = frame.dropna(subset=[TARGET, "Age", "BMI"]).copy()
    frame["source_year"] = frame["source_year"].astype(int)
    frame["rule_label"] = assign_rule_label(frame)

    output_dir.mkdir(parents=True, exist_ok=True)
    for group in (0, 1, 2):
        group_frame = frame.loc[frame["rule_label"] == group].copy()
        if group == 0:
            group_frame = group_frame.loc[group_frame["source_year"].isin([2015, 2017, 2019, 2021])]
            group_frame = downsample_to_prevalence(group_frame, g0_target_prevalence, seed)
        else:
            group_frame = group_frame.loc[group_frame["source_year"] == 2015]
        splits = stratified_three_way(group_frame, seed=seed)
        splits = impute_from_training(splits, BRFSS_FEATURES)
        for split_name, part in splits.items():
            part[[TARGET, *BRFSS_FEATURES, "source_year"]].to_csv(
                output_dir / NAMES[group][split_name], index=False
            )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Harmonised BRFSS CSV")
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed/brfss"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--g0-target-prevalence",
        type=float,
        default=None,
        help="Optional sensitivity setting. Omit to preserve the natural pooled G0 prevalence.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    build(args.input, args.output_dir, args.seed, args.g0_target_prevalence)
