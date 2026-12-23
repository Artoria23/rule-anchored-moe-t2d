"""Shared, deterministic data checks and split helpers.

These utilities do not contain model code and do not train any model.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


TARGET = "Diabetes_012_binary"
BRFSS_FEATURES = [
    "HighBP", "HighChol", "CholCheck", "Smoker", "Stroke",
    "HeartDiseaseorAttack", "PhysActivity", "Fruits", "Veggies",
    "HvyAlcoholConsump", "AnyHealthcare", "NoDocbcCost", "DiffWalk", "Sex",
    "Age", "GenHlth", "Education", "Income", "BMI", "MentHlth", "PhysHlth",
]
NHANES_FEATURES = [
    "Sex", "HighBP", "FamHx_T2D", "Smoker", "HvyAlcoholConsump", "PhysActivity",
    "Age", "Race", "GenHlth", "BMI", "SBP", "DBP", "IncomePovertyRatio",
    "DietEnergy", "DietCarb", "DietFat", "DietSugar", "HDL", "non_HDL", "ALT",
    "GGT", "UricAcid", "PulsePressure", "SugarDensity", "FastingInsulin",
    "Triglyceride", "TG_HDL_ratio",
]


def require_columns(frame: pd.DataFrame, columns: list[str], source: Path) -> None:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"{source} is missing required columns: {missing}")


def validate_binary_target(frame: pd.DataFrame) -> None:
    values = set(frame[TARGET].dropna().astype(int).unique())
    if not values.issubset({0, 1}):
        raise ValueError(f"{TARGET} must be binary 0/1; found {sorted(values)}")


def assign_rule_label(frame: pd.DataFrame) -> pd.Series:
    """Apply the fixed Age-BMI clinical rule used by the notebooks.

    Age bands 1--5 mean <45 years (18--44) in BRFSS and <43 years in NHANES
    (code 5 covers 38--42). Bands 6--13 mean >=45 and >=43 years, respectively.
    Below BMI 27, the younger bands define G0 and the older bands define G1.
    BMI >=27 defines G2 at any age.
    """
    age = pd.to_numeric(frame["Age"], errors="coerce")
    bmi = pd.to_numeric(frame["BMI"], errors="coerce")
    if age.isna().any() or bmi.isna().any():
        raise ValueError("Age and BMI must be observed before assigning rule labels")
    if not age.between(1, 13).all():
        raise ValueError("Age must use the ordinal bands 1--13 expected by the notebooks")
    return pd.Series(np.where(bmi >= 27.0, 2, np.where(age <= 5, 0, 1)), index=frame.index, dtype="int64")


def stratified_three_way(
    frame: pd.DataFrame,
    seed: int = 42,
    train_fraction: float = 0.40,
    validation_fraction: float = 0.30,
) -> dict[str, pd.DataFrame]:
    """Stratify by outcome within a subgroup, defaulting to 40/30/30 train/validation/test."""
    if not 0 < train_fraction < 1 or not 0 < validation_fraction < 1:
        raise ValueError("split fractions must be between zero and one")
    if train_fraction + validation_fraction >= 1:
        raise ValueError("train_fraction + validation_fraction must be below one")
    train, remainder = train_test_split(
        frame, train_size=train_fraction, stratify=frame[TARGET], random_state=seed
    )
    validation_share = validation_fraction / (1.0 - train_fraction)
    validation, test = train_test_split(
        remainder,
        train_size=validation_share,
        stratify=remainder[TARGET],
        random_state=seed,
    )
    return {
        "train": train.reset_index(drop=True),
        "val": validation.reset_index(drop=True),
        "test": test.reset_index(drop=True),
    }


def impute_from_training(
    splits: dict[str, pd.DataFrame], feature_columns: list[str]
) -> dict[str, pd.DataFrame]:
    train = splits["train"]
    medians = train[feature_columns].median(numeric_only=True)
    result: dict[str, pd.DataFrame] = {}
    for name, frame in splits.items():
        copy = frame.copy()
        copy.loc[:, feature_columns] = copy[feature_columns].fillna(medians)
        if copy[feature_columns].isna().any().any():
            missing = copy[feature_columns].columns[copy[feature_columns].isna().any()].tolist()
            raise ValueError(f"features remain missing after training-median imputation: {missing}")
        result[name] = copy
    return result


def write_group_splits(
    splits: dict[str, pd.DataFrame],
    output_dir: Path,
    features: list[str],
    filename_pattern: str,
    extra_columns: list[str] | None = None,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    extra_columns = extra_columns or []
    columns = [TARGET, *features, *extra_columns]
    for split_name, frame in splits.items():
        for group in (0, 1, 2):
            subgroup = frame.loc[frame["rule_label"] == group, columns]
            if subgroup.empty:
                raise ValueError(f"G{group} is empty in {split_name}")
            filename = filename_pattern.format(group=group, split=split_name)
            subgroup.to_csv(output_dir / filename, index=False)
