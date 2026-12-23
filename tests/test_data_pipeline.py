from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from data_utils import (  # noqa: E402
    BRFSS_FEATURES,
    NHANES_FEATURES,
    TARGET,
    assign_rule_label,
    impute_from_training,
)
from prepare_brfss import build as build_brfss  # noqa: E402
from prepare_brfss_oot import build as build_brfss_oot  # noqa: E402
from prepare_nhanes import build as build_nhanes  # noqa: E402


def test_rule_labels() -> None:
    frame = pd.DataFrame({"Age": [5, 6, 1, 13], "BMI": [26.99, 26.99, 27.0, 40.0]})
    assert assign_rule_label(frame).tolist() == [0, 1, 2, 2]


def test_training_only_imputation() -> None:
    splits = {
        "train": pd.DataFrame({"x": [1.0, 3.0], TARGET: [0, 1]}),
        "val": pd.DataFrame({"x": [np.nan], TARGET: [0]}),
        "test": pd.DataFrame({"x": [100.0], TARGET: [1]}),
    }
    result = impute_from_training(splits, ["x"])
    assert result["val"].loc[0, "x"] == 2.0


def test_feature_counts_match_notebooks() -> None:
    assert len(BRFSS_FEATURES) == 21
    assert len(NHANES_FEATURES) == 27


def synthetic_brfss() -> pd.DataFrame:
    rows = []
    group_values = {0: (5, 25.0), 1: (6, 25.0), 2: (5, 30.0)}
    for year in (2015, 2017, 2019, 2021):
        for group, (age, bmi) in group_values.items():
            for index in range(40):
                row = {column: 0.0 for column in BRFSS_FEATURES}
                row.update({"Age": age, "BMI": bmi, TARGET: index % 2, "source_year": year})
                rows.append(row)
    return pd.DataFrame(rows)


def synthetic_nhanes() -> pd.DataFrame:
    rows = []
    group_values = {0: (5, 25.0), 1: (6, 25.0), 2: (5, 30.0)}
    for cycle in tuple("CDEFGHIJ"):
        for group, (age, bmi) in group_values.items():
            for index in range(16):
                row = {column: 1.0 for column in NHANES_FEATURES}
                row.update(
                    {
                        "Age": age,
                        "BMI": bmi,
                        "FastingInsulin": 10.0,
                        TARGET: index % 2,
                        "source_cycle": cycle,
                    }
                )
                rows.append(row)
    return pd.DataFrame(rows)


def test_brfss_preparation_end_to_end(tmp_path: Path) -> None:
    input_path = tmp_path / "brfss.csv"
    synthetic_brfss().to_csv(input_path, index=False)
    main_output = tmp_path / "brfss"
    oot_output = tmp_path / "brfss_oot"
    build_brfss(input_path, main_output, seed=42, g0_target_prevalence=None)
    build_brfss_oot(input_path, oot_output)
    assert len(list(main_output.glob("*.csv"))) == 9
    assert len(list(oot_output.glob("*.csv"))) == 9
    assert (main_output / "g0_train_expanded_natural.csv").exists()
    assert (main_output / "g2_test_2015.csv").exists()
    assert (oot_output / "g1_val.csv").exists()
    for group, total in ((0, 160), (1, 40), (2, 40)):
        for split, fraction in (("train", 0.4), ("val", 0.3), ("test", 0.3)):
            (path,) = main_output.glob(f"g{group}_{split}*.csv")
            part = pd.read_csv(path)
            assert len(part) == total * fraction
            assert part[TARGET].mean() == 0.5
            if group in (1, 2):
                assert set(part["source_year"]) == {2015}


def test_nhanes_preparation_end_to_end(tmp_path: Path) -> None:
    input_path = tmp_path / "nhanes.csv"
    synthetic_nhanes().to_csv(input_path, index=False)
    output = tmp_path / "nhanes"
    build_nhanes(input_path, output)
    assert len(list(output.glob("*.csv"))) == 9
    test_frame = pd.read_csv(output / "nhanes_g0_test.csv")
    assert list(test_frame.columns) == [TARGET, *NHANES_FEATURES, "source_cycle"]
    assert set(test_frame["source_cycle"]) == {"I", "J"}


def test_nhanes_retains_g0_and_imputes_insulin_from_valid_training_rows(tmp_path: Path) -> None:
    observations = {"train": ("C", 10, 30), "val": ("H", 150, 160), "test": ("I", 250, 260)}
    rows = []
    for cycle, g1_value, g2_value in observations.values():
        for age, bmi, insulin in (
            (5, 25, np.nan), (5, 25, 0.49), (5, 25, 400.01),
            (5, 25, 0.5), (5, 25, 400),
            (6, 25, g1_value), (6, 25, 401), (5, 30, g2_value),
        ):
            row = dict.fromkeys(NHANES_FEATURES, 1.0)
            row.update(
                {"source_cycle": cycle, TARGET: 0, "Age": age, "BMI": bmi, "FastingInsulin": insulin}
            )
            rows.append(row)

    input_path = tmp_path / "nhanes.csv"
    pd.DataFrame(rows).to_csv(input_path, index=False)
    output = tmp_path / "nhanes"
    with patch("prepare_nhanes.impute_from_training", wraps=impute_from_training) as impute:
        build_nhanes(input_path, output)

    # The valid pooled training observations are 0.5, 10, 30 and 400 (median 20).
    splits, features = impute.call_args.args
    assert features == NHANES_FEATURES
    for name, (_, g1_value, g2_value) in observations.items():
        np.testing.assert_array_equal(
            splits[name]["FastingInsulin"],
            [np.nan, np.nan, np.nan, 0.5, 400, g1_value, np.nan, g2_value],
        )
        g0 = pd.read_csv(output / f"nhanes_g0_{name}.csv")
        assert g0["FastingInsulin"].tolist() == [20, 20, 20, 0.5, 400]
        g1 = pd.read_csv(output / f"nhanes_g1_{name}.csv")
        assert g1["FastingInsulin"].tolist() == [g1_value, 20]
