"""Tests for the IBM AML profile, feature engineering, and leakage checks.

The fixture mimics the HI-Small schema with generated rows. It is not the
real dataset and no metric here says anything about model quality. It only
proves the plumbing: schema handling, temporal ordering, train only
encoding, and leakage checks that catch a planted leak.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import PreprocessConfig
from src.data import download as dl
from src.data.ibm_aml import (
    FEATURE_COLUMNS,
    IDENTIFIER_COLUMNS,
    ONE_HOT_COLUMNS,
    RAW_COLUMNS,
    TARGET,
    TIME_COLUMN,
    PaymentFormatEncoder,
    assert_no_leakage,
    engineer_features,
    leakage_report,
)
from src.data.preprocess import split_data


def _source_frame(n: int = 300, seed: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    start = pd.Timestamp("2022-09-01")
    stamps = start + pd.to_timedelta(np.sort(rng.uniform(0, 24 * 20, n)), unit="h")
    formats = rng.choice(["ACH", "Wire", "Cash", "Cheque"], size=n)
    accounts = [f"ACC{i:04d}" for i in rng.integers(0, 40, n)]
    others = [f"ACC{i:04d}" for i in rng.integers(0, 40, n)]
    paid = rng.lognormal(6.0, 1.0, n).round(2)
    received = paid.copy()
    received[::17] = (paid[::17] * 0.9).round(2)
    return pd.DataFrame(
        {
            "Timestamp": stamps.strftime("%Y/%m/%d %H:%M"),
            "From Bank": rng.integers(1, 6, n).astype(str),
            "Account": accounts,
            "To Bank": rng.integers(1, 6, n).astype(str),
            "Account.1": others,
            "Amount Received": received,
            "Receiving Currency": rng.choice(["US Dollar", "Euro"], size=n),
            "Amount Paid": paid,
            "Payment Currency": rng.choice(["US Dollar", "Euro"], size=n),
            "Payment Format": formats,
            "Is Laundering": (rng.uniform(size=n) < 0.02).astype(int),
        }
    )


def _cfg() -> PreprocessConfig:
    return PreprocessConfig(
        test_size=0.15,
        val_size=0.15,
        random_seed=42,
        split_strategy="temporal",
        time_column=TIME_COLUMN,
    )


def test_engineer_features_schema_and_identifiers() -> None:
    out = engineer_features(_source_frame())
    assert list(out.columns) == list(RAW_COLUMNS)
    assert set(out[TARGET].unique()) <= {0, 1}
    # Raw account numbers never survive into the canonical table.
    assert not out["from_account_hash"].str.contains("ACC").any()
    assert (out["log_amount_paid"] >= 0).all()
    assert out["amount_mismatch_ratio"].between(0, 1).all()


def test_engineer_features_rejects_missing_columns() -> None:
    frame = _source_frame().drop(columns=["Payment Format"])
    with pytest.raises(ValueError, match="missing columns"):
        engineer_features(frame)


def test_temporal_split_strict_ordering() -> None:
    frame = engineer_features(_source_frame()).drop_duplicates().reset_index(drop=True)
    train, val, test = split_data(frame, _cfg())
    assert train[TIME_COLUMN].max() < val[TIME_COLUMN].min()
    assert val[TIME_COLUMN].max() < test[TIME_COLUMN].min()
    assert len(train) + len(val) + len(test) == len(frame)


def test_encoder_fitted_on_train_only() -> None:
    frame = engineer_features(_source_frame())
    train = frame[frame["payment_format"] != "Cash"].copy()
    encoder = PaymentFormatEncoder()
    encoded_train = encoder.fit_transform(train)
    assert "Cash" not in encoder.categories_
    future = frame[frame["payment_format"] == "Cash"].copy()
    encoded_future = encoder.transform(future)
    # A format unseen in train must not activate its column later.
    assert encoded_future["payment_format_cash"].sum() == 0
    for column in ONE_HOT_COLUMNS:
        assert column in encoded_train.columns
    assert "payment_format" not in encoded_train.columns


def test_leakage_report_passes_and_quantifies_overlap() -> None:
    frame = engineer_features(_source_frame()).drop_duplicates().reset_index(drop=True)
    train, val, test = split_data(frame, _cfg())
    report = leakage_report(train, val, test)
    assert report["passed"] is True
    assert report["time_ordering_ok"] is True
    assert report["duplicate_rows_train_test"] == 0
    assert 0.0 <= report["account_overlap_test_share"] <= 1.0
    assert report["identifier_columns_in_features"] == []
    assert report["target_in_features"] is False
    assert_no_leakage(report)


def test_leakage_report_catches_planted_leak() -> None:
    frame = engineer_features(_source_frame()).drop_duplicates().reset_index(drop=True)
    train, val, test = split_data(frame, _cfg())
    # Plant a training row inside the test window.
    leaked_test = pd.concat([test, train.iloc[[0]]], ignore_index=True)
    report = leakage_report(train, val, leaked_test)
    assert report["passed"] is False
    assert report["duplicate_rows_train_test"] >= 1
    with pytest.raises(ValueError, match="Leakage check failed"):
        assert_no_leakage(report)


def test_model_features_exclude_identifiers_and_target() -> None:
    for column in (*IDENTIFIER_COLUMNS, TARGET, TIME_COLUMN, "payment_format"):
        assert column not in FEATURE_COLUMNS


def test_download_requires_env_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("KAGGLE_USERNAME", raising=False)
    monkeypatch.delenv("KAGGLE_KEY", raising=False)
    with pytest.raises(OSError, match="Missing Kaggle credentials"):
        dl._require_kaggle_env_credentials()
    with pytest.raises(OSError, match="Missing Kaggle credentials"):
        dl.download_ibm_aml()


def test_profile_is_registered_and_temporal() -> None:
    import yaml

    from src.config import PARAMS_PATH

    raw = yaml.safe_load(PARAMS_PATH.read_text(encoding="utf-8"))
    profile = raw["data"]["datasets"]["ibm-aml"]
    assert profile["kaggle_dataset"] == (
        "ealtman2019/ibm-transactions-for-anti-money-laundering-aml"
    )
    assert profile["kaggle_files"] == ["HI-Small_Trans.csv"]
    assert profile["split_strategy"] == "temporal"
    assert profile["time_column"] == TIME_COLUMN
    assert tuple(profile["feature_columns"]) == FEATURE_COLUMNS
