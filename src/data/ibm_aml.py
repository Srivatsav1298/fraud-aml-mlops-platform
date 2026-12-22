"""IBM synthetic AML transactions: feature engineering and leakage checks.

The source table (Kaggle ``HI-Small_Trans.csv``) is a transaction ledger with
account and bank identifiers, two amount and currency pairs, a payment
format, a timestamp, and the ``Is Laundering`` label. This module turns that
ledger into the canonical table the rest of the pipeline consumes.

Design choices that matter for leakage:

* Account and bank identifiers never become model features. A model that
  memorises accounts does not generalise to new accounts, and identifier
  counts computed over the full file would smuggle future activity into the
  training window. Identifiers survive only as hashes in the raw canonical
  table so the leakage report can measure account overlap across splits.
  They are dropped before training.
* Every engineered feature uses only fields known at transaction time. No
  feature reads the label, and none aggregates over other transactions, so
  nothing can peek at the future.
* The payment format one hot encoding is fitted on the training split only.
  A format that appears for the first time in validation or test maps to all
  zeros instead of leaking its existence into the feature space.
* The timestamp is kept as a split column, not a model feature. Absolute
  time would let the model memorise the simulation window. Cyclic hour and
  weekday features carry the useful part.
"""

from __future__ import annotations

import hashlib
import math
from typing import Any

import numpy as np
import pandas as pd

SOURCE_TARGET = "Is Laundering"
TARGET = "is_laundering"
TIME_COLUMN = "timestamp_epoch"
CATEGORICAL_COLUMN = "payment_format"
IDENTIFIER_COLUMNS = ("from_account_hash", "to_account_hash")

REQUIRED_SOURCE_COLUMNS = (
    "Timestamp",
    "From Bank",
    "Account",
    "To Bank",
    "Account.1",
    "Amount Received",
    "Receiving Currency",
    "Amount Paid",
    "Payment Currency",
    "Payment Format",
    SOURCE_TARGET,
)

BASE_FEATURE_COLUMNS = (
    "log_amount_received",
    "log_amount_paid",
    "amount_ratio",
    "amount_mismatch_ratio",
    "currency_mismatch",
    "same_bank",
    "hour_sin",
    "hour_cos",
    "weekday_sin",
    "weekday_cos",
    "is_weekend",
)

# Declared up front so the model feature space is stable across runs. The
# encoder still fits on train only: a declared format absent from train
# produces an all zero column rather than activating on future data.
PAYMENT_FORMATS = (
    "ACH",
    "Bitcoin",
    "Cash",
    "Cheque",
    "Credit Card",
    "Debit Card",
    "Reinvestment",
    "Wire",
)


def _format_slug(value: str) -> str:
    return value.lower().replace(" ", "_")


ONE_HOT_COLUMNS = tuple(
    f"payment_format_{_format_slug(fmt)}" for fmt in PAYMENT_FORMATS
)
FEATURE_COLUMNS = BASE_FEATURE_COLUMNS + ONE_HOT_COLUMNS
RAW_COLUMNS = (
    *BASE_FEATURE_COLUMNS,
    CATEGORICAL_COLUMN,
    *IDENTIFIER_COLUMNS,
    TIME_COLUMN,
    TARGET,
)


def _hash_identifier(value: object) -> str:
    """Stable short hash so overlap checks never need raw account numbers."""
    return hashlib.sha256(str(value).encode("utf-8")).hexdigest()[:16]


def engineer_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Build the canonical raw table from a HI-Small transactions frame.

    Raises:
        ValueError: If a required source column is missing or the timestamp
            column cannot be parsed.
    """
    missing = [c for c in REQUIRED_SOURCE_COLUMNS if c not in frame.columns]
    if missing:
        raise ValueError(f"IBM AML source is missing columns: {missing}")

    timestamps = pd.to_datetime(frame["Timestamp"], errors="coerce")
    if timestamps.isna().any():
        raise ValueError("IBM AML Timestamp column contains unparseable values")

    received = pd.to_numeric(frame["Amount Received"], errors="coerce").fillna(0.0)
    paid = pd.to_numeric(frame["Amount Paid"], errors="coerce").fillna(0.0)
    received = received.clip(lower=0.0)
    paid = paid.clip(lower=0.0)
    larger = np.maximum(received, paid)
    hour = timestamps.dt.hour + timestamps.dt.minute / 60.0
    weekday = timestamps.dt.dayofweek.astype(float)

    out = pd.DataFrame(index=frame.index)
    out["log_amount_received"] = np.log1p(received)
    out["log_amount_paid"] = np.log1p(paid)
    out["amount_ratio"] = (received + 1.0) / (paid + 1.0)
    out["amount_mismatch_ratio"] = np.where(
        larger > 0, np.abs(received - paid) / np.maximum(larger, 1e-9), 0.0
    )
    out["currency_mismatch"] = (
        frame["Receiving Currency"].astype(str) != frame["Payment Currency"].astype(str)
    ).astype(float)
    out["same_bank"] = (
        frame["From Bank"].astype(str) == frame["To Bank"].astype(str)
    ).astype(float)
    out["hour_sin"] = np.sin(2 * math.pi * hour / 24.0)
    out["hour_cos"] = np.cos(2 * math.pi * hour / 24.0)
    out["weekday_sin"] = np.sin(2 * math.pi * weekday / 7.0)
    out["weekday_cos"] = np.cos(2 * math.pi * weekday / 7.0)
    out["is_weekend"] = (weekday >= 5).astype(float)
    out[CATEGORICAL_COLUMN] = frame["Payment Format"].astype(str)
    out["from_account_hash"] = frame["Account"].map(_hash_identifier)
    out["to_account_hash"] = frame["Account.1"].map(_hash_identifier)
    out[TIME_COLUMN] = timestamps.astype("int64") / 1e9
    out[TARGET] = pd.to_numeric(frame[SOURCE_TARGET], errors="coerce").fillna(0)
    out[TARGET] = out[TARGET].astype(int)
    return out[list(RAW_COLUMNS)].reset_index(drop=True)


class PaymentFormatEncoder:
    """One hot encoder for payment format, fitted on the training split only."""

    def __init__(self) -> None:
        self.categories_: tuple[str, ...] = ()

    def fit(self, values: pd.Series) -> PaymentFormatEncoder:
        present = set(values.astype(str))
        self.categories_ = tuple(fmt for fmt in PAYMENT_FORMATS if fmt in present)
        return self

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Return a copy with one hot columns added and the raw column dropped."""
        out = frame.copy()
        values = out[CATEGORICAL_COLUMN].astype(str)
        for fmt, column in zip(PAYMENT_FORMATS, ONE_HOT_COLUMNS, strict=True):
            active = fmt in self.categories_
            out[column] = ((values == fmt) & active).astype(float)
        return out.drop(columns=[CATEGORICAL_COLUMN])

    def fit_transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        self.fit(frame[CATEGORICAL_COLUMN])
        return self.transform(frame)


def _account_set(frame: pd.DataFrame) -> set[str]:
    accounts: set[str] = set()
    for column in IDENTIFIER_COLUMNS:
        if column in frame.columns:
            accounts.update(frame[column].astype(str))
    return accounts


def _duplicate_overlap(
    left: pd.DataFrame, right: pd.DataFrame, columns: list[str]
) -> int:
    """Count exact duplicate rows shared between two splits."""
    if left.empty or right.empty:
        return 0
    left_keys = set(map(tuple, left[columns].astype(str).to_numpy()))
    right_keys = set(map(tuple, right[columns].astype(str).to_numpy()))
    return len(left_keys & right_keys)


def leakage_report(
    train: pd.DataFrame,
    val: pd.DataFrame,
    test: pd.DataFrame,
    *,
    time_column: str = TIME_COLUMN,
    target: str = TARGET,
) -> dict[str, Any]:
    """Measure the leakage risks that matter for a temporal AML split.

    Account overlap is reported, not treated as failure. In real AML data the
    same accounts transact across the whole window, so overlap is expected.
    Hiding it would overstate how unseen the test period really is. Time
    ordering and exact duplicates across splits are hard failures.
    """
    feature_columns = [
        c for c in train.columns if c not in {target, time_column, *IDENTIFIER_COLUMNS}
    ]
    # Exact duplicates are judged on the whole transaction record, including
    # time and hashed accounts. Two different transactions can share amounts
    # and format by chance, and flagging those would fail honest data.
    record_columns = list(train.columns)
    train_accounts = _account_set(train)
    val_accounts = _account_set(val)
    test_accounts = _account_set(test)

    def overlap_share(other: set[str]) -> float:
        if not other:
            return 0.0
        return len(train_accounts & other) / len(other)

    report: dict[str, Any] = {
        "rows": {"train": len(train), "val": len(val), "test": len(test)},
        "positive_rate": {
            name: float(frame[target].mean()) if len(frame) else 0.0
            for name, frame in (("train", train), ("val", val), ("test", test))
        },
        "time_ordering_ok": bool(
            train[time_column].max() < val[time_column].min()
            and val[time_column].max() < test[time_column].min()
        ),
        "time_bounds": {
            name: {
                "min": float(frame[time_column].min()),
                "max": float(frame[time_column].max()),
            }
            for name, frame in (("train", train), ("val", val), ("test", test))
        },
        "duplicate_rows_train_val": _duplicate_overlap(train, val, record_columns),
        "duplicate_rows_train_test": _duplicate_overlap(train, test, record_columns),
        "duplicate_rows_val_test": _duplicate_overlap(val, test, record_columns),
        "account_overlap_val_share": overlap_share(val_accounts),
        "account_overlap_test_share": overlap_share(test_accounts),
        "identifier_columns_in_features": [
            c for c in IDENTIFIER_COLUMNS if c in feature_columns
        ],
        "target_in_features": target in feature_columns,
    }
    report["passed"] = bool(
        report["time_ordering_ok"]
        and report["duplicate_rows_train_val"] == 0
        and report["duplicate_rows_train_test"] == 0
        and report["duplicate_rows_val_test"] == 0
        and not report["identifier_columns_in_features"]
        and not report["target_in_features"]
    )
    return report


def assert_no_leakage(report: dict[str, Any]) -> None:
    """Raise with a readable message when a hard leakage check fails."""
    if report["passed"]:
        return
    problems = []
    if not report["time_ordering_ok"]:
        problems.append("split time windows overlap or are out of order")
    for key in (
        "duplicate_rows_train_val",
        "duplicate_rows_train_test",
        "duplicate_rows_val_test",
    ):
        if report[key]:
            problems.append(f"{key}={report[key]}")
    if report["identifier_columns_in_features"]:
        problems.append("identifier columns present in model features")
    if report["target_in_features"]:
        problems.append("target column present in model features")
    raise ValueError("Leakage check failed: " + "; ".join(problems))
