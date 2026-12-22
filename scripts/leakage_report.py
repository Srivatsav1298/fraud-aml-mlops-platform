"""Print the leakage report for the IBM AML temporal split.

Run after downloading the dataset:

    MLOPS_DATASET=ibm-aml python scripts/leakage_report.py

The script reads the raw canonical table, applies the same deduplication
and temporal split as preprocessing, and prints the measured report as
JSON. It exits non zero when a hard leakage check fails. Account overlap
is reported as a share and never hidden, because the same accounts
legitimately transact across the whole window.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import RAW_DATA_PATH, TARGET_COLUMN, load_config
from src.data.ibm_aml import assert_no_leakage, leakage_report
from src.data.preprocess import split_data


def main() -> int:
    """Build the temporal split and print its leakage report."""
    if not RAW_DATA_PATH.exists():
        print(
            f"Raw dataset not found at {RAW_DATA_PATH}. Download it first "
            "with MLOPS_DATASET=ibm-aml python src/data/download.py after "
            "setting KAGGLE_USERNAME and KAGGLE_KEY.",
            file=sys.stderr,
        )
        return 2
    cfg = load_config()
    frame = pd.read_csv(RAW_DATA_PATH).drop_duplicates().reset_index(drop=True)
    train, val, test = split_data(frame, cfg.preprocess)
    report = leakage_report(
        train,
        val,
        test,
        time_column=cfg.preprocess.time_column,
        target=TARGET_COLUMN,
    )
    print(json.dumps(report, indent=2))
    assert_no_leakage(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
