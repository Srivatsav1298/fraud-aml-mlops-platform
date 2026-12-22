# IBM AML profile

## Credit and scope

The original project is by Abhik Kumar Mohanta and stays under the MIT
licence in `LICENSE`. This profile is an addition on the fork. It adds the
IBM synthetic anti money laundering transactions as a fourth dataset
profile beside the three inherited profiles. Nothing inherited was removed.

## What the data is

The source is the Kaggle dataset
`ealtman2019/ibm-transactions-for-anti-money-laundering-aml`. The profile
uses the `HI-Small_Trans.csv` file only. Each row is one transaction with a
timestamp, sending and receiving banks and accounts, paid and received
amounts and currencies, a payment format, and the `Is Laundering` label.
The assembler renames that label to `is_laundering` for the pipeline.

The accounts file is not downloaded. Account identity is excluded from the
model on purpose, so account attributes would add download weight without
adding a feature the model is allowed to use.

## Getting credentials and running it

Create a Kaggle API token from your Kaggle account settings. Then provide
the values through the environment. Never commit them and never paste them
into code.

```bash
export KAGGLE_USERNAME="your username"
export KAGGLE_KEY="your key"
export MLOPS_DATASET=ibm-aml
python src/data/download.py
python scripts/leakage_report.py
python src/data/validate.py
python src/data/preprocess.py
```

The download stage reads credentials from the environment only for this
profile. With either variable missing it stops with a clear error. There is
no public mirror fallback, because silently training on a different dataset
would be worse than failing. Downloaded data lands under `data/raw/` and
stays out of git through the existing ignore rules.

## Features

Features use only fields known when the transaction happens. They are log
paid and received amounts, the amount ratio, an amount mismatch ratio,
currency mismatch and same bank flags, cyclic hour and weekday features, a
weekend flag, and one hot payment format columns.

Account and bank identifiers never become model features. A model that
memorises accounts fails on new accounts, and identifier counts computed
over the whole file would carry future activity into the training window.
Identifiers survive only as short hashes in the raw table so overlap across
splits can be measured. Preprocessing drops them before training.

The payment format encoding is fitted on the training split only. A format
that first appears in validation or test maps to all zero columns. The
scaler follows the inherited rule and is also fitted on train only.

## Why the split is by time

A random split would mix later transactions into training and earlier ones
into test. That answers an easier question than production asks. The
profile therefore pins a temporal split. The oldest window trains, the
middle window validates, and the newest window tests. Equal timestamps are
never split across windows, so the ordering is strict.

## Leakage checks

`scripts/leakage_report.py` prints the measured report as JSON and fails
when a hard check fails. Preprocessing runs the same gate before encoding
or scaling. The checks cover strict time ordering, exact duplicate records
shared across splits, identifier columns reaching the feature set, and the
target reaching the feature set.

Account overlap is measured and printed as a share. It is not a failure.
The same accounts legitimately transact across the whole window, and hiding
that overlap would overstate how unseen the test period is.

## Honest limitations

The dataset has not been downloaded in this phase because no Kaggle
credentials were available. There are therefore no IBM AML metrics yet, and
the benchmark gate for this profile stays at zero until the first measured
run on the real file. The tests use a small generated fixture with the same
schema. They prove the plumbing and the leakage checks. They say nothing
about model quality.

The features are deliberately simple. They ignore graph structure between
accounts, which is where much laundering signal lives. That is a modelling
choice for a tabular baseline that can be explained, not a claim that graph
features would not help.
