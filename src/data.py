"""Get, check, clean and split the data (Task 1 inputs and Task 2)."""
import urllib.request

import numpy as np
import pandas as pd

from src import config as cfg


def download_data():
    """Download the dataset (about 100 MB) if it is not already in data/."""
    if cfg.DATA_FILE.exists():
        return
    cfg.DATA_FILE.parent.mkdir(exist_ok=True)
    print("Downloading the dataset (about 100 MB), please wait...")
    temporary = cfg.DATA_FILE.with_suffix(".part")
    urllib.request.urlretrieve(cfg.DATA_URL, temporary)
    temporary.replace(cfg.DATA_FILE)


def load_data():
    """Read the CSV and make sure it is the dataset we expect."""
    download_data()
    df = pd.read_csv(cfg.DATA_FILE)
    missing = set(cfg.RAW_FEATURES + [cfg.TARGET]) - set(df.columns)
    if missing:
        raise ValueError(f"Columns missing from the dataset: {sorted(missing)}")
    if len(df) != cfg.EXPECTED_ROWS or df[cfg.TARGET].sum() != cfg.EXPECTED_FRAUDS:
        print("Note: row or fraud count differs from the original Kaggle file.")
    return df


def quality_report(df):
    """Count every kind of problem we look for before cleaning."""
    numbers = df[cfg.RAW_FEATURES]
    return pd.Series({
        "rows": len(df),
        "columns": df.shape[1],
        "missing values": int(df.isna().sum().sum()),
        "infinite values": int(np.isinf(numbers).sum().sum()),
        "negative amounts": int((df["Amount"] < 0).sum()),
        "negative times": int((df["Time"] < 0).sum()),
        "labels other than 0/1": int((~df[cfg.TARGET].isin([0, 1])).sum()),
        "zero amounts (kept)": int((df["Amount"] == 0).sum()),
        "exact duplicate rows": int(df.duplicated().sum()),
        "duplicate rows that are fraud": int(df[df.duplicated()][cfg.TARGET].sum()),
    }, name="count")


def clean_data(df):
    """Remove impossible rows and exact duplicates.

    Missing FEATURE values are not removed here: the model pipeline fills them
    with the median learned from the training data only.
    """
    df = df.replace([np.inf, -np.inf], np.nan)
    valid = (
        df[cfg.TARGET].isin([0, 1])
        & ~(df["Amount"] < 0)
        & df["Time"].notna()
        & ~(df["Time"] < 0)
    )
    return df[valid].drop_duplicates().sort_values("Time", kind="stable")


def time_split(df):
    """Oldest 60% = train, next 20% = validation, newest 20% = test.

    Cutting on a time value keeps rows from the same second on one side.
    """
    times = df["Time"].to_numpy()
    cut1 = times[int(len(df) * cfg.TRAIN_SHARE)]
    cut2 = times[int(len(df) * (cfg.TRAIN_SHARE + cfg.VALID_SHARE))]
    train = df[df["Time"] < cut1]
    valid = df[(df["Time"] >= cut1) & (df["Time"] < cut2)]
    test = df[df["Time"] >= cut2]
    return train, valid, test


def split_summary(train, valid, test):
    rows = []
    for name, part in [("train", train), ("validation", valid), ("test", test)]:
        rows.append({
            "split": name, "rows": len(part), "frauds": int(part[cfg.TARGET].sum()),
            "fraud %": round(100 * part[cfg.TARGET].mean(), 3),
            "from hour": round(part["Time"].min() / 3600, 1),
            "to hour": round(part["Time"].max() / 3600, 1),
        })
    return pd.DataFrame(rows).set_index("split")


def outlier_summary(train):
    """IQR rule: a value is an outlier if it is far outside the middle 50%.

    Limits come from the training data. Outliers are reported, not deleted,
    because fraud itself is often an outlier.
    """
    rows = []
    for col in ["Amount"] + cfg.V_COLUMNS:
        q1, q3 = train[col].quantile([0.25, 0.75])
        low, high = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
        out = (train[col] < low) | (train[col] > high)
        fraud = train[cfg.TARGET] == 1
        rows.append({
            "feature": col, "lower limit": low, "upper limit": high,
            "% of normal rows outside": 100 * out[~fraud].mean(),
            "% of fraud rows outside": 100 * out[fraud].mean(),
        })
    table = pd.DataFrame(rows).set_index("feature")
    return table.sort_values("% of fraud rows outside", ascending=False).round(2)
