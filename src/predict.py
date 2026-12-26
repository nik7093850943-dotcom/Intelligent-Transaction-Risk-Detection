"""Task 6: score one transaction with the saved pipeline."""
import json
import math
from functools import lru_cache

import joblib
import pandas as pd

from src import config as cfg


@lru_cache(maxsize=1)            # read the files once, then keep them in memory
def load_model():
    if not cfg.MODEL_FILE.exists():
        raise FileNotFoundError("No saved model. Run 'python run_all.py' first.")
    return joblib.load(cfg.MODEL_FILE), json.loads(cfg.METADATA_FILE.read_text())


def check_transaction(transaction):
    """Return the 30 numbers the model needs, or explain what is wrong."""
    missing = [c for c in cfg.RAW_FEATURES if transaction.get(c) is None]
    if missing:
        raise ValueError(f"Missing fields: {missing}")
    values = {}
    for column in cfg.RAW_FEATURES:
        try:
            values[column] = float(transaction[column])
        except (TypeError, ValueError):
            raise ValueError(f"{column} must be a number") from None
        if not math.isfinite(values[column]):
            raise ValueError(f"{column} must be a finite number")
    if values["Amount"] < 0 or values["Time"] < 0:
        raise ValueError("Amount and Time cannot be negative")
    return values


def predict_transaction(transaction):
    """transaction: dict with Time, V1..V28, Amount and (optional) transaction_id."""
    values = check_transaction(transaction)
    pipeline, metadata = load_model()
    row = pd.DataFrame([values], columns=cfg.RAW_FEATURES)
    probability = float(pipeline.predict_proba(row)[0, 1])

    limits = metadata["thresholds"]
    if probability >= limits["high"]:
        level = "HIGH"
    elif probability >= limits["review"]:
        level = "MEDIUM"
    else:
        level = "LOW"
    return {
        "transaction_id": transaction.get("transaction_id"),
        "risk_level": level,
        "fraud_probability": round(probability, 4),
        "requires_review": level != "LOW",
    }


if __name__ == "__main__":
    samples = json.loads((cfg.ROOT / "data" / "sample_transactions.json").read_text())
    for sample in samples:
        print("actual label:", sample.pop("actual_label"))
        print(json.dumps(predict_transaction(sample), indent=2))
