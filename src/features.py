"""Feature engineering and preprocessing steps used inside every model pipeline."""
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from src import config as cfg


def add_features(df):
    """Turn raw columns into model columns. Uses one row at a time, so no leakage.

    * Amount -> log_amount: a few huge amounts no longer dominate.
    * Time   -> position in the 24-hour cycle, as sine and cosine, so that
      hour 23 and hour 0 are neighbours. Raw Time is dropped because future
      transactions always have a larger Time than anything seen in training.
    """
    out = df[cfg.V_COLUMNS].copy()
    out["log_amount"] = np.log1p(df["Amount"])
    angle = 2 * np.pi * (df["Time"] % 86_400) / 86_400
    out["hour_sin"] = np.sin(angle)
    out["hour_cos"] = np.cos(angle)
    return out


def preprocessing_steps():
    """Fresh (unfitted) steps. Medians and scales are learned in .fit() on train only."""
    return [
        ("features", FunctionTransformer(add_features)),
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ]
