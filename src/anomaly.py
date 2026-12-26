"""Task 3: anomaly detection. These models never see the fraud labels."""
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (average_precision_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.neighbors import LocalOutlierFactor
from sklearn.pipeline import Pipeline
from sklearn.svm import OneClassSVM

from src import config as cfg
from src.features import preprocessing_steps


def build_detectors():
    """name -> (detector, number of training rows to use; None = all).

    LOF and One-Class SVM get slow on large data, so they learn from a random sample.
    """
    return {
        "Isolation Forest": (
            IsolationForest(n_estimators=300, random_state=cfg.SEED, n_jobs=-1), None),
        "Local Outlier Factor": (
            LocalOutlierFactor(n_neighbors=50, novelty=True, n_jobs=-1), 30_000),
        "One-Class SVM": (OneClassSVM(nu=0.01, gamma="scale"), 10_000),
    }


def run_anomaly_detection(train, valid, test):
    """Fit each detector, choose its threshold on validation, evaluate on test."""
    rows, scores = [], {}
    for name, (detector, sample_size) in build_detectors().items():
        fit_rows = train if sample_size is None else train.sample(
            sample_size, random_state=cfg.SEED)
        pipe = Pipeline(preprocessing_steps() + [("detector", detector)])
        pipe.fit(fit_rows[cfg.RAW_FEATURES])            # no labels passed

        # score_samples: higher = more normal, so the minus sign makes higher = stranger
        valid_score = -pipe.score_samples(valid[cfg.RAW_FEATURES])
        test_score = -pipe.score_samples(test[cfg.RAW_FEATURES])
        threshold = pd.Series(valid_score).quantile(1 - cfg.REVIEW_BUDGET)
        flagged = test_score >= threshold
        y = test[cfg.TARGET]
        rows.append({
            "detector": name, "training rows": len(fit_rows),
            "flagged": int(flagged.sum()), "frauds caught": int((flagged & (y == 1)).sum()),
            "precision": precision_score(y, flagged, zero_division=0),
            "recall": recall_score(y, flagged),
            "pr_auc": average_precision_score(y, test_score),
            "roc_auc": roc_auc_score(y, test_score),
        })
        scores[name] = test_score
    return pd.DataFrame(rows).set_index("detector"), scores
