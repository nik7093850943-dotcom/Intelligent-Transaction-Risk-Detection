"""Tasks 4 and 5: train, compare, choose a model, choose thresholds, save."""
import json
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import sklearn
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline   # like sklearn's, but allows SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix, fbeta_score,
                             precision_recall_curve, precision_score, recall_score,
                             roc_auc_score)
from xgboost import XGBClassifier

from src import config as cfg
from src.features import preprocessing_steps

STRATEGIES = ["none", "class weights", "SMOTE"]


def build_classifier(name, strategy, y_train):
    weighted = strategy == "class weights"
    weight = "balanced" if weighted else None
    if name == "Logistic Regression":
        return LogisticRegression(max_iter=2000, class_weight=weight)
    if name == "Random Forest":
        return RandomForestClassifier(
            n_estimators=200, min_samples_leaf=2, class_weight=weight,
            n_jobs=-1, random_state=cfg.SEED)
    if name == "XGBoost":
        ratio = float((y_train == 0).sum() / (y_train == 1).sum())
        return XGBClassifier(
            n_estimators=300, max_depth=4, learning_rate=0.1, subsample=0.8,
            colsample_bytree=0.8, eval_metric="aucpr", tree_method="hist",
            scale_pos_weight=ratio if weighted else 1.0,
            n_jobs=-1, random_state=cfg.SEED)
    raise ValueError(name)


MODEL_NAMES = ["Logistic Regression", "Random Forest", "XGBoost"]


def build_pipeline(name, strategy, y_train):
    """preprocessing -> (optional SMOTE) -> classifier.

    SMOTE inside the pipeline runs only during .fit() on training rows. It is
    skipped automatically when predicting, so validation and test stay untouched.
    """
    steps = preprocessing_steps()
    if strategy == "SMOTE":
        steps.append(("smote", SMOTE(sampling_strategy=cfg.SMOTE_RATIO,
                                     random_state=cfg.SEED)))
    steps.append(("model", build_classifier(name, strategy, y_train)))
    return Pipeline(steps)


def evaluate(y, probability, threshold=0.5):
    predicted = probability >= threshold
    tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
    return {
        "precision": precision_score(y, predicted, zero_division=0),
        "recall": recall_score(y, predicted),
        "f1": fbeta_score(y, predicted, beta=1, zero_division=0),
        "pr_auc": average_precision_score(y, probability),
        "roc_auc": roc_auc_score(y, probability),
        "accuracy": (tp + tn) / len(y),
        "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
    }


def train_all(train, valid):
    """Fit 3 models x 3 imbalance strategies; score them on VALIDATION data."""
    X, y = train[cfg.RAW_FEATURES], train[cfg.TARGET]
    rows, pipelines = [], {}
    for name in MODEL_NAMES:
        for strategy in STRATEGIES:
            pipe = build_pipeline(name, strategy, y).fit(X, y)
            probability = pipe.predict_proba(valid[cfg.RAW_FEATURES])[:, 1]
            rows.append({"model": name, "imbalance handling": strategy,
                         **evaluate(valid[cfg.TARGET], probability)})
            pipelines[name, strategy] = pipe
            print(f"  trained {name} / {strategy}")
    return pd.DataFrame(rows).set_index(["model", "imbalance handling"]), pipelines


def choose_thresholds(y, probability):
    """Pick two cut-offs on validation data.

    review: gives the best F2 score. F2 counts recall as more important than
            precision, because a missed fraud usually costs more than a check.
    high:   the lowest cut-off at or above 'review' reaching the wanted precision.
    """
    precision, recall, cutoffs = precision_recall_curve(y, probability)
    precision, recall = precision[:-1], recall[:-1]
    f2 = 5 * precision * recall / np.maximum(4 * precision + recall, 1e-12)
    review = float(cutoffs[np.argmax(f2)])
    good = cutoffs[(precision >= cfg.HIGH_RISK_PRECISION) & (cutoffs >= review)]
    high = float(good[0]) if len(good) else max(review, 0.9)
    return {"review": review, "high": high}


def test_table(pipelines, test):
    """Score every fitted pipeline on the untouched test data at cut-off 0.5."""
    rows, probabilities = [], {}
    for (name, strategy), pipe in pipelines.items():
        p = pipe.predict_proba(test[cfg.RAW_FEATURES])[:, 1]
        probabilities[name, strategy] = p
        rows.append({"model": name, "imbalance handling": strategy,
                     **evaluate(test[cfg.TARGET], p)})
    return pd.DataFrame(rows).set_index(["model", "imbalance handling"]), probabilities


def bootstrap_interval(y, probability, repeats=500):
    """95% range for PR-AUC: re-draw the test rows many times and re-measure."""
    y, rng, values = np.asarray(y), np.random.default_rng(cfg.SEED), []
    for _ in range(repeats):
        pick = rng.integers(0, len(y), len(y))
        values.append(average_precision_score(y[pick], probability[pick]))
    return tuple(np.percentile(values, [2.5, 97.5]))


def feature_importance(pipe, valid):
    """Shuffle one raw column at a time; the PR-AUC drop shows how much it matters."""
    result = permutation_importance(
        pipe, valid[cfg.RAW_FEATURES], valid[cfg.TARGET],
        scoring="average_precision", n_repeats=5, random_state=cfg.SEED)
    return pd.DataFrame(
        {"pr_auc_drop": result.importances_mean, "std": result.importances_std},
        index=pd.Index(cfg.RAW_FEATURES, name="feature"),
    ).sort_values("pr_auc_drop", ascending=False)


def save_model(pipe, key, thresholds, train, test_metrics):
    cfg.MODEL_FILE.parent.mkdir(exist_ok=True)
    joblib.dump(pipe, cfg.MODEL_FILE, compress=3)
    metadata = {
        "model": key[0], "imbalance_handling": key[1], "thresholds": thresholds,
        "features": cfg.RAW_FEATURES, "training_rows": len(train),
        "training_frauds": int(train[cfg.TARGET].sum()),
        "test_metrics_at_review_threshold": {
            k: (v if isinstance(v, int) else round(float(v), 4))
            for k, v in test_metrics.items()},
        "scikit_learn_version": sklearn.__version__,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    cfg.METADATA_FILE.write_text(json.dumps(metadata, indent=2))
    return metadata
