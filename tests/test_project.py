"""Quick checks: python -m pytest -q  (needs a trained model; no dataset needed)."""
import json

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src import config as cfg
from src.api import app
from src.data import clean_data, time_split
from src.features import add_features
from src.predict import predict_transaction

SAMPLES = json.loads((cfg.ROOT / "data" / "sample_transactions.json").read_text())


def make_rows(n=100):
    return pd.DataFrame({"Time": range(n), "Amount": 5.0, "Class": 0,
                         **{c: 0.1 for c in cfg.V_COLUMNS}})


def test_output_has_required_shape():
    result = predict_transaction(SAMPLES[0])
    assert list(result) == ["transaction_id", "risk_level", "fraud_probability",
                            "requires_review"]
    assert 0 <= result["fraud_probability"] <= 1


def test_normal_is_low_and_fraud_is_high():
    assert predict_transaction(SAMPLES[0])["risk_level"] == "LOW"
    result = predict_transaction(SAMPLES[1])
    assert result["risk_level"] == "HIGH" and result["requires_review"] is True


@pytest.mark.parametrize("change", [{"V1": None}, {"Amount": -5}, {"V2": "abc"},
                                    {"V3": float("nan")}])
def test_bad_input_is_rejected(change):
    with pytest.raises(ValueError):
        predict_transaction({**SAMPLES[0], **change})


def test_split_never_mixes_past_and_future():
    train, valid, test = time_split(make_rows())
    assert train.Time.max() < valid.Time.min() and valid.Time.max() < test.Time.min()


def test_cleaning_removes_duplicates_and_bad_rows():
    rows = make_rows(10)
    rows.loc[3, "Amount"] = -1
    assert len(clean_data(pd.concat([rows, rows.iloc[[0]]]))) == 9


def test_label_is_not_a_feature():
    assert cfg.TARGET not in add_features(make_rows()).columns


def test_api():
    client = TestClient(app)
    assert client.get("/health").json()["status"] == "ok"
    assert client.post("/predict", json=SAMPLES[1]).json()["requires_review"] is True
    assert client.post("/predict", json={"Amount": 10}).status_code == 422
