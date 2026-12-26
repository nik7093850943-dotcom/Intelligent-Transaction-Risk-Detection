"""All settings in one place. Change a value here and re-run to experiment."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = ROOT / "data" / "creditcard.csv"
MODEL_FILE = ROOT / "models" / "fraud_pipeline.joblib"
METADATA_FILE = ROOT / "models" / "metadata.json"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"

# Public copy of the Kaggle file "mlg-ulb/creditcardfraud" (no login needed).
DATA_URL = (
    "https://raw.githubusercontent.com/nsethi31/"
    "Kaggle-Data-Credit-Card-Fraud-Detection/master/creditcard.csv"
)
EXPECTED_ROWS, EXPECTED_FRAUDS = 284_807, 492

SEED = 42                 # makes every random step repeatable
TARGET = "Class"          # 1 = fraud, 0 = normal
V_COLUMNS = [f"V{i}" for i in range(1, 29)]
RAW_FEATURES = ["Time"] + V_COLUMNS + ["Amount"]

TRAIN_SHARE, VALID_SHARE = 0.60, 0.20   # the remaining 20% is the test set
REVIEW_BUDGET = 0.005     # anomaly detectors flag the strangest 0.5%
SMOTE_RATIO = 0.10        # after SMOTE: 1 fraud for every 10 normal rows
HIGH_RISK_PRECISION = 0.95  # validation precision wanted for the HIGH level
