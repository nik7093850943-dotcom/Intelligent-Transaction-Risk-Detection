# Intelligent Transaction Risk Detection

A machine learning project that flags suspicious card transactions and ranks them so a fraud team knows which ones to check first.

I built this as a technical assessment. The goal was to analyse transaction data, find what makes fraud different, and turn that into a model that can score a single new transaction.

## The problem

A company processes thousands of transactions every day, and a small number of them are fraud. Nobody can review every payment by hand. What the team needs is a short list: which transactions look risky enough to be worth a person's time?

That makes this less about "fraud or not" and more about ranking. A good model should push the real frauds to the top of the list without burying investigators in false alarms.

## Dataset

I used the public [Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) dataset from Kaggle. It contains real transactions made by European cardholders over two days in September 2013.

* 284,807 transactions, of which 492 are fraud (0.17%)
* `Time`: seconds since the first transaction in the file
* `Amount`: the transaction value
* `V1` to `V28`: numeric features the bank anonymised with PCA, so their original meaning isn't public
* `Class`: 1 for fraud, 0 for normal

The assessment suggested fields such as customer ID, merchant, location and account age. This dataset doesn't have them, so I only worked with the columns that actually exist instead of making anything up.

The CSV is about 100 MB, so it isn't stored in this repository. The code downloads it automatically the first time you run it.

## Technologies

Python, pandas, NumPy, scikit-learn, imbalanced-learn (SMOTE), XGBoost, Matplotlib, Jupyter, FastAPI and pytest.

## What I did

### 1\. Exploring the data

The first thing that stands out is how rare fraud is: roughly 1 in every 600 transactions. Everything else in the project follows from that.

Some other findings:

* There are no missing values, but there are 1,081 exact duplicate rows. I removed them so the same transaction can't end up in both the training and test data.
* Fraud isn't mainly about big amounts. The median fraud is 9.82, compared with 22.00 for normal transactions, and about a third of frauds are 1.00 or less. That could be criminals testing stolen cards with tiny payments, though the data alone can't prove it.
* The fraud rate is higher in the early hours (hours 2 to 4 from the start of the file), but that rests on only a few dozen cases over two days, so I treat it as a hint rather than a rule.
* V17, V14, V12 and V10 separate fraud from normal transactions most clearly.

The charts are in `reports/figures/`.

### 2\. Preparing the data

* Split by time instead of randomly: the oldest 60% for training, the next 20% for validation and the newest 20% for testing. In real life you predict the future from the past, and a random split would let the model peek at future transactions.
* Took the log of `Amount`, because a few very large payments would otherwise dominate.
* Turned `Time` into the position in a 24-hour cycle, so 11 pm and midnight count as close together.
* Scaled the features, with a median imputer in place in case future data has gaps.
* Counted outliers but kept them. Fraud often *is* the outlier (87% of training frauds are outliers on V14), so deleting them would delete most of the fraud.

All of this lives inside a scikit-learn pipeline, so it's learned from the training data only and applied the same way to every new transaction.

### 3\. Anomaly detection

Before using the fraud labels, I tried three methods that only learn what "normal" looks like: Isolation Forest, Local Outlier Factor and One-Class SVM.

Local Outlier Factor did best, catching 39 of the 74 frauds in the test period, but most of its alerts were false alarms. That's the main lesson here: unusual doesn't mean fraudulent. A big holiday purchase is unusual but perfectly honest. These methods are still useful alongside a supervised model, because they can spot new kinds of fraud that past labels don't cover.

### 4\. Supervised models

I trained Logistic Regression, Random Forest and XGBoost, each in three versions:

* no special handling of the imbalance
* class weights, so a missed fraud counts far more during training
* SMOTE, which creates synthetic fraud examples, applied inside the training pipeline only

I chose the final model on the validation data and only used the test data once at the end, so the reported results are a fair estimate.

Accuracy isn't a useful measure here. A model that calls every transaction normal scores 99.87% accuracy and catches nothing. So I focused on precision, recall, F1 and especially PR-AUC.

## Results

The final model is **XGBoost with class weights**. On the newest 20% of the data, which it never saw during training:

|Metric|Score|
|-|-|
|Frauds caught|58 of 74 (recall 78%)|
|Alerts that were real fraud|82% (precision)|
|False alarms|13 out of about 56,700 transactions|
|F1|0.80|
|PR-AUC|0.79|
|ROC-AUC|0.965|

A few more observations:

* Random Forest scored slightly higher on the test set. I didn't switch to it, because choosing a model by its test score would make the test result meaningless. With only 74 test frauds, the two are effectively tied.
* Handling the imbalance raised recall in every model but also raised false alarms. For Logistic Regression it went too far: 67 frauds caught, but 2,872 false alarms.
* The 16 missed frauds look almost exactly like normal transactions. Adjusting the cut-off won't catch them; that would need extra information such as customer history.

The full comparison is in `reports/MODEL\_REPORT.md`.

### Scoring a transaction

`predict\_transaction()` in `src/predict.py` loads the saved pipeline and returns something like:

```python
{
    "transaction\_id": "ROW-229712",
    "risk\_level": "HIGH",
    "fraud\_probability": 1.0,
    "requires\_review": True
}
```

HIGH and MEDIUM transactions are sent for review. Both cut-offs were chosen on the validation data. The score works best as a risk ranking rather than an exact probability, because class weights change its scale.

There's also a small FastAPI service in `src/api.py` that exposes the same function over HTTP. My notes on deployment, monitoring, drift and retraining are in `reports/PRODUCTION\_READINESS.md`.

## How to run it

You'll need Python 3.12 or newer and an internet connection for the first run.

```bash
git clone https://github.com/nik7093850943-dotcom/Intelligent-Transaction-Risk-Detection.git
cd Intelligent-Transaction-Risk-Detection
python -m venv .venv
```

Activate the environment. On Windows:

```bash
.venv\\Scripts\\activate
```

On Mac or Linux:

```bash
source .venv/bin/activate
```

Then install the libraries:

```bash
pip install -r requirements.txt
```

Then pick what you want to do:

|Command|What it does|
|-|-|
|`python -m src.predict`|Scores three sample transactions with the saved model (a few seconds)|
|`python run\_all.py`|Downloads the data and reruns the whole project (about 5 to 10 minutes)|
|`jupyter notebook notebooks/fraud\_detection.ipynb`|Opens the full analysis|
|`python -m pytest -q`|Runs the tests|
|`uvicorn src.api:app --port 8000`|Starts the API; try it at http://localhost:8000/docs|

On Windows you can also just double-click `START\_HERE.bat`, which sets everything up and gives you a menu.

## Project structure

```
run\_all.py          runs the full workflow
src/
  config.py         settings
  data.py           loading, cleaning and the time-based split
  features.py       feature engineering and preprocessing
  plots.py          charts
  anomaly.py        Isolation Forest, LOF, One-Class SVM
  train.py          model training, imbalance handling, thresholds
  predict.py        predict\_transaction()
  api.py            REST service
notebooks/          the full analysis with explanations
reports/            model report, production notes, result tables and charts
models/             saved pipeline and its settings
tests/              automated tests
```

## Limitations

* The data covers only two days from 2013, so there's no weekly pattern and no recent fraud behaviour.
* There are only 57 frauds in the validation set and 74 in the test set, so all the scores carry real uncertainty (the PR-AUC 95% range is roughly 0.70 to 0.87).
* The test period covers only the last eight hours of the data.
* Because the main features are anonymised, I can say which ones matter but not what they mean.
* There are no customer or merchant fields, so the model can't compare a transaction with someone's usual behaviour.
* I used sensible default settings rather than full hyperparameter tuning.
* ## \## AI tool usage
* ## 
* ## As the assessment allows, I used Claude (Anthropic) on this project.
* ## 
* ## \*\*AI-assisted:\*\* the Python source code, the Jupyter notebook, the charts,
* ## the tests and the first drafts of the documentation.
* ## 
* ## \*\*My own work:\*\*
* ## \- Set up and ran the project on my own Windows laptop in VS Code: created the
* ## &#x20; Python environment, installed the libraries, fixed the setup problems I hit
* ## &#x20; (such as the PowerShell script error), and reran the full pipeline to
* ## &#x20; confirm the results.
* ## \- Went through every file to understand how the data cleaning, time-based
* ## &#x20; split, pipeline, models and thresholds work, so that I can explain and
* ## &#x20; modify them.
* ## \- Checked the results and charts against the code and the notebook.
* ## \- Made my own changes: \[list them, e.g. "added a rule that sends any
* ## &#x20; transaction above 10,000 for review" or "tested a different SMOTE ratio
* ## &#x20; and compared the results"].
* ## \- Decided what to include in the repository, prepared it and published it
* ## &#x20; on GitHub.

