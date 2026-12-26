# Model comparison report

## Setup

283,726 transactions after removing 1,081 exact duplicates. Split by time, so models are always tested on the future:

| Split | Rows | Frauds | Used for |
|---|---|---|---|
| Train (oldest 60%) | 170,235 | 342 | Learning |
| Validation (next 20%) | 56,745 | 57 | Choosing the model and cut-offs |
| Test (newest 20%) | 56,746 | 74 | Final scores only |

## Supervised models on test data (cut-off 0.50)

| Model | Imbalance handling | Precision | Recall | F1 | PR-AUC | ROC-AUC | False alarms | Missed |
|---|---|---|---|---|---|---|---|---|
| Logistic Regression | none | 0.724 | 0.568 | 0.636 | 0.700 | 0.971 | 16 | 32 |
| Logistic Regression | class weights | 0.023 | 0.905 | 0.044 | 0.745 | 0.981 | 2,872 | 7 |
| Logistic Regression | SMOTE | 0.295 | 0.838 | 0.437 | 0.741 | 0.977 | 148 | 12 |
| Random Forest | none | 0.960 | 0.649 | 0.774 | 0.788 | 0.952 | 2 | 26 |
| Random Forest | class weights | 0.887 | 0.743 | 0.809 | 0.812 | 0.963 | 7 | 19 |
| Random Forest | SMOTE | 0.871 | 0.730 | 0.794 | 0.813 | 0.969 | 8 | 20 |
| XGBoost | none | 0.818 | 0.730 | 0.771 | 0.769 | 0.974 | 12 | 20 |
| **XGBoost** | **class weights** | 0.784 | 0.784 | 0.784 | 0.795 | 0.965 | 16 | 16 |
| XGBoost | SMOTE | 0.737 | 0.757 | 0.747 | 0.790 | 0.966 | 20 | 18 |

**Selected: XGBoost with class weights**, because it had the best *validation* PR-AUC (0.785). Random Forest is slightly higher on test, but choosing by test score would make the final result unfair, and the gap is well inside the uncertainty.

**Final result with the tuned cut-off (0.65):** precision 0.817, recall 0.784, F1 0.800, PR-AUC 0.795 (95% range 0.70 to 0.87), ROC-AUC 0.965.

| | Predicted normal | Predicted fraud |
|---|---|---|
| **Really normal** | 56,659 | 13 (false alarms) |
| **Really fraud** | 16 (missed) | 58 (caught) |

## Effect of handling imbalance

- Recall rose and precision fell in every model.
- Logistic Regression with class weights caught the most frauds (67 of 74) but raised 2,872 false alarms, which is not practical at this cut-off.
- For XGBoost, class weights caught 4 more frauds for 4 more false alarms.
- SMOTE was not clearly better than class weights, and it is slower and adds artificial rows.

## Anomaly detectors on test data (no labels used)

| Detector | Alerts | Frauds caught | Precision | Recall | PR-AUC |
|---|---|---|---|---|---|
| Isolation Forest | 197 | 11 | 0.056 | 0.149 | 0.044 |
| Local Outlier Factor | 302 | 39 | 0.129 | 0.527 | 0.111 |
| One-Class SVM | 148 | 11 | 0.074 | 0.149 | 0.064 |

They are much weaker than supervised models here, but still useful beside them, because they can notice fraud unlike anything in the past labels.

## Findings

- Fraud is 0.17% of transactions. Accuracy is misleading: calling everything normal gives 99.87% on the test set and catches nothing.
- The median fraud is 9.82, below the normal median of 22.00. Looking only at large amounts would miss most fraud.
- The final model relies most on V14, V4, V12 and V11.
- The 16 missed frauds look almost normal (all scored below 0.08), so changing the cut-off slightly will not catch them. Better data, such as customer history, is the likely next improvement.

## Limitations

- Two days of European data from 2013: no weekly or seasonal patterns, and no modern fraud types.
- Few frauds in validation (57) and test (74), so scores and cut-offs are uncertain. The cut-offs are tied to this small sample.
- The test period is only the last 8 hours of the data.
- V1 to V28 are anonymised, so decisions cannot be explained in business terms.
- The score is a risk score, not an exact probability, because class weights change its scale.
- Model settings were fixed at sensible values rather than fully tuned.
