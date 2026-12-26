# Task 7: Production readiness

**1. Deploying as a Python REST service.** `src/api.py` is a working FastAPI service. It loads the saved pipeline once, checks the input and returns the prediction as JSON. For production I would put it in a Docker container with pinned library versions, run several copies behind a load balancer, and add HTTPS, authentication, logging and a health check. A new model version would first run in *shadow mode*: it scores live traffic but nobody acts on its answers until they have been compared with the current model.

**2. How another backend uses it.** The payment system sends `POST /predict` with the transaction as JSON and gets back `risk_level`, `fraud_probability` and `requires_review`. If `requires_review` is true, it puts the transaction in the investigators' queue, highest score first. The caller needs a short timeout and a fallback, for example simple rules plus manual review, in case the service is down. For very high volumes, a message queue such as Kafka can replace direct calls.

**3. Monitoring.** Three layers:

- *Service:* response time, error rate, number of requests.
- *Predictions:* alerts per day, share of HIGH / MEDIUM / LOW, average score.
- *Quality:* precision, from investigators' decisions, and recall and PR-AUC, once confirmed fraud reports arrive. These labels can come weeks later, so the first two layers give the early warning. A small random sample of LOW transactions should also be checked, otherwise missed fraud stays invisible.

**4. Detecting drift.** *Data drift* means the inputs change. Compare each feature's recent distribution with the training data using PSI (Population Stability Index) or a Kolmogorov-Smirnov test. A common rule of thumb is that PSI above 0.2 needs investigation. *Concept drift* means fraudsters change behaviour, so the same inputs now mean something different. It shows up as falling precision or recall on newly labelled data.

**5. Retraining.** Store every scored transaction with its later confirmed label. On a schedule, or when drift is detected: build a new time-ordered dataset, train the same pipeline on older data, choose thresholds on newer data, and test on the newest. Replace the live model only if the new one beats it on the same recent test period. Keep the old version for rollback, and record the data, code and metrics of each version. Because investigators mostly label what the model flagged, include the random LOW sample to avoid the model only learning from its own choices.
