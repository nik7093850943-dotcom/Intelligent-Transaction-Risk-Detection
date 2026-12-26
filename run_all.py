"""Run the whole project: python run_all.py  (about 5-10 minutes)."""
import json

import matplotlib
matplotlib.use("Agg")                          # save charts without opening windows
import matplotlib.pyplot as plt

from src import anomaly, config as cfg, data, plots, train as tr


def save_samples(test, probability, thresholds):
    """Save three real test rows so predict.py and the API can be tried easily."""
    y = test[cfg.TARGET].to_numpy()
    middle = (probability >= thresholds["review"]) & (probability < thresholds["high"])
    picks = [("normal", (y == 0) & (probability < thresholds["review"])),
             ("fraud", (y == 1) & (probability >= thresholds["high"])),
             ("borderline", middle)]
    samples = []
    for _, mask in picks:
        if mask.any():
            row = test[mask].iloc[0]
            samples.append({"transaction_id": f"ROW-{test[mask].index[0]}",
                            "actual_label": "fraud" if row[cfg.TARGET] == 1 else "normal",
                            **{c: float(row[c]) for c in cfg.RAW_FEATURES}})
    path = cfg.ROOT / "data" / "sample_transactions.json"
    path.write_text(json.dumps(samples, indent=2))


def main():
    cfg.FIGURES.mkdir(parents=True, exist_ok=True)

    print("1/5 Loading, checking and cleaning the data")
    raw = data.load_data()
    print(data.quality_report(raw).to_string())
    df = data.clean_data(raw)
    train, valid, test = data.time_split(df)
    print(data.split_summary(train, valid, test).to_string())
    data.outlier_summary(train).to_csv(cfg.REPORTS / "outliers.csv")

    print("2/5 Drawing the EDA charts")
    for chart in (plots.class_balance, plots.amount_distribution, plots.hourly_pattern,
                  plots.class_gap, plots.top_feature_shapes):
        chart(df)

    print("3/5 Anomaly detection")
    detectors, _ = anomaly.run_anomaly_detection(train, valid, test)
    detectors.round(4).to_csv(cfg.REPORTS / "anomaly_results.csv")
    plots.anomaly_comparison(detectors)
    print(detectors.round(3).to_string())

    print("4/5 Training 9 models (the slow part)")
    valid_table, pipelines = tr.train_all(train, valid)
    valid_table.round(4).to_csv(cfg.REPORTS / "validation_results.csv")
    best = valid_table["pr_auc"].idxmax()      # chosen WITHOUT looking at test
    pipe = pipelines[best]
    valid_p = pipe.predict_proba(valid[cfg.RAW_FEATURES])[:, 1]
    thresholds = tr.choose_thresholds(valid[cfg.TARGET], valid_p)

    print("5/5 Final check on the test data, saving results")
    y = test[cfg.TARGET]
    result, probabilities = tr.test_table(pipelines, test)
    result.round(4).to_csv(cfg.REPORTS / "test_results.csv")
    final = tr.evaluate(y, probabilities[best], thresholds["review"])
    low, high = tr.bootstrap_interval(y, probabilities[best])
    ranking = tr.feature_importance(pipe, valid)
    ranking.round(4).to_csv(cfg.REPORTS / "feature_importance.csv")

    plots.pr_curves(y, probabilities)
    plots.imbalance_comparison(result)
    plots.confusion_matrices(
        result.loc[(best[0], "none")], final,
        [f"{best[0]}: no handling, cut-off 0.50",
         f"Final: {best[1]}, cut-off {thresholds['review']:.2f}"])
    plots.importance(ranking)
    plt.close("all")
    tr.save_model(pipe, best, thresholds, train, final)
    save_samples(test, probabilities[best], thresholds)

    print(result.round(3).to_string())
    print(f"\nChosen model: {best[0]} with {best[1]}; thresholds {thresholds}")
    print(f"Test PR-AUC {final['pr_auc']:.3f} (95% range {low:.3f} to {high:.3f})")
    print(f"Precision {final['precision']:.3f}, recall {final['recall']:.3f}: caught "
          f"{final['TP']} frauds, missed {final['FN']}, false alarms {final['FP']}")
    print("Saved: models/, reports/")


if __name__ == "__main__":
    main()
