"""All charts. Each function saves a PNG in reports/figures and returns the figure."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter
from sklearn.metrics import precision_recall_curve

from src import config as cfg

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, GREY = "#191919", "#666666"
NORMAL, FRAUD = BLUE, ORANGE

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 150, "font.size": 10.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#c8c8c8", "axes.labelcolor": GREY,
    "xtick.color": GREY, "ytick.color": GREY, "text.color": INK,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.titlecolor": INK, "axes.grid": True, "grid.color": "#ebebeb",
    "axes.axisbelow": True, "legend.frameon": False,
})


def _save(fig, name):
    cfg.FIGURES.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(cfg.FIGURES / f"{name}.png", bbox_inches="tight")
    return fig


def class_balance(df):
    counts = df[cfg.TARGET].value_counts().reindex([0, 1])
    fig, ax = plt.subplots(figsize=(7, 2.6))
    ax.barh(["Normal", "Fraud"], counts, color=[NORMAL, FRAUD], height=0.55)
    ax.set_xscale("log")
    ax.set_xlim(100, 3_000_000)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    for i, n in enumerate(counts):
        ax.text(n * 1.1, i, f"{n:,}  ({n / len(df):.2%})", va="center")
    ax.set(title="Fraud is extremely rare",
           xlabel="Transactions (log scale: each gridline is 10x more)")
    return _save(fig, "01_class_balance")


def amount_distribution(df):
    bins = np.logspace(-2, np.log10(df["Amount"].max()), 45)
    fig, ax = plt.subplots(figsize=(7.5, 4))
    for label, color, name in [(0, NORMAL, "Normal"), (1, FRAUD, "Fraud")]:
        amounts = df.loc[df[cfg.TARGET] == label, "Amount"]
        amounts = amounts[amounts > 0]
        ax.hist(amounts, bins=bins, weights=np.full(len(amounts), 100 / len(amounts)),
                histtype="step", linewidth=2, color=color, label=name)
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:,.10g}"))
    ax.set(title="Fraud amounts overlap with normal amounts",
           xlabel="Transaction amount (log scale, zero amounts not shown)",
           ylabel="% of that class")
    ax.legend()
    return _save(fig, "02_amount_distribution")


def hourly_pattern(df):
    hour = (df["Time"] // 3600 % 24).astype(int)
    grouped = df.groupby(hour)[cfg.TARGET].agg(["size", "mean"])
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(8, 5.4), sharex=True)
    top.bar(grouped.index, grouped["size"] / 1000, color=NORMAL, width=0.75)
    top.set(title="All transactions", ylabel="Thousands")
    bottom.bar(grouped.index, grouped["mean"] * 100, color=FRAUD, width=0.75)
    bottom.axhline(df[cfg.TARGET].mean() * 100, color=GREY, linewidth=1, linestyle="--")
    bottom.text(23.6, df[cfg.TARGET].mean() * 100 + 0.04, "overall rate",
                ha="right", color=GREY)
    bottom.set(title="Fraud rate", ylabel="% fraud", xticks=range(0, 24, 2),
               xlabel="Hour in the 24-hour cycle (hour 0 = first transaction in the file)")
    for ax in (top, bottom):
        ax.grid(axis="x", visible=False)
    return _save(fig, "03_hourly_pattern")


def class_gap_table(df):
    """How far apart fraud and normal averages are, in standard deviations."""
    fraud = df[df[cfg.TARGET] == 1][cfg.V_COLUMNS + ["Amount"]]
    normal = df[df[cfg.TARGET] == 0][cfg.V_COLUMNS + ["Amount"]]
    gap = (fraud.mean() - normal.mean()) / normal.std()
    return gap.reindex(gap.abs().sort_values(ascending=False).index)


def class_gap(df, top=12):
    gap = class_gap_table(df).head(top)[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ax.barh(gap.index, gap, color=ORANGE, height=0.65)
    ax.axvline(0, color=GREY, linewidth=1)
    ax.grid(axis="y", visible=False)
    ax.set(title="Where frauds differ most from normal transactions",
           xlabel="Fraud average minus normal average (in normal standard deviations)")
    return _save(fig, "04_feature_gap")


def top_feature_shapes(df, columns=("V17", "V14", "V12", "V10")):
    fig, axes = plt.subplots(2, 2, figsize=(9, 5.8))
    for ax, col in zip(axes.flat, columns):
        bins = np.linspace(*df[col].quantile([0.0002, 0.9998]), 60)
        for label, color, name in [(0, NORMAL, "Normal"), (1, FRAUD, "Fraud")]:
            values = df.loc[df[cfg.TARGET] == label, col].clip(bins[0], bins[-1])
            ax.hist(values, bins=bins, weights=np.full(len(values), 100 / len(values)),
                    histtype="step", linewidth=1.8, color=color, label=name)
        ax.set(title=col, ylabel="% of that class")
    axes[0, 0].legend(loc="upper left")
    fig.supxlabel("Feature value (extreme values are grouped into the bars at the edges)",
                  fontsize=10, color=GREY)
    return _save(fig, "05_top_feature_shapes")


def anomaly_comparison(table):
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    y = np.arange(len(table))
    for offset, metric, color in [(-0.19, "precision", BLUE), (0.19, "recall", AQUA)]:
        ax.barh(y + offset, table[metric] * 100, height=0.34, color=color,
                label=metric.capitalize())
        for i, v in enumerate(table[metric] * 100):
            ax.text(v + 0.7, i + offset, f"{v:.0f}%", va="center")
    ax.set_yticks(y, table.index)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set(title="Anomaly detectors on test data", xlabel="%",
           xlim=(0, max(60, table["recall"].max() * 118)))
    ax.legend(loc="lower right")
    return _save(fig, "06_anomaly_detectors")


def pr_curves(y, probabilities, strategy="class weights"):
    fig, ax = plt.subplots(figsize=(7, 5))
    colors = {"Logistic Regression": BLUE, "Random Forest": ORANGE, "XGBoost": AQUA}
    for (name, used), p in probabilities.items():
        if used == strategy:
            precision, recall, _ = precision_recall_curve(y, p)
            ax.plot(recall, precision, color=colors[name], linewidth=2, label=name,
                    drawstyle="steps-post")
    ax.set(title=f"Precision-recall curves on test data ({strategy})",
           xlabel="Recall (share of frauds caught)",
           ylabel="Precision (share of alerts that are fraud)",
           xlim=(0, 1), ylim=(0, 1.03))
    ax.legend(loc="lower left")
    return _save(fig, "07_pr_curves")


def imbalance_comparison(table):
    colors = {"none": BLUE, "class weights": ORANGE, "SMOTE": AQUA}
    fig, axes = plt.subplots(1, 3, figsize=(11, 4), sharey=True)
    for ax, metric, title in zip(axes, ["precision", "recall", "pr_auc"],
                                 ["Precision", "Recall", "PR-AUC"]):
        wide = table[metric].unstack()
        for i, strategy in enumerate(colors):
            x = np.arange(len(wide)) + (i - 1) * 0.27
            ax.bar(x, wide[strategy], width=0.24, color=colors[strategy], label=strategy)
            for xi, v in zip(x, wide[strategy]):
                ax.text(xi, v + 0.012, f"{v:.2f}", ha="center", fontsize=8.5)
        ax.set_xticks(range(len(wide)), [n.replace(" ", "\n") for n in wide.index])
        ax.set(title=title, ylim=(0, 1.05))
        ax.grid(axis="x", visible=False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncols=3, bbox_to_anchor=(0.5, -0.07))
    return _save(fig, "08_imbalance_comparison")


def confusion_matrices(before, after, titles):
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4))
    for ax, m, title in zip(axes, [before, after], titles):
        cells = np.array([[m["TN"], m["FP"]], [m["FN"], m["TP"]]], dtype=int)
        names = [["Correctly passed", "False alarm"], ["Missed fraud", "Fraud caught"]]
        good = np.array([[1, 0], [0, 1]])
        ax.imshow(good, cmap=plt.matplotlib.colors.ListedColormap(["#fbe3d6", "#d8e8fb"]))
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cells[i, j]:,}\n{names[i][j]}", ha="center", va="center")
        ax.set_xticks([0, 1], ["Predicted normal", "Predicted fraud"])
        ax.set_yticks([0, 1], ["Really\nnormal", "Really\nfraud"])
        ax.grid(False)
        ax.set_title(title)
    return _save(fig, "09_confusion_matrices")


def importance(table, top=12):
    part = table.head(top)[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ax.barh(part.index, part["pr_auc_drop"], xerr=part["std"], color=BLUE, height=0.65,
            error_kw={"ecolor": GREY, "elinewidth": 1})
    ax.grid(axis="y", visible=False)
    ax.set(title="Features the final model depends on most",
           xlabel="Drop in validation PR-AUC when the column is shuffled")
    return _save(fig, "10_feature_importance")
