"""Run every model on every scenario and save tables + figures.

Usage:  python src/run_experiments.py data/TrafficTwoMonth-MAIN.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.model_selection import TimeSeriesSplit, cross_val_score

import traffic_ml as T


def eda_figures(df: pd.DataFrame, out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    df.groupby("Hour")["Total"].mean().plot(ax=axes[0], marker="o")
    axes[0].set(title="Average vehicles per 15 min by hour", xlabel="Hour of day", ylabel="Vehicles")
    (pd.crosstab(df["Hour"], df[T.TARGET], normalize="index")[T.CLASS_ORDER]
       .plot(kind="bar", stacked=True, ax=axes[1], width=0.9))
    axes[1].set(title="Traffic situation share by hour", xlabel="Hour of day", ylabel="Share")
    fig.tight_layout()
    fig.savefig(out_dir / "figures" / "eda_hourly_profile.png", dpi=150)
    plt.close(fig)


def main(csv: str, out: str = "reports") -> None:
    out_dir = Path(out)
    (out_dir / "figures").mkdir(parents=True, exist_ok=True)

    df = T.build_features(T.load_data(csv))
    train, test = T.chronological_split(df)
    print(f"rows: {len(df)} | train: {len(train)} | test: {len(test)} | "
          f"weekday labels corrected on {df.attrs['weekday_labels_corrected']} days")
    eda_figures(df, out_dir)
    print("class balance (train):\n", train[T.TARGET].value_counts(normalize=True).round(3))

    rows = []
    for scen, feats in T.SCENARIOS.items():
        tag = scen.split()[0]
        for name, model in T.get_models().items():
            model.fit(train[feats], train["Label"])
            res = T.evaluate(model, test[feats], test["Label"])
            cv = cross_val_score(T.get_models()[name], df[feats], df["Label"],
                                 cv=TimeSeriesSplit(5), scoring="f1_macro")
            rows.append({"scenario": scen, "model": name,
                         **{k: round(v, 4) for k, v in res.items() if k != "pred"},
                         "cv_macro_f1_mean": round(cv.mean(), 4), "cv_macro_f1_std": round(cv.std(), 4)})
            print(f"\n=== {scen} | {name} ===\n{T.report_text(test['Label'], res['pred'])}")

            fig, ax = plt.subplots(figsize=(5, 4))
            ConfusionMatrixDisplay.from_predictions(
                test["Label"], res["pred"], labels=range(len(T.CLASS_ORDER)),
                display_labels=T.CLASS_ORDER, cmap="Blues", ax=ax, colorbar=False)
            ax.set_title(f"{name} - {tag}")
            fig.tight_layout()
            fig.savefig(out_dir / "figures" / f"cm_{tag}_{name.replace(' ', '_')}.png", dpi=150)
            plt.close(fig)

            imp = T.feature_importance(model, feats)
            if imp is not None and name == "Random Forest":
                imp.to_csv(out_dir / f"importance_{tag}.csv", index=False)
                fig, ax = plt.subplots(figsize=(6, 4))
                ax.barh(imp["Feature"][::-1], imp["Importance"][::-1])
                ax.set_title(f"Random Forest feature importance - {tag}")
                fig.tight_layout()
                fig.savefig(out_dir / "figures" / f"importance_{tag}.png", dpi=150)
                plt.close(fig)

    results = pd.DataFrame(rows)
    results.to_csv(out_dir / "model_comparison.csv", index=False)
    print("\n", results.to_string(index=False))

    pivot = results.pivot(index="model", columns="scenario", values="macro_f1")
    ax = pivot.plot(kind="bar", rot=0, figsize=(8, 4.5))
    ax.set_ylabel("Macro F1 (test set)")
    ax.set_title("Model comparison")
    ax.grid(axis="y", alpha=.3)
    plt.tight_layout()
    plt.savefig(out_dir / "figures" / "model_comparison.png", dpi=150)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--out", default="reports")
    a = ap.parse_args()
    main(a.csv, a.out)
