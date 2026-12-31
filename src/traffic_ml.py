"""Traffic congestion classification: data prep, models and evaluation."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

SEED = 1234
TARGET = "Traffic Situation"
# Ordered from least to most congested, so label 0..3 has a meaning.
CLASS_ORDER = ["low", "normal", "high", "heavy"]
COUNT_COLS = ["CarCount", "BikeCount", "BusCount", "TruckCount"]


# --------------------------------------------------------------------------- data
def _parse_time(s: pd.Series) -> pd.Series:
    """Parse '2:30:00 PM' or '14:30:00' into a Timedelta since midnight.

    Do NOT use pd.to_timedelta here: it silently ignores AM/PM, so 1:15 PM
    would become 1:15 instead of 13:15.
    """
    for fmt in ("%I:%M:%S %p", "%H:%M:%S"):
        try:
            t = pd.to_datetime(s.str.strip(), format=fmt)
            return t - t.dt.normalize()
        except ValueError:
            continue
    raise ValueError("Unrecognised time format in the 'Time' column")


def load_data(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    df[TARGET] = df[TARGET].str.strip().str.lower()
    return df


WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create time features from the raw columns.

    Notes on this dataset:
    * `Date` is only the day of the month (10..31, 1..9), so it cannot be turned
      into a real date. Rows are already in time order, so file order is used.
    * The file holds two ~31-day blocks. A new block starts when a day-of-month
      value repeats. The given weekday labels contain a few errors (e.g. day 21
      labelled Sunday and day 22 Saturday), so weekday is rebuilt from the first
      day of each block.
    """
    out = df.copy().reset_index(drop=True)
    minutes = (_parse_time(out["Time"]).dt.total_seconds() / 60).astype(int)
    out["MinuteOfDay"] = minutes
    out["Hour"] = minutes // 60

    out["DayIndex"] = (minutes.diff().fillna(0) < 0).cumsum()   # +1 at every midnight
    day = out.groupby("DayIndex").agg(Date=("Date", "first"), Label=("Day of the week", "first"))
    block, seen, block_ids = 0, set(), []
    for d in day["Date"]:
        if d in seen:
            block, seen = block + 1, set()
        seen.add(d)
        block_ids.append(block)
    day["Block"] = block_ids
    start = day.groupby("Block")["Label"].transform("first").map(WEEKDAYS.index)
    offset = day.groupby("Block").cumcount()
    day["DayOfWeek"] = (start + offset) % 7
    day["LabelFixed"] = day["DayOfWeek"] != day["Label"].map(WEEKDAYS.index)
    out = out.join(day[["Block", "DayOfWeek", "LabelFixed"]], on="DayIndex")
    out.attrs["weekday_labels_corrected"] = int(day["LabelFixed"].sum())

    out["IsWeekend"] = (out["DayOfWeek"] >= 5).astype(int)
    out["HourSin"] = np.sin(2 * np.pi * minutes / 1440)   # 23:45 is close to 00:00
    out["HourCos"] = np.cos(2 * np.pi * minutes / 1440)
    out["Label"] = out[TARGET].map({c: i for i, c in enumerate(CLASS_ORDER)})
    if out["Label"].isna().any():
        raise ValueError(f"Unexpected classes: {sorted(out[TARGET].unique())}")
    return out


TIME_FEATURES = ["MinuteOfDay", "HourSin", "HourCos", "DayOfWeek", "IsWeekend"]
# 'Total' is the sum of the four counts, so it is dropped as redundant.
SCENARIOS = {
    "nowcast (vehicle counts + time)": COUNT_COLS + TIME_FEATURES,
    "forecast (time only)": TIME_FEATURES,
}


def chronological_split(df: pd.DataFrame, test_size: float = 0.2):
    """Train on the past, test on the future (rows are in time order, no shuffling)."""
    cut = int(len(df) * (1 - test_size))
    return df.iloc[:cut], df.iloc[cut:]


# ------------------------------------------------------------------------- models
def get_models() -> dict:
    return {
        "KNN": make_pipeline(StandardScaler(), KNeighborsClassifier()),
        "AdaBoost": AdaBoostClassifier(random_state=SEED),
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1),
        "XGBoost": XGBClassifier(n_estimators=300, learning_rate=0.1, max_depth=4,
                                 random_state=SEED, eval_metric="mlogloss"),
    }


def evaluate(model, X_test, y_test) -> dict:
    pred = model.predict(X_test)
    return {
        "accuracy": accuracy_score(y_test, pred),
        "macro_f1": f1_score(y_test, pred, average="macro"),
        "weighted_f1": f1_score(y_test, pred, average="weighted"),
        "pred": pred,
    }


def report_text(y_test, pred) -> str:
    present = sorted(set(y_test) | set(pred))
    return classification_report(y_test, pred, labels=present,
                                 target_names=[CLASS_ORDER[i] for i in present],
                                 zero_division=0)


def feature_importance(model, features: list[str]) -> pd.DataFrame | None:
    est = model.steps[-1][1] if hasattr(model, "steps") else model
    if not hasattr(est, "feature_importances_"):
        return None
    return (pd.DataFrame({"Feature": features, "Importance": est.feature_importances_})
            .sort_values("Importance", ascending=False).reset_index(drop=True))
