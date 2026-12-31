# Traffic Congestion Prediction

Classifying traffic congestion level (**low / normal / high / heavy**) from vehicle counts and time of day,
and comparing KNN, AdaBoost, Random Forest and XGBoost.

![hourly profile](reports/figures/eda_hourly_profile.png)

## Questions
1. **Nowcast:** can the congestion level be recognised from the current car / bike / bus / truck counts plus time features?
2. **Forecast:** how much can be predicted from the time of day and weekday alone, with no counts?

## Data
`TrafficTwoMonth-MAIN.csv`: 5,952 rows, one per 15 minutes over 62 days (two blocks of 31 days).
Columns: Time, Date, Day of the week, CarCount, BikeCount, BusCount, TruckCount, Total, Traffic Situation.
Class balance: normal 61%, heavy 19%, low 14%, high 6%. **Source: add link here.**

Data quality notes (handled in `src/traffic_ml.py`):
- `Time` is 12-hour (`1:15:00 PM`). `pd.to_timedelta` silently drops AM/PM, so times are parsed with an explicit format.
- `Date` is only the day of the month (10..31, 1..9) and repeats, so rows are used in file order, which is chronological.
- Two weekday labels (days 21 and 22) were swapped; weekday is rebuilt from each block's first day.
- 244 rows repeat the exact vehicle counts of an earlier row (in both blocks), and in the second block some counts stay stuck at one value for a while (e.g. CarCount = 125 for 13 consecutive readings on one morning). They are kept, but worth knowing about.

## Method
- Features: minute of day, cyclical hour encoding (sin/cos), weekday, weekend flag. `Total` is dropped (it is the sum of the four counts).
- **Chronological split**: first 80% of rows train, last 20% test, so the model never trains on the future.
  Also 5-fold `TimeSeriesSplit` cross-validation.
- Metric: **macro F1** (accuracy is misleading with 61% "normal"). Majority-class baseline accuracy on the test set: **0.539**.
- KNN uses feature scaling.

## Results (test set, last 20% of the data)

| Scenario | Model | Accuracy | Macro F1 | CV macro F1 (mean ± sd) |
|---|---|---|---|---|
| Nowcast | KNN | 0.898 | 0.841 | 0.797 ± 0.050 |
| Nowcast | AdaBoost | 0.788 | 0.625 | 0.596 ± 0.032 |
| Nowcast | Random Forest | 0.958 | 0.936 | 0.905 ± 0.027 |
| Nowcast | **XGBoost** | **0.970** | **0.958** | **0.936 ± 0.018** |
| Forecast | KNN | 0.628 | 0.418 | 0.446 ± 0.053 |
| Forecast | AdaBoost | 0.631 | 0.335 | 0.320 ± 0.037 |
| Forecast | Random Forest | 0.691 | 0.464 | 0.462 ± 0.054 |
| Forecast | **XGBoost** | **0.711** | 0.448 | 0.455 ± 0.057 |

![comparison](reports/figures/model_comparison.png)

## Takeaways
- **XGBoost and Random Forest are clearly best at the nowcast** (macro F1 0.96 and 0.94); AdaBoost with default settings is weakest.
- The counts matter most: car, truck and bus counts carry about 80% of the Random Forest importance (`reports/importance_nowcast.csv`).
- **Time alone predicts congestion only moderately** (about 71% accuracy against a 54% baseline). The "heavy" class (rush hours, F1 about 0.8) is predictable from time alone;
  the rare "high" class is almost never predicted.
- Caution: the label looks like a near-deterministic function of the vehicle counts (a depth-6 decision tree on the counts gets about 99.9% in cross-validation),
  so the high nowcast scores show the models recovering a labelling rule, not forecasting. The forecast scenario is the more realistic test.

## Limitations / next steps
Only two months from one location; no weather or holidays; no hyperparameter tuning; some count values repeat or get stuck (see data notes).
Next: tune XGBoost, handle class imbalance (class weights), add lag features for true short-term forecasting.

## Run it
```bash
pip install -r requirements.txt
python src/run_experiments.py data/TrafficTwoMonth-MAIN.csv
```
Tables and figures are written to `reports/`.
