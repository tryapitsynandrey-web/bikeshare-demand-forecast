# 0002: Direct quantile models, calibrated only with past weeks

**Context.** The plan needs a forecast at the quantile that matches the cost ratio (P75 for 3:1), and the report needs an interval whose coverage can be checked.

**Decision.**
- Fit one `HistGradientBoostingRegressor` with quantile loss per level: P10 and P90 for the interval, and r/(r+1) for cost ratios 1:1 to 5:1 (P50, P66.7, P75, P80, P83.3). The P50 model is the point forecast; there is no separate mean model.
- Settings are fixed in `models.py` and early stopping is off. Tuning on a random validation split would mix future days into training.
- Separately fitted quantiles can cross. Each row is sorted before use and the number of crossed rows is reported.
- Calibrate P10-P90 per forecast day with conformalised quantile regression scores taken from the out-of-sample forecasts of strictly earlier cutoffs (`backtest.add_conformal`). Each earlier week was forecast by its own refitted models, so this is rolling calibration, not a single split. A fold gets a calibrated interval only after 10 earlier folds.

**Consequences.** Coverage is measured, not assumed. Because rentals grow and drift, past scores are not exchangeable with future ones, so the report claims no coverage guarantee. Seven models per fold make the full backtest take about two minutes on a laptop.
