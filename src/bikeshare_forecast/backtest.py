"""Rolling-origin backtest: a weekly plan made every Saturday for the following Sun-Sat."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from bikeshare_forecast.features import HORIZONS
from bikeshare_forecast.models import QuantileModel, qkey

CONFORMAL_WARMUP = 10  # folds of past residuals per horizon before an offset is used
SATURDAY = 5


def cutoffs(day: pd.DataFrame, first: str) -> list[pd.Timestamp]:
    """Saturdays from `first` whose full Sun-Sat week is in the data."""
    last_day = pd.Timestamp(day.index.max())
    sats = pd.date_range(first, last_day, freq="W-SAT")
    return [c for c in sats if c + pd.Timedelta(days=7) <= last_day]


def seasonal_scale(day: pd.DataFrame, cutoff: pd.Timestamp) -> float:
    """MASE denominator: in-sample MAE of the lag-7 naive forecast, training days only."""
    y = day.loc[:cutoff, "cnt"].astype(float)
    return float((y - y.shift(7)).abs().dropna().mean())


@dataclass(frozen=True)
class Run:
    forecasts: pd.DataFrame  # one row per (cutoff, horizon) with quantiles and baselines
    crossed_rows: int


def run(
    day: pd.DataFrame,
    rows: pd.DataFrame,
    folds: list[pd.Timestamp],
    features: list[str],
    quantiles: tuple[float, ...],
) -> Run:
    """Fit on every origin whose target is observed by the cutoff, predict the next week."""
    parts: list[pd.DataFrame] = []
    crossed = 0
    for cutoff in folds:
        train = rows[(rows["target"] <= cutoff) & rows["ratio"].notna()]
        test = rows[rows["origin"] == cutoff]
        model = QuantileModel(features, quantiles).fit(train)
        pred, c = model.predict(test)
        crossed += c
        keep = test[["origin", "target", "h", "y", "level", "seasonal_naive", "weekday_mean4"]]
        part = pd.concat([keep, pred], axis=1).rename(columns={"origin": "cutoff"})
        part["scale"] = seasonal_scale(day, cutoff)
        parts.append(part)
    return Run(pd.concat(parts, ignore_index=True), crossed)


def add_conformal(forecasts: pd.DataFrame, lo: float = 0.1, hi: float = 0.9) -> pd.DataFrame:
    """Widen [lo, hi] per horizon with out-of-sample scores from earlier folds only.

    Conformalised quantile regression scores, calibrated on a rolling origin: each
    earlier fold had its own refitted models, so this is not a single split.

    Score = max(q_lo - y, y - q_hi). The offset for a fold uses scores of strictly
    earlier cutoffs at the same horizon; with fewer than CONFORMAL_WARMUP of them the
    fold gets no conformal interval. No coverage guarantee is claimed: demand grows
    and drifts, so past scores are not exchangeable with future ones.
    """
    out = forecasts.sort_values(["cutoff", "h"]).copy()
    ql, qh = qkey(lo), qkey(hi)
    y = out["y"].to_numpy(dtype=float)
    score = np.maximum(out[ql].to_numpy(dtype=float) - y, y - out[qh].to_numpy(dtype=float))
    offsets = np.full(len(out), np.nan)
    coverage = round(hi - lo, 9)
    for h in HORIZONS:
        idx = np.flatnonzero(out["h"].to_numpy() == h)
        for k, i in enumerate(idx):
            past = score[idx[:k]]
            if len(past) < CONFORMAL_WARMUP:
                continue
            offsets[i] = conformal_offset(past, coverage)
    out["conformal_lo"] = np.maximum(out[ql] - offsets, 0.0)
    out["conformal_hi"] = out[qh] + offsets
    return out


def conformal_offset(scores: np.ndarray, coverage: float) -> float:
    """The k-th smallest score, k = ceil((n + 1) * coverage), capped at the largest."""
    n = len(scores)
    k = min(n, math.ceil(round((n + 1) * coverage, 9)))
    return float(np.sort(scores)[k - 1])


def pinball(actual: ArrayLike, forecast: ArrayLike, tau: float) -> float:
    """Mean quantile (pinball) loss of a tau-quantile forecast; lower is better."""
    diff = np.asarray(actual, dtype=float) - np.asarray(forecast, dtype=float)
    return float(np.mean(np.maximum(tau * diff, (tau - 1) * diff)))
