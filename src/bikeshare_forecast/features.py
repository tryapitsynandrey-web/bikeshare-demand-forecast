"""Leakage-safe features for direct 1-7 day forecasts made at a cutoff (origin) date.

Every value derived from rentals uses only days up to and including the origin.
Calendar columns (weekday, month, holiday) of the target day are known in advance.
Observed weather of the target day is not: it is added only for the hindsight benchmark.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd

HORIZONS = tuple(range(1, 8))
LEVEL_WINDOW = 28
HISTORY_DAYS = LEVEL_WINDOW  # first usable origin needs a full level window and y[t-28]

CALENDAR = ["h", "dow", "month", "holiday", "workingday"]
LAGS = ["last_ratio", "mean7_ratio", "same_wd_ratio", "wd_mean4_ratio"]
WEATHER = ["weathersit", "temp", "hum", "windspeed"]

Level = Literal["median", "mean"]


def feature_columns(weather: bool = False) -> list[str]:
    return CALENDAR + LAGS + (WEATHER if weather else [])


def build(day: pd.DataFrame, level: Level = "median") -> pd.DataFrame:
    """One row per (origin, horizon) for every origin with a full history.

    Columns: origin, target, the features, `level` (L, frozen at the origin), the
    two baseline forecasts, `y` (the target day's rentals, NaN past the data) and
    `ratio` = y / L, the model target.
    """
    y = day["cnt"].astype(float).to_numpy()
    dates = pd.DatetimeIndex(day.index)
    n = len(y)
    rolling = pd.Series(y).rolling(LEVEL_WINDOW, min_periods=LEVEL_WINDOW)
    levels = (rolling.median() if level == "median" else rolling.mean()).to_numpy()
    levels = np.maximum(levels, 1.0)  # a closed system (level 0) must not divide by zero
    mean7 = pd.Series(y).rolling(7, min_periods=7).mean().to_numpy()

    origins = np.arange(HISTORY_DAYS - 1, n)
    frames: list[pd.DataFrame] = []
    for h in HORIZONS:
        t = origins + h
        inside = t < n
        tc = np.minimum(t, n - 1)  # safe index; values past the data are masked below
        target_dates = dates[origins] + pd.Timedelta(days=h)
        lv = levels[origins]
        same_wd = y[t - 7]
        wd_mean4 = (y[t - 7] + y[t - 14] + y[t - 21] + y[t - 28]) / 4
        actual = np.where(inside, y[tc], np.nan)
        frames.append(
            pd.DataFrame(
                {
                    "origin": dates[origins],
                    "target": target_dates,
                    "h": h,
                    "dow": target_dates.day_of_week,
                    "month": target_dates.month,
                    "holiday": np.where(inside, day["holiday"].to_numpy()[tc], 0),
                    "workingday": np.where(
                        inside,
                        day["workingday"].to_numpy()[tc],
                        (target_dates.day_of_week < 5).astype(int),
                    ),
                    "last_ratio": y[origins] / lv,
                    "mean7_ratio": mean7[origins] / lv,
                    "same_wd_ratio": same_wd / lv,
                    "wd_mean4_ratio": wd_mean4 / lv,
                    **{
                        c: np.where(inside, day[c].to_numpy(dtype=float)[tc], np.nan)
                        for c in WEATHER
                    },
                    "level": lv,
                    "seasonal_naive": same_wd,
                    "weekday_mean4": wd_mean4,
                    "y": actual,
                    "ratio": actual / lv,
                }
            )
        )
    return pd.concat(frames, ignore_index=True).sort_values(["origin", "h"], ignore_index=True)
