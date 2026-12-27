from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


def make_day(values: list[float] | np.ndarray, start: str = "2011-01-01") -> pd.DataFrame:
    """A day.csv-shaped frame with the given daily counts and plausible other columns."""
    dates = pd.date_range(start, periods=len(values), freq="D")
    cnt = np.asarray(values, dtype=int)
    return pd.DataFrame(
        {
            "season": (dates.month % 12 // 3 + 1),
            "holiday": 0,
            "weekday": (dates.day_of_week + 1) % 7,
            "workingday": (dates.day_of_week < 5).astype(int),
            "weathersit": 1,
            "temp": 0.5,
            "atemp": 0.5,
            "hum": 0.5,
            "windspeed": 0.2,
            "casual": cnt // 5,
            "registered": cnt - cnt // 5,
            "cnt": cnt,
        },
        index=pd.DatetimeIndex(dates, name="dteday"),
    )


@pytest.fixture
def weekly_day() -> pd.DataFrame:
    """Twenty weeks of a clean weekly pattern with slow growth and noise."""
    rng = np.random.default_rng(7)
    n = 140
    pattern = np.array([1.0, 1.1, 1.1, 1.05, 1.2, 0.8, 0.7])
    trend = np.linspace(3000, 4000, n)
    values = trend * pattern[np.arange(n) % 7] + rng.normal(0, 150, n)
    return make_day(np.maximum(values, 0).round())
