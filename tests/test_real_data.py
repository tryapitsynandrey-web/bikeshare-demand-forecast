"""Facts about the real dataset that the data card and the report rely on."""

from __future__ import annotations

import pandas as pd
import pytest

from bikeshare_forecast import data

pytestmark = pytest.mark.data


@pytest.fixture(scope="module")
def frames() -> tuple[pd.DataFrame, pd.DataFrame]:
    archive = data.fetch()
    return data.load_day(archive), data.load_hour(archive)


def test_shapes_and_reconciliation(frames: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    day, hour = frames
    assert len(day) == 731 and len(hour) == 17_379
    rec = data.reconcile(day, hour)
    assert rec.days_matching == 731
    assert (rec.missing_hours, rec.days_with_missing_hours) == (165, 76)
    assert rec.missing_by_day["2012-10-29"] == 23  # Hurricane Sandy: one hour recorded


def test_season_codes_start_in_winter(frames: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    day, _ = frames
    by_month = day.groupby(pd.DatetimeIndex(day.index).month)["season"].unique()
    assert list(by_month[1]) == [1] and list(by_month[7]) == [3]


def test_weather_columns_are_same_day_observations(
    frames: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    day, hour = frames
    daily_temp = hour.groupby("dteday")["temp"].mean()
    assert (day["temp"] - daily_temp).abs().max() < 0.05
