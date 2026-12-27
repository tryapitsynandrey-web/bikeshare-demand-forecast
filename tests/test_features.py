from __future__ import annotations

import numpy as np
import pandas as pd
from conftest import make_day
from hypothesis import given, settings
from hypothesis import strategies as st

from bikeshare_forecast import features

KNOWN_AT_ORIGIN = features.CALENDAR + features.LAGS + ["level", "seasonal_naive", "weekday_mean4"]


@settings(max_examples=60, deadline=None)
@given(
    values=st.lists(st.integers(0, 9000), min_size=40, max_size=90),
    data=st.data(),
)
def test_features_ignore_everything_after_the_origin(
    values: list[int], data: st.DataObject
) -> None:
    day = make_day(values)
    origin_i = data.draw(st.integers(features.HISTORY_DAYS - 1, len(values) - 2))
    origin = day.index[origin_i]
    future = data.draw(st.lists(st.integers(0, 9000), min_size=len(values) - origin_i - 1,
                                max_size=len(values) - origin_i - 1))  # fmt: skip
    changed = day.copy()
    changed.iloc[origin_i + 1 :, changed.columns.get_loc("cnt")] = future
    changed.iloc[origin_i + 1 :, changed.columns.get_loc("temp")] = 0.99

    def at_origin(frame: pd.DataFrame) -> pd.DataFrame:
        rows = features.build(frame)
        return rows.loc[rows["origin"] == origin, KNOWN_AT_ORIGIN].reset_index(drop=True)

    pd.testing.assert_frame_equal(at_origin(day), at_origin(changed))


def test_baselines_match_a_hand_computed_fixture() -> None:
    values = np.arange(1, 36) * 10  # day i has 10 * (i + 1) rentals
    rows = features.build(make_day(values))
    first = rows[rows["origin"] == rows["origin"].min()].set_index("h")
    # origin is day index 27 (value 280); h=1 targets index 28
    assert first.loc[1, "seasonal_naive"] == 220  # index 21
    assert first.loc[1, "weekday_mean4"] == (220 + 150 + 80 + 10) / 4  # 21, 14, 7, 0
    assert first.loc[1, "level"] == np.median(values[:28])
    assert first.loc[1, "y"] == 290
    assert first.loc[7, "seasonal_naive"] == 280  # index 27, the origin itself


def test_level_is_frozen_at_the_origin_for_all_seven_days() -> None:
    rows = features.build(make_day(np.arange(1, 60) * 10))
    per_origin = rows.groupby("origin")["level"].nunique()
    assert (per_origin == 1).all()


def test_targets_past_the_data_are_missing_not_zero() -> None:
    rows = features.build(make_day(np.full(30, 500)))
    last = rows[rows["origin"] == rows["origin"].max()]
    assert last["y"].isna().all()
    assert last["seasonal_naive"].notna().all()
