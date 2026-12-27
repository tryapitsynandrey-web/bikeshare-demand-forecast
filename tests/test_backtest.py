from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from conftest import make_day

from bikeshare_forecast import backtest, features
from bikeshare_forecast.models import QuantileModel


def test_cutoffs_are_saturdays_with_a_full_week_after_them(weekly_day: pd.DataFrame) -> None:
    folds = backtest.cutoffs(weekly_day, "2011-02-01")
    assert folds, "expected at least one fold"
    assert all(c.day_of_week == backtest.SATURDAY for c in folds)
    assert folds[-1] + pd.Timedelta(days=7) <= weekly_day.index.max()
    assert folds[-1] + pd.Timedelta(days=14) > weekly_day.index.max()


def test_mase_scale_uses_training_days_only(weekly_day: pd.DataFrame) -> None:
    cutoff = pd.Timestamp("2011-03-05")
    changed = weekly_day.copy()
    changed.loc[changed.index > cutoff, "cnt"] = 0
    assert backtest.seasonal_scale(weekly_day, cutoff) == backtest.seasonal_scale(changed, cutoff)


def test_quantile_model_covers_a_known_distribution() -> None:
    rng = np.random.default_rng(0)
    n = 4000
    train = pd.DataFrame({"x": rng.uniform(0, 1, n)})
    train["ratio"] = 1 + train["x"] + rng.normal(0, 0.1, n)
    train["level"] = 1.0
    test = train.sample(1000, random_state=1).copy()
    test["ratio"] = 1 + test["x"] + rng.normal(0, 0.1, len(test))
    pred, crossed = QuantileModel(["x"], (0.1, 0.5, 0.9)).fit(train.drop(test.index)).predict(test)
    inside = ((test["ratio"] >= pred["q10"]) & (test["ratio"] <= pred["q90"])).mean()
    assert 0.74 <= inside <= 0.86  # nominal 0.80 for Gaussian noise
    assert (pred["q10"] <= pred["q50"]).all() and (pred["q50"] <= pred["q90"]).all()
    assert crossed >= 0


def fake_forecasts(n_folds: int, rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    for k in range(n_folds):
        for h in features.HORIZONS:
            y = float(rng.normal(1000, 100))
            rows.append(
                {
                    "cutoff": pd.Timestamp("2012-01-07") + pd.Timedelta(weeks=k),
                    "h": h,
                    "y": y,
                    "q10": 950.0,
                    "q90": 1050.0,
                }  # fmt: skip
            )
    return pd.DataFrame(rows)


def test_conformal_waits_for_enough_past_folds() -> None:
    out = backtest.add_conformal(fake_forecasts(15, np.random.default_rng(1)))
    first = out[out["cutoff"] < out["cutoff"].min() + pd.Timedelta(weeks=backtest.CONFORMAL_WARMUP)]
    assert first["conformal_lo"].isna().all()
    assert out["conformal_lo"].notna().sum() == (15 - backtest.CONFORMAL_WARMUP) * 7


def test_conformal_offsets_never_use_the_future() -> None:
    base = fake_forecasts(20, np.random.default_rng(2))
    changed = base.copy()
    late = changed["cutoff"] >= changed["cutoff"].min() + pd.Timedelta(weeks=15)
    changed.loc[late, "y"] = 99_999.0
    a, b = backtest.add_conformal(base), backtest.add_conformal(changed)
    early = ~late.to_numpy()
    pd.testing.assert_series_equal(
        a.loc[early, "conformal_hi"].reset_index(drop=True),
        b.loc[early, "conformal_hi"].reset_index(drop=True),
    )
    # the fold right after the change does see it
    assert (b.loc[late, "conformal_hi"].iloc[-7:] > a.loc[late, "conformal_hi"].iloc[-7:]).all()


def test_conformal_widens_intervals_that_were_too_narrow() -> None:
    out = backtest.add_conformal(fake_forecasts(40, np.random.default_rng(3)))
    done = out[out["conformal_lo"].notna()]
    raw = ((done["y"] >= done["q10"]) & (done["y"] <= done["q90"])).mean()
    cal = ((done["y"] >= done["conformal_lo"]) & (done["y"] <= done["conformal_hi"])).mean()
    assert raw < 0.5 < 0.7 < cal


def test_pinball_loss_matches_a_hand_example() -> None:
    # under-forecast by 10 at tau 0.9 costs 9; over-forecast by 10 costs 1
    assert backtest.pinball([110, 90], [100, 100], 0.9) == pytest.approx((9 + 1) / 2)


def test_backtest_trains_only_on_targets_seen_by_the_cutoff(weekly_day: pd.DataFrame) -> None:
    rows = features.build(weekly_day)
    folds = backtest.cutoffs(weekly_day, "2011-03-01")[:2]
    changed = weekly_day.copy()
    changed.loc[changed.index > folds[0], "cnt"] = 1
    a = backtest.run(weekly_day, rows, folds[:1], features.feature_columns(), (0.5,))
    b = backtest.run(
        changed, features.build(changed), folds[:1], features.feature_columns(), (0.5,)
    )
    pd.testing.assert_series_equal(a.forecasts["q50"], b.forecasts["q50"])
    assert (a.forecasts["y"] != b.forecasts["y"]).all()  # the targets themselves did change


def test_two_runs_give_identical_forecasts(weekly_day: pd.DataFrame) -> None:
    rows = features.build(make_day(weekly_day["cnt"].to_numpy()))
    folds = backtest.cutoffs(weekly_day, "2011-03-01")[:2]
    a = backtest.run(weekly_day, rows, folds, features.feature_columns(), (0.1, 0.5, 0.9))
    b = backtest.run(weekly_day, rows, folds, features.feature_columns(), (0.1, 0.5, 0.9))
    pd.testing.assert_frame_equal(a.forecasts, b.forecasts)


def test_conformal_offset_takes_the_exact_rank() -> None:
    # ten scores 1..10 at 80%: k = ceil(11 * 0.8) = 9, so the 9th smallest
    assert backtest.conformal_offset(np.arange(1.0, 11.0), 0.8) == 9.0
    # 24 scores: k = ceil(25 * 0.8) = 20, despite 25 * 0.8 not being exact in floating point
    assert backtest.conformal_offset(np.arange(1.0, 25.0), 0.8) == 20.0
    assert backtest.conformal_offset(np.arange(1.0, 4.0), 0.8) == 3.0  # capped at the largest
