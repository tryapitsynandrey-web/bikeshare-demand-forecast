"""Run the full backtest and write artefacts/summary.json and artefacts/forecasts.csv."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from bikeshare_forecast import backtest, data, decide, features
from bikeshare_forecast.models import INTERVAL, PARAMS, QUANTILES, qkey
from bikeshare_forecast.summary import (
    Audit,
    Cost,
    FanPoint,
    Horizon,
    Intervals,
    Manifest,
    Method,
    Pinball,
    PlanDay,
    Summary,
)

FIRST_CUTOFF = "2011-12-31"  # one full year of history before the first plan
DISRUPTED_MIN_MISSING = 6  # hours absent from hour.csv that mark a disrupted day
FAN_WEEKS = 12
DAYS = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")


def r(x: float, digits: int = 1) -> float:
    return round(float(x), digits)


def audit(day: pd.DataFrame, rec: data.Reconciliation) -> Audit:
    idx = pd.DatetimeIndex(day.index)
    cnt = day["cnt"].to_numpy(dtype=int)
    season = day["season"].to_numpy(dtype=int)
    by_year = {int(y): int(cnt[idx.year == y].sum()) for y in sorted(set(idx.year))}
    seasons = {int(m): sorted({int(s) for s in season[idx.month == m]}) for m in range(1, 13)}
    return Audit(
        days=rec.days,
        first_day=f"{idx.min():%Y-%m-%d}",
        last_day=f"{idx.max():%Y-%m-%d}",
        days_matching_hourly_sum=rec.days_matching,
        days_with_missing_hours=rec.days_with_missing_hours,
        missing_hours=rec.missing_hours,
        disrupted_days={d: n for d, n in rec.missing_by_day.items() if n >= DISRUPTED_MIN_MISSING},
        rentals_by_year={str(y): v for y, v in by_year.items()},
        growth_2012_vs_2011=r(by_year[2012] / by_year[2011] - 1, 3),
        season_codes_by_month={str(m): v for m, v in seasons.items()},
    )


def method(f: pd.DataFrame, key: str, name: str, column: str, headline: bool) -> Method:
    err = f[column] - f["y"]
    keep = ~f["disrupted"]
    return Method(
        key=key,
        name=name,
        headline=headline,
        mae=r(err.abs().mean()),
        mase=r((err.abs() / f["scale"]).mean(), 3),
        bias=r(err.mean()),
        mae_excl_disrupted=r(err[keep].abs().mean()),
    )


def costs(f: pd.DataFrame) -> list[Cost]:
    out: list[Cost] = []
    for ratio in decide.RATIOS:
        q = decide.cost(f["y"], f[qkey(decide.tau(ratio))], ratio)
        med = decide.cost(f["y"], f[qkey(0.5)], ratio)
        naive = decide.cost(f["y"], f["seasonal_naive"], ratio)
        out.append(
            Cost(
                ratio=ratio,
                tau=r(decide.tau(ratio), 3),
                quantile_plan=r(q, 0),
                median_plan=r(med, 0),
                naive_plan=r(naive, 0),
                saving_vs_median=r(1 - q / med, 3),
                saving_vs_naive=r(1 - q / naive, 3),
            )
        )
    return out


def covered(f: pd.DataFrame, lo: str, hi: str) -> pd.Series:
    return (f["y"] >= f[lo]) & (f["y"] <= f[hi])


def horizons(f: pd.DataFrame) -> list[Horizon]:
    out: list[Horizon] = []
    for h, g in f.groupby("h"):
        conf = g[g["conformal_lo"].notna()]
        out.append(
            Horizon(
                h=int(h),  # pyright: ignore[reportArgumentType]
                weekday=DAYS[int(g["target"].iloc[0].day_of_week)],
                mae_naive=r((g["seasonal_naive"] - g["y"]).abs().mean()),
                mae_weekday_mean4=r((g["weekday_mean4"] - g["y"]).abs().mean()),
                mae_model=r((g["q50"] - g["y"]).abs().mean()),
                mase_model=r(((g["q50"] - g["y"]).abs() / g["scale"]).mean(), 3),
                coverage_raw=r(covered(conf, "q10", "q90").mean(), 3) if len(conf) else None,
                coverage_conformal=(
                    r(covered(conf, "conformal_lo", "conformal_hi").mean(), 3)
                    if len(conf)
                    else None
                ),
                conformal_n=len(conf),
            )
        )
    return out


def intervals(f: pd.DataFrame, crossed: int) -> Intervals:
    conf = f[f["conformal_lo"].notna()]
    return Intervals(
        nominal=r(INTERVAL[1] - INTERVAL[0], 2),
        coverage_raw_all=r(covered(f, "q10", "q90").mean(), 3),
        coverage_raw_same_folds=r(covered(conf, "q10", "q90").mean(), 3),
        coverage_conformal=r(covered(conf, "conformal_lo", "conformal_hi").mean(), 3),
        conformal_n=len(conf),
        width_raw=r((conf["q90"] - conf["q10"]).mean(), 0),
        width_conformal=r((conf["conformal_hi"] - conf["conformal_lo"]).mean(), 0),
        crossed_rows=crossed,
        rows=len(f),
    )


def latest_week(f: pd.DataFrame, ratio: int) -> list[PlanDay]:
    last = pd.Timestamp(f["cutoff"].max())
    week = f.loc[f["cutoff"] == last].sort_values("h")
    plan = qkey(decide.tau(ratio))
    return [
        PlanDay(
            date=f"{t:%Y-%m-%d}",
            weekday=DAYS[pd.Timestamp(t).day_of_week],
            p10=r(a, 0),
            p50=r(b, 0),
            plan=r(p, 0),
            p90=r(c, 0),
            naive=r(n, 0),
            actual=int(y),
        )
        for t, a, b, p, c, n, y in zip(
            week["target"],
            week["q10"],
            week["q50"],
            week[plan],
            week["q90"],
            week["seasonal_naive"],
            week["y"],
            strict=True,
        )
    ]


def fan(f: pd.DataFrame, weeks: int = FAN_WEEKS) -> list[FanPoint]:
    last = sorted(f["cutoff"].unique())[-weeks:]
    sub = f[f["cutoff"].isin(last)].sort_values("target")
    return [
        FanPoint(date=f"{t:%Y-%m-%d}", actual=int(y), p10=r(a, 0), p50=r(b, 0), p90=r(c, 0))
        for t, y, a, b, c in zip(
            sub["target"], sub["y"], sub["q10"], sub["q50"], sub["q90"], strict=True
        )
    ]


def run(archive: Path) -> tuple[Summary, pd.DataFrame]:
    day = data.load_day(archive)
    rec = data.reconcile(day, data.load_hour(archive))
    disrupted = {
        pd.Timestamp(d) for d, n in rec.missing_by_day.items() if n >= DISRUPTED_MIN_MISSING
    }
    folds = backtest.cutoffs(day, FIRST_CUTOFF)
    rows = features.build(day, "median")

    main = backtest.run(day, rows, folds, features.feature_columns(), QUANTILES)
    f = backtest.add_conformal(main.forecasts)
    f["disrupted"] = f["target"].isin(disrupted)
    weather = backtest.run(day, rows, folds, features.feature_columns(weather=True), (0.5,))
    mean_level = backtest.run(
        day, features.build(day, "mean"), folds, features.feature_columns(), (0.5,)
    )
    f = f.merge(
        weather.forecasts[["cutoff", "h", "q50"]].rename(columns={"q50": "q50_weather"}),
        on=["cutoff", "h"],
    ).merge(
        mean_level.forecasts[["cutoff", "h", "q50"]].rename(columns={"q50": "q50_mean_level"}),
        on=["cutoff", "h"],
    )

    y = f["y"]
    summary = Summary(
        manifest=Manifest(
            dataset_url=data.URL,
            dataset_sha256=data.SHA256,
            first_cutoff=f"{folds[0]:%Y-%m-%d}",
            last_cutoff=f"{folds[-1]:%Y-%m-%d}",
            folds=len(folds),
            forecast_days=len(f),
            quantiles=[r(q, 4) for q in QUANTILES],
            model_params=PARAMS,
            conformal_warmup=backtest.CONFORMAL_WARMUP,
            disrupted_min_missing_hours=DISRUPTED_MIN_MISSING,
        ),
        audit=audit(day, rec),
        methods=[
            method(f, "naive", "Seasonal naive (same weekday last week)", "seasonal_naive", False),
            method(
                f, "weekday_mean4", "Mean of the same weekday, last 4 weeks", "weekday_mean4", False
            ),
            method(f, "model", "Gradient boosting, median (P50)", "q50", True),
            method(
                f,
                "model_mean_level",
                "P50 model alone, level = 28-day mean",
                "q50_mean_level",
                False,
            ),
            method(
                f, "weather", "Hindsight: P50 model alone + observed weather", "q50_weather", False
            ),
        ],
        horizons=horizons(f),
        intervals=intervals(f, main.crossed_rows),
        pinball=[
            Pinball(tau=r(t, 3), model=r(backtest.pinball(y, f[qkey(t)], t))) for t in QUANTILES
        ],
        costs=costs(f),
        costs_excl_disrupted=costs(f[~f["disrupted"]]),
        headline_ratio=decide.HEADLINE_RATIO,
        latest_week=latest_week(f, decide.HEADLINE_RATIO),
        fan=fan(f),
    )
    return summary, f


def write(summary: Summary, forecasts: pd.DataFrame, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(summary.model_dump_json(indent=2) + "\n", encoding="utf-8")
    cols = ["cutoff", "target", "h", "y", "seasonal_naive", "weekday_mean4"]
    cols += [qkey(q) for q in QUANTILES] + ["conformal_lo", "conformal_hi", "q50_weather"]
    table = forecasts[cols].copy()
    for c in cols[3:]:
        table[c] = np.round(table[c].astype(float), 0)
    table.to_csv(out / "forecasts.csv", index=False, date_format="%Y-%m-%d", float_format="%.0f")
