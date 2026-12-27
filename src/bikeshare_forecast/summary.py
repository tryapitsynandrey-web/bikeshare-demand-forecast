"""Schema of the run artefact (artefacts/summary.json) that the report and README read."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Manifest(Frozen):
    dataset_url: str
    dataset_sha256: str
    first_cutoff: str
    last_cutoff: str
    folds: int
    forecast_days: int
    quantiles: list[float]
    model_params: dict[str, float | int]
    conformal_warmup: int
    disrupted_min_missing_hours: int


class Audit(Frozen):
    days: int
    first_day: str
    last_day: str
    days_matching_hourly_sum: int
    days_with_missing_hours: int
    missing_hours: int
    disrupted_days: dict[str, int]
    rentals_by_year: dict[str, int]
    growth_2012_vs_2011: float
    season_codes_by_month: dict[str, list[int]]


class Method(Frozen):
    key: str
    name: str
    headline: bool
    mae: float
    mase: float
    bias: float
    mae_excl_disrupted: float


class Horizon(Frozen):
    h: int
    weekday: str
    mae_naive: float
    mae_weekday_mean4: float
    mae_model: float
    mase_model: float
    coverage_raw: float | None
    coverage_conformal: float | None
    conformal_n: int


class Intervals(Frozen):
    nominal: float
    coverage_raw_all: float
    coverage_raw_same_folds: float
    coverage_conformal: float
    conformal_n: int
    width_raw: float
    width_conformal: float
    crossed_rows: int
    rows: int


class Pinball(Frozen):
    tau: float
    model: float


class Cost(Frozen):
    ratio: int
    tau: float
    quantile_plan: float
    median_plan: float
    naive_plan: float
    saving_vs_median: float
    saving_vs_naive: float


class PlanDay(Frozen):
    date: str
    weekday: str
    p10: float
    p50: float
    plan: float
    p90: float
    naive: float
    actual: int


class FanPoint(Frozen):
    date: str
    actual: int
    p10: float
    p50: float
    p90: float


class Summary(Frozen):
    manifest: Manifest
    audit: Audit
    methods: list[Method]
    horizons: list[Horizon]
    intervals: Intervals
    pinball: list[Pinball]
    costs: list[Cost]
    costs_excl_disrupted: list[Cost]
    headline_ratio: int
    latest_week: list[PlanDay]
    fan: list[FanPoint]

    def method(self, key: str) -> Method:
        return next(m for m in self.methods if m.key == key)

    def cost(self, ratio: int) -> Cost:
        return next(c for c in self.costs if c.ratio == ratio)
