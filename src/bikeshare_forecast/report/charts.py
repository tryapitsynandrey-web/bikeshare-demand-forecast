"""Small server-side SVG charts: the page needs no JavaScript or chart library."""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil, floor, log10

from bikeshare_forecast.summary import Cost, FanPoint, Horizon

# CSS classes for the series; site.css maps them to Okabe-Ito blue and vermillion and a
# neutral slate, with lighter variants in dark mode. Every series is also named in a
# legend and repeated in a table, so colour is never the only cue.
BLUE, VERMILLION, SLATE = "s1", "s2", "s3"


@dataclass(frozen=True)
class Tick:
    pos: float
    label: str


@dataclass(frozen=True)
class Bar:
    x: float
    y: float
    w: float
    h: float
    series: str
    tip: str


@dataclass(frozen=True)
class Chart:
    width: int
    height: int
    x_ticks: list[Tick]
    y_ticks: list[Tick]
    bars: list[Bar]
    paths: dict[str, str]
    title: str
    desc: str


def nice_max(value: float) -> float:
    if value <= 0:
        return 1.0
    step = 10 ** floor(log10(value))
    for m in (1, 2, 2.5, 5, 10):
        if value <= m * step:
            return m * step
    return 10 * step


def fmt(v: float, top: float) -> str:
    """Thousands as "k" when the axis reaches 10,000, so all ticks share one style."""
    if v == 0 or top < 10_000:
        return f"{v:,.0f}"
    return f"{v / 1e6:g}M" if top >= 1e6 else f"{v / 1000:g}k"


def y_axis(top: float, height: float, n: int = 4) -> list[Tick]:
    return [Tick(height - height * i / n, fmt(top * i / n, top)) for i in range(n + 1)]


def grouped_bars(
    groups: list[str], series: list[tuple[str, str, list[float]]], height: int = 220
) -> tuple[list[Bar], list[Tick], list[Tick], int]:
    width = 640
    top = nice_max(max(v for _, _, vals in series for v in vals))
    slot = width / len(groups)
    bar_w = slot * 0.72 / len(series)
    bars: list[Bar] = []
    for gi, group in enumerate(groups):
        for si, (name, css_class, vals) in enumerate(series):
            h = vals[gi] / top * height
            x = gi * slot + slot * 0.14 + si * bar_w
            bars.append(
                Bar(
                    round(x, 1),
                    round(height - h, 1),
                    round(bar_w - 2, 1),
                    round(h, 1),
                    css_class,
                    f"{group} · {name}: {vals[gi]:,.0f}",
                )
            )
    x_ticks = [Tick(round(gi * slot + slot / 2, 1), g) for gi, g in enumerate(groups)]
    return bars, x_ticks, y_axis(top, height), width


def horizon_chart(rows: list[Horizon]) -> Chart:
    groups = [f"{r.weekday} (h{r.h})" for r in rows]
    bars, xt, yt, w = grouped_bars(
        groups,
        [
            ("Seasonal naive", SLATE, [r.mae_naive for r in rows]),
            ("4-week weekday mean", VERMILLION, [r.mae_weekday_mean4 for r in rows]),
            ("Model P50", BLUE, [r.mae_model for r in rows]),
        ],
    )
    return Chart(
        w,
        220,
        xt,
        yt,
        bars,
        {},
        "Mean absolute error by forecast day",
        "Bars per forecast day for three methods; lower is better.",
    )


def cost_chart(costs: list[Cost]) -> Chart:
    bars, xt, yt, w = grouped_bars(
        [f"{c.ratio}:1" for c in costs],
        [
            ("Seasonal-naive plan", SLATE, [c.naive_plan for c in costs]),
            ("Median plan", VERMILLION, [c.median_plan for c in costs]),
            ("Quantile plan", BLUE, [c.quantile_plan for c in costs]),
        ],
    )
    return Chart(
        w,
        220,
        xt,
        yt,
        bars,
        {},
        "Simulated cost of three plans by cost ratio",
        "Total backtest cost of each plan, cost ratios 1:1 to 5:1.",
    )


def fan_chart(points: list[FanPoint], width: int = 640, height: int = 240) -> Chart:
    top = nice_max(max(max(p.p90, p.actual) for p in points))
    step = width / max(1, len(points) - 1)

    def xy(i: int, v: float) -> str:
        return f"{i * step:.1f},{height - v / top * height:.1f}"

    upper = [xy(i, p.p90) for i, p in enumerate(points)]
    lower = [xy(i, p.p10) for i, p in reversed(list(enumerate(points)))]
    paths = {
        "band": "M" + " L".join(upper + lower) + " Z",
        "median": "M" + " L".join(xy(i, p.p50) for i, p in enumerate(points)),
        "actual": "M" + " L".join(xy(i, p.actual) for i, p in enumerate(points)),
    }
    x_ticks = [
        Tick(round(i * step, 1), points[i].date[5:])
        for i in range(0, len(points), max(1, ceil(len(points) / 6)))
    ]
    return Chart(
        width,
        height,
        x_ticks,
        y_axis(top, height),
        [],
        paths,
        "Daily rentals and the P10-P90 forecast band, last 12 weekly plans",
        "Shaded band is the 10th to 90th percentile forecast made each Saturday; "
        "the blue line is the median forecast, the orange line is actual rentals.",
    )
