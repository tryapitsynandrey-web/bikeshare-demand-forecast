"""Render the static report and the README results block from artefacts/summary.json."""

from __future__ import annotations

import shutil
from importlib.resources import files
from pathlib import Path

from jinja2 import Environment, PackageLoader, StrictUndefined, select_autoescape

from bikeshare_forecast.report import charts
from bikeshare_forecast.summary import Summary

REPO = "https://github.com/tryapitsynandrey-web/bikeshare-demand-forecast"
START, END = "<!-- results:start -->", "<!-- results:end -->"


def load(path: Path) -> Summary:
    return Summary.model_validate_json(path.read_text(encoding="utf-8"))


def pct(x: float | None, digits: int = 0) -> str:
    return "n/a" if x is None else f"{x * 100:.{digits}f}%"


def num(x: float) -> str:
    return f"{x:,.0f}"


def facts(s: Summary) -> dict[str, str]:
    """Sentences used on the page and in the README, built only from the artefact."""
    model, naive, wm4 = s.method("model"), s.method("naive"), s.method("weekday_mean4")
    best = min(naive, wm4, key=lambda m: m.mae)
    head = s.cost(s.headline_ratio)
    iv = s.intervals
    beats = sum(h.mae_model < min(h.mae_naive, h.mae_weekday_mean4) for h in s.horizons)
    week = s.latest_week
    below = sum(d.actual < d.p10 for d in week)
    short = sum(d.actual > d.plan for d in week)
    return {
        "latest": (
            f"Actual rentals fell below P10 on {below} of {len(week)} days and above the "
            f"plan on {short}."
            + (
                " Looking back, this week fell far outside the band; the model has seen "
                "only one earlier year of the same dates. Whether an advance holiday "
                "adjustment would help is not tested here."
                if below > len(week) / 2
                else ""
            )
        ),
        "accuracy": (
            f"The median forecast is off by {num(model.mae)} rentals a day on average, "
            f"{pct(1 - model.mae / best.mae)} less than the better baseline "
            f"({best.name.lower()}, {num(best.mae)}). It beats both baselines on "
            f"{beats} of 7 forecast days."
        ),
        "intervals": (
            f"Raw P10-P90 intervals held {pct(iv.coverage_raw_all)} of actual days against "
            f"a nominal {pct(iv.nominal)}. Widening them with residuals from earlier weeks "
            f"gave {pct(iv.coverage_conformal)} on the {iv.conformal_n} days where enough "
            f"history existed (raw intervals: {pct(iv.coverage_raw_same_folds)} on the same "
            f"days), at {num(iv.width_conformal)} rentals wide instead of {num(iv.width_raw)}."
        ),
        "decision": (
            f"If a rental turned away costs {s.headline_ratio} times an idle slot, planning "
            f"at the P{head.tau * 100:.0f} forecast cost {pct(head.saving_vs_median)} less "
            f"than planning at the median and {pct(head.saving_vs_naive)} less than copying "
            f"last week, over the same {s.manifest.forecast_days} backtest days."
        ),
    }


def render_site(s: Summary, out: Path) -> Path:
    env = Environment(
        loader=PackageLoader("bikeshare_forecast.report", "templates"),
        autoescape=select_autoescape(),
        undefined=StrictUndefined,
        trim_blocks=True,
        lstrip_blocks=True,
    )
    env.filters["pct"] = pct
    env.filters["num"] = num
    html = env.get_template("index.html.j2").render(
        s=s,
        facts=facts(s),
        fan=charts.fan_chart(s.fan),
        horizon=charts.horizon_chart(s.horizons),
        cost=charts.cost_chart(s.costs),
        colours={"blue": charts.BLUE, "vermillion": charts.VERMILLION, "slate": charts.SLATE},
        repo=REPO,
    )
    out.mkdir(parents=True, exist_ok=True)
    (out / "index.html").write_text(html, encoding="utf-8")
    css = files("bikeshare_forecast.report") / "templates" / "site.css"
    with css.open("rb") as src, (out / "site.css").open("wb") as dst:
        shutil.copyfileobj(src, dst)
    return out / "index.html"


def results_markdown(s: Summary) -> str:
    f = facts(s)
    rows = [f"| {m.name} | {num(m.mae)} | {m.mase:.3f} | {m.bias:+,.0f} |" for m in s.methods]
    costs = [
        f"| {c.ratio}:1 | P{c.tau * 100:.0f} | {num(c.quantile_plan)} | {num(c.median_plan)} "
        f"| {num(c.naive_plan)} | {pct(c.saving_vs_median)} |"
        for c in s.costs
    ]
    return "\n".join(
        [
            f"{s.manifest.folds} weekly plans, cutoffs {s.manifest.first_cutoff} to "
            f"{s.manifest.last_cutoff}, {s.manifest.forecast_days} forecast days.",
            "",
            "| Method | MAE (rentals/day) | MASE | Bias |",
            "|---|---|---|---|",
            *rows,
            "",
            f["accuracy"],
            "",
            f["intervals"],
            "",
            "| Cost ratio (short : idle) | Plan at | Quantile plan | Median plan "
            "| Seasonal-naive plan | Saving vs median |",
            "|---|---|---|---|---|---|",
            *costs,
            "",
            f["decision"],
            "",
            "Costs are illustrative cost units, not money; the plans are historical "
            "(made on 2012 data). Generated by `make report` from `artefacts/summary.json`.",
        ]
    )


def update_readme(readme: Path, s: Summary) -> None:
    text = readme.read_text(encoding="utf-8")
    if START not in text or END not in text:
        raise ValueError(f"{readme} has no {START} ... {END} block")
    head, rest = text.split(START, 1)
    _, tail = rest.split(END, 1)
    readme.write_text(f"{head}{START}\n{results_markdown(s)}\n{END}{tail}", encoding="utf-8")
