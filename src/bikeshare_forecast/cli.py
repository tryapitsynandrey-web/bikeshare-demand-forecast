"""Command line: fetch the data, run the backtest, build the report."""

from __future__ import annotations

from pathlib import Path

import typer

from bikeshare_forecast import data, pipeline
from bikeshare_forecast.report import build

app = typer.Typer(add_completion=False, no_args_is_help=True)

ARTEFACTS = Path("artefacts")
SITE = Path("site")
README = Path("README.md")


@app.command()
def fetch() -> None:
    """Download the dataset once and check its sha256."""
    typer.echo(f"dataset: {data.fetch()}")


@app.command()
def run() -> None:
    """Backtest every weekly plan and write artefacts/summary.json and forecasts.csv."""
    try:
        summary, forecasts = pipeline.run(data.fetch())
    except data.DataError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(1) from exc
    pipeline.write(summary, forecasts, ARTEFACTS)
    model = summary.method("model")
    typer.echo(
        f"{summary.manifest.folds} folds, model MAE {model.mae:,.0f}, MASE {model.mase:.3f}; "
        f"wrote {ARTEFACTS}/summary.json"
    )


@app.command()
def report() -> None:
    """Render site/index.html and the README results block from the committed artefact."""
    summary = build.load(ARTEFACTS / "summary.json")
    page = build.render_site(summary, SITE)
    build.update_readme(README, summary)
    typer.echo(f"wrote {page} and the results block in {README}")


@app.command()
def demo() -> None:
    """fetch + run + report."""
    fetch()
    run()
    report()
