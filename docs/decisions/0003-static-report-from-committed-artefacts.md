# 0003: Static report rendered from committed artefacts; pandas, not Polars

**Context.** The other portfolio repositories publish a GitHub Pages report. Re-running a model on the CI runner gives slightly different numbers from the run behind the README (different CPU and BLAS), so a page rebuilt in CI would disagree with the README.

**Decision.** `bikeshare-forecast run` writes `artefacts/summary.json` and `artefacts/forecasts.csv`, which are committed. `bikeshare-forecast report` renders `site/` and the README results block from the summary only, and the Pages workflow runs nothing else. Charts are inline SVG built in Python, so the page needs no JavaScript or chart library.

The data has 731 daily rows. pandas is what scikit-learn takes and covers the hourly reconciliation in memory, so this project uses pandas instead of the Polars and DuckDB stack of the other repositories.

**Consequences.** Changing the model means re-running `make run` and committing the new artefacts; `tests/test_report.py` fails if the README block no longer matches the summary.
