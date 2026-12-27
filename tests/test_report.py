from __future__ import annotations

from pathlib import Path

import pytest

from bikeshare_forecast.report import build, charts
from bikeshare_forecast.summary import Summary

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def summary() -> Summary:
    return build.load(ROOT / "artefacts" / "summary.json")


def test_readme_results_block_matches_the_committed_artefact(summary: Summary) -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    block = readme.split(build.START, 1)[1].split(build.END, 1)[0].strip()
    assert block == build.results_markdown(summary), "run `make report` to refresh README"


def test_site_renders_numbers_from_the_artefact(summary: Summary, tmp_path: Path) -> None:
    html = build.render_site(summary, tmp_path).read_text(encoding="utf-8")
    assert "{{" not in html and "{%" not in html
    assert f"{summary.method('model').mae:,.0f}" in html
    assert summary.manifest.last_cutoff in html
    assert (tmp_path / "site.css").exists()


def test_facts_follow_the_artefact_not_fixed_text(summary: Summary) -> None:
    horizons = [h.model_copy(update={"mae_model": 10**6}) for h in summary.horizons]
    worse = summary.model_copy(update={"horizons": horizons})
    assert "beats both baselines on 0 of 7" in build.facts(worse)["accuracy"]
    assert (
        "override by hand"
        not in build.facts(
            summary.model_copy(
                update={
                    "latest_week": [
                        d.model_copy(update={"actual": d.p50}) for d in summary.latest_week
                    ]
                }
            )
        )["latest"]
    )


def test_update_readme_needs_the_markers(summary: Summary, tmp_path: Path) -> None:
    readme = tmp_path / "README.md"
    readme.write_text("# no markers\n", encoding="utf-8")
    with pytest.raises(ValueError, match="results:start"):
        build.update_readme(readme, summary)


def test_update_readme_is_idempotent(summary: Summary, tmp_path: Path) -> None:
    readme = tmp_path / "README.md"
    readme.write_text(f"intro\n{build.START}\nold\n{build.END}\noutro\n", encoding="utf-8")
    build.update_readme(readme, summary)
    once = readme.read_text(encoding="utf-8")
    build.update_readme(readme, summary)
    assert readme.read_text(encoding="utf-8") == once
    assert once.startswith("intro\n") and once.endswith("outro\n")


@pytest.mark.parametrize(
    ("value", "top"), [(0.0, 1.0), (7.0, 10.0), (1234.0, 2000.0), (9001.0, 10000.0)]
)
def test_nice_max_is_at_least_the_value(value: float, top: float) -> None:
    assert charts.nice_max(value) == top


def test_axis_labels_share_one_style() -> None:
    labels = [t.label for t in charts.y_axis(10_000, 200)]
    assert labels == ["0k", "2.5k", "5k", "7.5k", "10k"]
