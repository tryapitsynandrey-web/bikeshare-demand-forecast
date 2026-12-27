from __future__ import annotations

import io
import zipfile
from pathlib import Path

import pandas as pd
import pytest
from conftest import make_day

from bikeshare_forecast import data


def write_zip(path: Path, day: pd.DataFrame) -> Path:
    frame = day.reset_index()
    frame.insert(0, "instant", range(1, len(frame) + 1))
    frame["yr"] = frame["dteday"].dt.year - 2011
    frame["mnth"] = frame["dteday"].dt.month
    buf = io.StringIO()
    frame.to_csv(buf, index=False, date_format="%Y-%m-%d")
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("day.csv", buf.getvalue())
    return path


def test_fetch_rejects_a_download_with_the_wrong_checksum(tmp_path: Path) -> None:
    bogus = write_zip(tmp_path / "bogus.zip", make_day([100] * 10))
    cache = tmp_path / "cache"
    with pytest.raises(data.DataError, match="sha256"):
        data.fetch(cache, url=bogus.as_uri())
    assert list(cache.iterdir()) == []  # nothing half-written is left behind


def test_fetch_refuses_a_cached_file_that_was_changed(tmp_path: Path) -> None:
    (tmp_path / data.ZIP_NAME).write_bytes(b"not the dataset")
    with pytest.raises(data.DataError, match="unexpected sha256"):
        data.fetch(tmp_path)


def test_load_day_accepts_a_valid_file(tmp_path: Path) -> None:
    day = data.load_day(write_zip(tmp_path / "ok.zip", make_day([100, 200, 300])))
    assert day["cnt"].tolist() == [100, 200, 300]


def test_load_day_rejects_parts_that_do_not_add_up(tmp_path: Path) -> None:
    day = make_day([100, 200, 300])
    day.loc[day.index[1], "casual"] = 999
    with pytest.raises(data.DataError, match=r"casual \+ registered"):
        data.load_day(write_zip(tmp_path / "bad.zip", day))


def test_load_day_rejects_a_weekday_code_that_disagrees_with_the_date(tmp_path: Path) -> None:
    day = make_day([100, 200, 300])
    day.loc[day.index[0], "weekday"] = (day["weekday"].iloc[0] + 1) % 7
    with pytest.raises(data.DataError, match="weekday"):
        data.load_day(write_zip(tmp_path / "bad.zip", day))


def test_load_day_rejects_a_gap_in_the_dates(tmp_path: Path) -> None:
    day = make_day([100, 200, 300, 400]).drop(index=pd.Timestamp("2011-01-02"))
    with pytest.raises(data.DataError, match="missing or duplicate dates"):
        data.load_day(write_zip(tmp_path / "gap.zip", day))


def hours(day: pd.DataFrame, skip: set[tuple[str, int]]) -> pd.DataFrame:
    """Spread each daily total over 24 hours, leaving out the (date, hour) pairs in skip."""
    rows = []
    for d, total in day["cnt"].items():
        kept = [h for h in range(24) if (f"{d:%Y-%m-%d}", h) not in skip]
        share, extra = divmod(int(total), len(kept))
        rows += [
            {"dteday": d, "hr": h, "cnt": share + (1 if i < extra else 0)}
            for i, h in enumerate(kept)
        ]
    return pd.DataFrame(rows)


def test_reconcile_counts_missing_hours_without_filling_them() -> None:
    day = make_day([240, 480])
    rec = data.reconcile(day, hours(day, {("2011-01-02", 3), ("2011-01-02", 4)}))
    assert rec.days_matching == 2
    assert rec.missing_hours == 2
    assert rec.missing_by_day == {"2011-01-02": 2}


def test_reconcile_fails_when_a_day_differs_from_its_hours() -> None:
    day = make_day([240, 480])
    hourly = hours(day, set())
    hourly.loc[0, "cnt"] += 1
    with pytest.raises(data.DataError, match="differ from their hourly sum"):
        data.reconcile(day, hourly)
