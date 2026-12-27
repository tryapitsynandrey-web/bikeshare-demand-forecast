"""Download, validate and reconcile the UCI Bike Sharing dataset."""

from __future__ import annotations

import hashlib
import io
import os
import tempfile
import urllib.request
import zipfile
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, model_validator

URL = "https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip"
SHA256 = "b70182d0d0508e9abbb79306ce5c0cec34869000f8220175ac83d11dbe845401"
ZIP_NAME = "bike_sharing_dataset.zip"


class DataError(ValueError):
    """The dataset is missing, corrupt or breaks a contract."""


def cache_dir() -> Path:
    return Path(os.environ.get("BIKESHARE_DATA_DIR", "data/raw"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch(directory: Path | None = None, url: str = URL) -> Path:
    """Return the cached archive, downloading it once; a wrong checksum is never kept."""
    directory = directory or cache_dir()
    target = directory / ZIP_NAME
    if target.exists():
        if sha256(target) != SHA256:
            raise DataError(f"{target} has an unexpected sha256; delete it and fetch again")
        return target
    directory.mkdir(parents=True, exist_ok=True)
    with (
        tempfile.NamedTemporaryFile(dir=directory, delete=False) as tmp,
        urllib.request.urlopen(url, timeout=60) as response,
    ):
        tmp.write(response.read())
    tmp_path = Path(tmp.name)
    if sha256(tmp_path) != SHA256:
        tmp_path.unlink()
        raise DataError(f"download from {url} does not match the pinned sha256")
    tmp_path.replace(target)
    return target


class DayRow(BaseModel):
    """DayRow — one row of day.csv; ranges follow the dataset readme."""

    model_config = ConfigDict(frozen=True)

    dteday: date
    season: int = Field(ge=1, le=4)
    holiday: int = Field(ge=0, le=1)
    weekday: int = Field(ge=0, le=6)
    workingday: int = Field(ge=0, le=1)
    weathersit: int = Field(ge=1, le=4)
    temp: float = Field(ge=0, le=1)
    atemp: float = Field(ge=0, le=1)
    hum: float = Field(ge=0, le=1)
    windspeed: float = Field(ge=0, le=1)
    casual: int = Field(ge=0)
    registered: int = Field(ge=0)
    cnt: int = Field(ge=0)

    @model_validator(mode="after")
    def _parts_add_up(self) -> DayRow:
        if self.casual + self.registered != self.cnt:
            raise ValueError(f"{self.dteday}: casual + registered != cnt")
        if self.dteday.weekday() != (self.weekday - 1) % 7:
            raise ValueError(f"{self.dteday}: weekday code disagrees with the date")
        return self


_DAY_ROWS = TypeAdapter(list[DayRow])


def _read_member(archive: Path, member: str) -> pd.DataFrame:
    try:
        with zipfile.ZipFile(archive) as z:
            raw = z.read(member)
    except (KeyError, zipfile.BadZipFile) as exc:
        raise DataError(f"cannot read {member} from {archive}: {exc}") from exc
    return pd.read_csv(io.BytesIO(raw), parse_dates=["dteday"])


def load_day(archive: Path) -> pd.DataFrame:
    """Daily rentals indexed by date, after the row contract and a gap check."""
    frame = _read_member(archive, "day.csv")
    records = frame.drop(columns=["instant", "yr", "mnth"]).to_dict(orient="records")
    try:
        _DAY_ROWS.validate_python(records)
    except ValueError as exc:
        raise DataError(f"day.csv breaks the row contract: {exc}") from exc
    day = frame.set_index("dteday").sort_index()
    expected = pd.date_range(day.index.min(), day.index.max(), freq="D")
    if not day.index.equals(expected):
        raise DataError("day.csv has missing or duplicate dates")
    return day


def load_hour(archive: Path) -> pd.DataFrame:
    hour = _read_member(archive, "hour.csv")
    if hour.duplicated(["dteday", "hr"]).any():
        raise DataError("hour.csv has duplicate (date, hour) rows")
    if not hour["hr"].between(0, 23).all():
        raise DataError("hour.csv has an hour outside 0-23")
    return hour


@dataclass(frozen=True)
class Reconciliation:
    days: int
    days_matching: int
    days_with_missing_hours: int
    missing_hours: int
    missing_by_day: dict[str, int]


def reconcile(day: pd.DataFrame, hour: pd.DataFrame) -> Reconciliation:
    """Check that each daily total equals the sum of its recorded hours.

    This proves only that the two files agree; hours absent from hour.csv are
    counted, not filled, because nothing says whether rentals happened in them.
    """
    by_day = hour.groupby("dteday").agg(hours=("hr", "size"), cnt=("cnt", "sum"))
    joined = day[["cnt"]].join(by_day.rename(columns={"cnt": "cnt_hourly"}), how="left")
    if joined["hours"].isna().any():
        raise DataError("some days have no hourly rows at all")
    matching = int((joined["cnt"] == joined["cnt_hourly"]).sum())
    if matching != len(joined):
        raise DataError(f"{len(joined) - matching} days differ from their hourly sum")
    missing = (24 - joined["hours"]).astype(int)
    gaps = missing[missing > 0]
    return Reconciliation(
        days=len(joined),
        days_matching=matching,
        days_with_missing_hours=len(gaps),
        missing_hours=int(gaps.sum()),
        missing_by_day={f"{d:%Y-%m-%d}": int(n) for d, n in gaps.items()},
    )
