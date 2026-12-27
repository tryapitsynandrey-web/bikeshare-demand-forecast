# Data card: UCI Bike Sharing

**Source.** Fanaee-T, H. (2013). Bike Sharing [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5W894. The dataset readme asks users to cite Fanaee-T, H. and Gama, J. (2013), "Event labeling combining ensemble detectors and background knowledge", Progress in Artificial Intelligence, https://doi.org/10.1007/s13748-013-0040-3.

**Licence.** CC BY 4.0 (as stated on the UCI page). This repository does not redistribute the archive: `bikeshare-forecast fetch` downloads it from UCI. The committed artefacts are derived from the data and include an extract of it: `artefacts/forecasts.csv` repeats the observed daily `cnt` for the 364 backtest days next to each forecast, and `artefacts/summary.json` repeats the counts of the last 12 weeks and yearly totals. That extract is shared under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) with the attribution above; the changes are aggregation and the added forecast columns.

**Pinned archive.** `https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip`, sha256 `b70182d0d0508e9abbb79306ce5c0cec34869000f8220175ac83d11dbe845401`, 279,992 bytes. A download with any other checksum is rejected and not kept.

**What it is.** Daily (`day.csv`, 731 rows) and hourly (`hour.csv`, 17,379 rows) rental counts of Capital Bikeshare in Washington DC, 1 January 2011 to 31 December 2012, joined by the authors with weather and the DC holiday calendar. `cnt` = `casual` + `registered` rentals.

## Columns used
| Column | Meaning | Used as |
|---|---|---|
| `dteday` | date | index |
| `cnt` | rentals that day | target and lag features |
| `holiday`, `workingday` | DC holiday calendar | calendar features (known in advance) |
| `weathersit`, `temp`, `hum`, `windspeed` | observed weather that day, normalised | hindsight benchmark only |
| `season` | season code | not used; see below |

## Checks in code
- Row contract (`data.DayRow`): ranges from the readme, `casual + registered == cnt`, the weekday code agrees with the date, no missing or duplicate dates.
- Reconciliation (`data.reconcile`): each daily `cnt` equals the sum of that day's hourly rows on all 731 days. This proves only that the two files agree.
- `tests/test_real_data.py` pins the facts below and runs in CI.

## Known issues
- **Missing hours.** 165 hours are absent from `hour.csv` across 76 days. They are counted, not filled: nothing says whether rentals happened in them. 2012-10-29 (Hurricane Sandy) has a single recorded hour and 22 rentals. Days with 6 or more missing hours are "disrupted days"; the report shows errors with and without them.
- **Season codes.** The readme says 1 = spring, 2 = summer, 3 = fall, 4 = winter. In the data, January and February are 1 and July and August are 3, so the codes run winter, spring, summer, fall. The model does not use the column; month is used instead.
- **Weather is observed, not forecast.** The weather columns are same-day observations (the daily `temp` matches the mean of the hourly values). A plan made on Saturday cannot know them, so they appear only in a labelled hindsight benchmark.
- **Growth.** 2012 has 65% more rentals than 2011 (2,049,576 against 1,243,103). Models predict the ratio to a trailing level instead of the raw count.
- **Censoring.** Rentals are what the system served. When stations ran empty, unmet demand is not recorded, so "demand" here is a lower bound on what riders wanted.
