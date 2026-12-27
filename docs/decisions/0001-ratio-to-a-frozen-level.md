# 0001: Predict the ratio to a level frozen at the cutoff

**Context.** Rentals grew 65% from 2011 to 2012. Gradient-boosted trees predict piecewise constants and cannot extrapolate a trend beyond the range of their training data, so a model fitted on raw counts from 2011 under-forecasts 2012. A yearly lag would be missing for every training row from 2011, which is half the data.

**Decision.** For a plan made at cutoff `c`, compute `L` = the median of the 28 daily counts up to and including `c`. Every feature built from rentals, and the target, is divided by `L`; the same `L` is used for all seven forecast days of that plan. Forecasts are multiplied back by `L`. Training rows are built the same way at every earlier origin, each with its own `L`.

**Why the median.** A single storm day (Sandy: 22 rentals instead of several thousand) pulls a 28-day mean down by a few percent for four weeks; the median barely moves. The report shows the same model with the mean as a sensitivity check.

**Consequences.** The model learns weekly shape and short-term deviations, not the level. After a sudden change in level, forecasts follow only as the 28-day window catches up.
