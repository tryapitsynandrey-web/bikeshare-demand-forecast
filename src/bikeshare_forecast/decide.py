"""Newsvendor capacity plan: plan at the quantile that balances shortage and idle cost.

Costs are illustrative assumptions in "cost units": one unit for each planned rental
slot that goes unused, `ratio` units for each rental above the plan. With
tau = ratio / (ratio + 1) the expected cost of a daily plan is lowest at the
tau-quantile of that day's demand. The weekly plan is seven daily decisions; the sum
of daily quantiles is not a quantile of the weekly total.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

RATIOS = (1, 2, 3, 4, 5)
HEADLINE_RATIO = 3


def tau(ratio: float) -> float:
    if ratio <= 0:
        raise ValueError("cost ratio must be positive")
    return ratio / (ratio + 1)


def cost(actual: ArrayLike, plan: ArrayLike, ratio: float) -> float:
    """Total cost of a plan: `ratio` per rental short, 1 per slot left idle."""
    y = np.asarray(actual, dtype=float)
    p = np.asarray(plan, dtype=float)
    if y.shape != p.shape:
        raise ValueError("actual and plan must have the same shape")
    return float((ratio * np.maximum(y - p, 0) + np.maximum(p - y, 0)).sum())


def best_constant_plan(samples: ArrayLike, ratio: float) -> float:
    """Cost-minimising single plan for a sample of demand (the empirical tau-quantile)."""
    return float(np.quantile(np.asarray(samples, dtype=float), tau(ratio), method="inverted_cdf"))
