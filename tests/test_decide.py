from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from bikeshare_forecast import decide


def test_tau_follows_the_cost_ratio() -> None:
    assert decide.tau(1) == 0.5
    assert decide.tau(3) == 0.75
    assert decide.tau(5) == pytest.approx(5 / 6)
    with pytest.raises(ValueError):
        decide.tau(0)


def test_cost_counts_shortage_and_idle_separately() -> None:
    # 30 short at ratio 3 -> 90; 20 idle -> 20
    assert decide.cost([130, 80], [100, 100], 3) == 110


def test_cost_rejects_mismatched_shapes() -> None:
    with pytest.raises(ValueError):
        decide.cost([1, 2, 3], [1, 2], 2)


@settings(max_examples=50, deadline=None)
@given(
    samples=st.lists(st.integers(0, 10_000), min_size=5, max_size=60),
    ratio=st.integers(1, 6),
)
def test_newsvendor_quantile_is_the_cheapest_constant_plan(samples: list[int], ratio: int) -> None:
    best = decide.best_constant_plan(samples, ratio)
    grid = np.unique(samples)
    brute = min(decide.cost(samples, np.full(len(samples), p), ratio) for p in grid)
    assert decide.cost(samples, np.full(len(samples), best), ratio) == pytest.approx(brute)


def test_planning_above_the_median_pays_off_when_shortage_is_dearer() -> None:
    rng = np.random.default_rng(0)
    demand = rng.normal(1000, 200, 5000)
    at_tau = decide.cost(demand, np.full(5000, np.quantile(demand, decide.tau(3))), 3)
    at_median = decide.cost(demand, np.full(5000, np.median(demand)), 3)
    assert at_tau < at_median


def test_plan_cost_is_a_scaled_pinball_loss() -> None:
    from bikeshare_forecast.backtest import pinball

    rng = np.random.default_rng(1)
    actual, plan = rng.uniform(0, 5000, 200), rng.uniform(0, 5000, 200)
    for ratio in decide.RATIOS:
        expected = (ratio + 1) * pinball(actual, plan, decide.tau(ratio)) * len(actual)
        assert decide.cost(actual, plan, ratio) == pytest.approx(expected)
