"""Direct quantile models: one gradient-boosted regressor per quantile on y / L."""

# scikit-learn ships no type stubs; the untyped calls stay inside this module
# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false
# pyright: reportUnknownVariableType=false, reportUnknownArgumentType=false

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

# P10/P90 for intervals; the rest are newsvendor quantiles r / (r + 1) for cost ratios 1..5
INTERVAL = (0.1, 0.9)
DECISION = (1 / 2, 2 / 3, 3 / 4, 4 / 5, 5 / 6)
QUANTILES = tuple(sorted({*INTERVAL, *DECISION}))

# fixed beforehand, no tuning: a random validation split would leak the future
MAX_ITER, LEARNING_RATE, MAX_LEAF_NODES, MIN_SAMPLES_LEAF = 200, 0.05, 15, 20
PARAMS: dict[str, float | int] = {
    "max_iter": MAX_ITER,
    "learning_rate": LEARNING_RATE,
    "max_leaf_nodes": MAX_LEAF_NODES,
    "min_samples_leaf": MIN_SAMPLES_LEAF,
}


def qkey(tau: float) -> str:
    return f"q{tau * 100:.1f}".replace(".0", "")


@dataclass
class QuantileModel:
    features: list[str]
    quantiles: tuple[float, ...] = QUANTILES
    _fitted: dict[float, HistGradientBoostingRegressor] = field(default_factory=dict)

    def fit(self, train: pd.DataFrame) -> QuantileModel:
        x = train[self.features].to_numpy(dtype=float)
        target = train["ratio"].to_numpy(dtype=float)
        for tau in self.quantiles:
            model = HistGradientBoostingRegressor(
                loss="quantile",
                quantile=tau,
                max_iter=MAX_ITER,
                learning_rate=LEARNING_RATE,
                max_leaf_nodes=MAX_LEAF_NODES,
                min_samples_leaf=MIN_SAMPLES_LEAF,
                early_stopping=False,  # pyright: ignore[reportArgumentType] (bool is valid)
                random_state=0,
            )
            self._fitted[tau] = model.fit(x, target)
        return self

    def predict(self, rows: pd.DataFrame) -> tuple[pd.DataFrame, int]:
        """Rentals at every quantile, and how many rows had crossing quantiles.

        Separately fitted quantiles can cross; rows are sorted so P10 <= ... <= P90,
        and the count is reported rather than hidden.
        """
        x = rows[self.features].to_numpy(dtype=float)
        ratios = np.column_stack([self._fitted[t].predict(x) for t in self.quantiles])
        crossed = int((np.diff(ratios, axis=1) < 0).any(axis=1).sum())
        ratios = np.maximum(np.sort(ratios, axis=1), 0.0)
        level = rows["level"].to_numpy(dtype=float)[:, None]
        out = pd.DataFrame(ratios * level, columns=[qkey(t) for t in self.quantiles])
        return out.set_axis(rows.index), crossed
