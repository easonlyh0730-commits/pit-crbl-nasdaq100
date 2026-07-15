import unittest

import numpy as np
import pandas as pd

from src.model_validation import promotion_gate, purged_walk_forward_splits
from src.portfolio_optimizer import (
    optimize_long_only,
    optimize_black_litterman_long_only,
    optimize_stable_long_only,
    project_capped_simplex,
)


class V2ControlsTest(unittest.TestCase):
    def test_short_history_cannot_promote(self) -> None:
        gate = promotion_gate(9, 0, 0)
        self.assertFalse(gate["eligible"])
        self.assertTrue(gate["reasons"])

    def test_walk_forward_has_embargo(self) -> None:
        dates = pd.date_range("2015-01-31", periods=72, freq="ME")
        splits = purged_walk_forward_splits(dates)
        self.assertTrue(splits)
        split = splits[0]
        self.assertLess(split.train_dates.max(), split.validation_dates.min())
        self.assertLess(split.validation_dates.max(), split.test_dates.min())

    def test_capped_simplex_constraints(self) -> None:
        projected = project_capped_simplex(np.array([2.0, 1.0, -1.0]), 0.6, 0.3)
        self.assertAlmostEqual(projected.sum(), 0.6, places=8)
        self.assertLessEqual(projected.max(), 0.3 + 1e-8)
        self.assertGreaterEqual(projected.min(), -1e-8)

    def test_optimizer_respects_long_only_limits(self) -> None:
        tickers = [f"S{i}" for i in range(12)]
        rng = np.random.default_rng(7)
        returns = pd.DataFrame(rng.normal(0, 0.01, (260, 12)), columns=tickers)
        alpha = pd.Series(np.linspace(-1, 1, 12), index=tickers)
        weights = optimize_long_only(alpha, returns)
        self.assertAlmostEqual(weights.sum(), 0.95, places=6)
        self.assertLessEqual(weights.max(), 0.10 + 1e-8)
        self.assertGreaterEqual(weights.min(), -1e-8)

    def test_stable_optimizer_diversifies_and_scales_risk(self) -> None:
        tickers = [f"S{i}" for i in range(10)]
        rng = np.random.default_rng(11)
        returns = pd.DataFrame(rng.normal(0, 0.025, (126, 10)), columns=tickers)
        alpha = pd.Series(np.linspace(1, -1, 10), index=tickers)
        weights = optimize_stable_long_only(alpha, returns)
        self.assertLessEqual(weights.max(), 0.12 + 1e-8)
        self.assertGreaterEqual(weights.min(), 0.022 - 1e-8)
        self.assertGreaterEqual(weights.sum(), 0.65 - 1e-8)
        self.assertLessEqual(weights.sum(), 0.90 + 1e-8)
        self.assertGreater(weights.attrs["estimated_volatility"], 0.0)

    def test_black_litterman_weights_and_posterior_are_auditable(self) -> None:
        tickers = [f"S{i}" for i in range(10)]
        rng = np.random.default_rng(17)
        returns = pd.DataFrame(rng.normal(0, 0.018, (126, 10)), columns=tickers)
        scores = pd.Series(np.linspace(1, -1, 10), index=tickers)
        market = pd.Series(np.linspace(10, 1, 10), index=tickers)
        weights, posterior = optimize_black_litterman_long_only(
            scores, market, returns
        )
        self.assertLessEqual(weights.max(), 0.12 + 1e-8)
        self.assertGreaterEqual(weights.min(), -1e-8)
        self.assertGreaterEqual(weights.sum(), 0.65 - 1e-8)
        self.assertLessEqual(weights.sum(), 0.90 + 1e-8)
        self.assertEqual(
            set(posterior.columns),
            {
                "market_weight",
                "prior_return",
                "model_view",
                "active_relative_view",
                "confidence",
                "posterior_return",
                "target_weight",
                "position_cap",
            },
        )
        self.assertTrue(np.isfinite(posterior.to_numpy()).all())

    def test_black_litterman_respects_flow_veto_caps(self) -> None:
        tickers = [f"S{i}" for i in range(10)]
        rng = np.random.default_rng(19)
        returns = pd.DataFrame(rng.normal(0, 0.015, (126, 10)), columns=tickers)
        scores = pd.Series(np.linspace(1, -1, 10), index=tickers)
        market = pd.Series(1.0, index=tickers)
        caps = pd.Series(0.12, index=tickers)
        caps.iloc[0] = 0.05
        confidence = pd.Series(0.65, index=tickers)
        confidence.iloc[0] = 0.30
        weights, posterior = optimize_black_litterman_long_only(
            scores,
            market,
            returns,
            confidence=confidence,
            position_caps=caps,
        )
        self.assertLessEqual(weights.iloc[0], 0.05 + 1e-8)
        self.assertAlmostEqual(posterior.iloc[0]["confidence"], 0.30)


if __name__ == "__main__":
    unittest.main()
