import unittest

import numpy as np
import pandas as pd

from run_lightgbm_daily import (
    FEATURES,
    FLOW_FEATURES,
    add_flow_assessment,
    build_price_panel,
    calibrate_view_confidence,
    contribution_reasons,
    split_dates,
)


class MoneyFlowFeaturesTest(unittest.TestCase):
    def test_split_expands_training_and_keeps_latest_holdout(self) -> None:
        dates = pd.bdate_range("2025-01-01", periods=140)
        panel = pd.DataFrame(
            {
                "Date": dates,
                "forward_excess_return_5d": 0.0,
            }
        )
        train, validation, test = split_dates(panel)
        self.assertGreater(len(train), 60)
        self.assertEqual(len(validation), 20)
        self.assertEqual(len(test), 30)
        self.assertEqual(test.max(), dates.max())

    def make_history(self, phase: float) -> pd.DataFrame:
        dates = pd.bdate_range("2025-01-01", periods=180)
        steps = np.arange(len(dates))
        price = 100 * np.exp(0.0005 * steps + 0.03 * np.sin(steps / 5 + phase))
        close = pd.Series(price)
        frame = pd.DataFrame(
            {
                "Date": dates,
                "Price": price,
                "Close": price,
                "High": price * 1.01,
                "Low": price * 0.99,
                "Volume": 1_000_000 * (1.2 + 0.2 * np.cos(steps / 7 + phase)),
            }
        )
        frame["Return"] = close.pct_change().to_numpy()
        return frame

    def test_flow_features_are_finite_on_valid_history(self) -> None:
        histories = {"QQQ": self.make_history(0.0), "AAA": self.make_history(0.7)}
        panel = build_price_panel(histories, ["AAA"])
        latest = panel.iloc[-10:]
        self.assertTrue(np.isfinite(latest[FLOW_FEATURES].to_numpy()).all())

    def test_contribution_reasons_limit_output_to_three_factors(self) -> None:
        contributions = np.zeros((1, len(FEATURES) + 1))
        contributions[0, :4] = [0.4, 0.3, -0.2, -0.1]
        positive, risks = contribution_reasons(contributions)
        self.assertLessEqual(len(positive[0].split("；")), 3)
        self.assertLessEqual(len(risks[0].split("；")), 3)
        self.assertIn("5日动量", positive[0])
        self.assertIn("63日动量", risks[0])

    def test_flow_assessment_distinguishes_relative_direction(self) -> None:
        frame = pd.DataFrame(
            {
                "signed_dollar_flow_20d": [0.8, 0.0, -0.8],
                "money_flow_index_14d": [0.8, 0.5, 0.2],
                "chaikin_money_flow_20d": [0.5, 0.0, -0.5],
                "volume_price_corr_20d": [0.7, 0.0, -0.7],
            }
        )
        assessed = add_flow_assessment(frame)
        self.assertEqual(assessed.iloc[0]["flow_assessment"], "资金流代理偏强")
        self.assertEqual(assessed.iloc[-1]["flow_assessment"], "资金流代理偏弱")

    def test_view_confidence_uses_only_bounded_audit_components(self) -> None:
        rows = []
        for date in pd.bdate_range("2026-01-01", periods=8):
            for ticker, core, flow in [("AAA", 1.0, 0.9), ("BBB", 0.0, 0.2)]:
                row = {feature: 0.0 for feature in FEATURES}
                row.update(
                    {
                        "Date": date,
                        "Ticker": ticker,
                        "core_score": core,
                        "flow_score": flow,
                    }
                )
                rows.append(row)
        calibrated = calibrate_view_confidence(pd.DataFrame(rows), 0.60)
        self.assertTrue(calibrated["bl_view_confidence"].between(0.15, 0.75).all())
        self.assertTrue(
            calibrated[
                [
                    "confidence_rank_stability",
                    "confidence_model_agreement",
                    "confidence_data_completeness",
                    "confidence_signal_extremity",
                ]
            ]
            .apply(lambda values: values.between(0, 1).all())
            .all()
        )


if __name__ == "__main__":
    unittest.main()
