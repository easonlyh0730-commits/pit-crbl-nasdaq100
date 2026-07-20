import unittest

import numpy as np
import pandas as pd

from src.time_series_forecast import build_forecast_panel, walk_forward_forecasts
from src.macro_policy_stress import build_macro_resilience, build_stress_index


class TimeSeriesForecastTest(unittest.TestCase):
    def test_macro_stress_uses_financial_datasets_etf_proxies(self) -> None:
        dates = pd.bdate_range("2025-01-01", periods=100)
        histories = {
            "QQQ": pd.DataFrame({"Date": dates, "Price": 100 + np.arange(100)}),
            "HYG": pd.DataFrame({"Date": dates, "Price": 80 + np.arange(100) * 0.01}),
            "UUP": pd.DataFrame({"Date": dates, "Price": 30 + np.arange(100) * 0.01}),
            "TLT": pd.DataFrame({"Date": dates, "Price": 90 - np.arange(100) * 0.01}),
        }
        stress = build_stress_index(histories)
        self.assertEqual(
            set(stress.columns),
            {"Date", "macro_policy_stress_shock", "macro_policy_stress_level"},
        )
        self.assertTrue(stress["macro_policy_stress_level"].notna().any())

    def test_walk_forward_training_labels_do_not_cross_forecast_date(self) -> None:
        dates = pd.bdate_range("2018-01-01", periods=1500)
        histories = {}
        for index, ticker in enumerate(["QQQ", "AAA", "BBB", "CCC"]):
            returns = 0.0002 + 0.00005 * index + 0.01 * np.sin(np.arange(len(dates)) / 17)
            histories[ticker] = pd.DataFrame(
                {"Date": dates, "Price": 100 * np.cumprod(1 + returns)}
            )
        forecast_date = dates[-30]
        panel = build_forecast_panel(histories, ["AAA", "BBB", "CCC"])
        result = walk_forward_forecasts(panel, [forecast_date])
        self.assertFalse(result.empty)
        self.assertTrue((result["ts_training_end"] <= forecast_date).all())
        self.assertTrue(np.isfinite(result["ts_forecast"]).all())

    def test_macro_resilience_prefers_negative_stress_sensitivity(self) -> None:
        dates = pd.bdate_range("2024-01-01", periods=220)
        shock = np.sin(np.arange(len(dates)) / 7)
        stress = pd.DataFrame(
            {
                "Date": dates,
                "macro_policy_stress_shock": shock,
                "macro_policy_stress_level": 0.0,
            }
        )
        histories = {
            "SENSITIVE": pd.DataFrame(
                {"Date": dates, "Price": 100 * np.cumprod(1 + 0.002 * shock)}
            ),
            "RESILIENT": pd.DataFrame(
                {"Date": dates, "Price": 100 * np.cumprod(1 - 0.002 * shock)}
            ),
        }
        result = build_macro_resilience(histories, stress, list(histories))
        latest = result[result["Date"] == dates[-1]].set_index("Ticker")
        self.assertGreater(
            latest.loc["RESILIENT", "macro_policy_resilience"],
            latest.loc["SENSITIVE", "macro_policy_resilience"],
        )


if __name__ == "__main__":
    unittest.main()
