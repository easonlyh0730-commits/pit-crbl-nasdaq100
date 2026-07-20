import json
import tempfile
import unittest
from datetime import date
from pathlib import Path

from run_paper_trading import validate_promoted_model


class PaperModelGateTest(unittest.TestCase):
    def make_config(self, train_dates: int = 60, signal_date: str = "2026-07-14") -> dict:
        temp_dir = Path(self.temp_dir.name)
        audit_path = temp_dir / "audit.json"
        ranking_path = temp_dir / "ranking.csv"
        portfolio_audit_path = temp_dir / "portfolio_audit.json"
        audit_path.write_text(
            json.dumps(
                {
                    "model_id": "v2_lightgbm_daily",
                    "status": "eligible",
                    "data_provider": "financial_datasets",
                    "macro_data_provider": "financial_datasets_etf_proxies",
                    "macro_features": [
                        "macro_policy_stress_level",
                        "macro_policy_resilience",
                    ],
                    "training_scheme": "expanding_train_latest_holdout_then_full_matured_refit",
                    "train_dates": train_dates,
                    "pit_violations": 0,
                    "latest_signal_date": signal_date,
                }
            ),
            encoding="utf-8",
        )
        portfolio_audit_path.write_text(
            json.dumps(
                {
                    "status": "eligible",
                    "data_provider": "financial_datasets",
                    "deployed_optimizer": "confidence_calibrated_relative_black_litterman",
                    "benchmark_aware_gate": True,
                    "innovation_layers": [
                        "out_of_sample_confidence_calibration",
                        "relative_market_views",
                        "flow_risk_veto",
                        "regime_adaptive_tau",
                    ],
                }
            ),
            encoding="utf-8",
        )
        return {
            "model_version": "v2_lightgbm_daily",
            "model_audit_path": str(audit_path),
            "ranking_path": str(ranking_path),
            "portfolio_audit_path": str(portfolio_audit_path),
        }

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_eligible_recent_model_passes(self) -> None:
        config = self.make_config()
        path, eligible, reason = validate_promoted_model(config, date(2026, 7, 15))
        self.assertEqual(path, Path(config["ranking_path"]))
        self.assertTrue(eligible)
        self.assertEqual(reason, "eligible")

    def test_blocked_model_returns_hold_only_gate(self) -> None:
        config = self.make_config()
        path = Path(config["model_audit_path"])
        audit = json.loads(path.read_text(encoding="utf-8"))
        audit["status"] = "blocked"
        path.write_text(json.dumps(audit), encoding="utf-8")
        ranking_path, eligible, reason = validate_promoted_model(
            config, date(2026, 7, 15)
        )
        self.assertEqual(ranking_path, Path(config["ranking_path"]))
        self.assertFalse(eligible)
        self.assertEqual(reason, "model_gate_blocked")

    def test_fewer_than_60_train_dates_is_blocked(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "60-date PIT gate"):
            validate_promoted_model(
                self.make_config(train_dates=59), date(2026, 7, 15)
            )

    def test_stale_signal_is_blocked(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "recent completed session"):
            validate_promoted_model(
                self.make_config(signal_date="2026-07-10"), date(2026, 7, 15)
            )

    def test_non_bl_portfolio_cannot_trade(self) -> None:
        config = self.make_config()
        path = Path(config["portfolio_audit_path"])
        audit = json.loads(path.read_text(encoding="utf-8"))
        audit["deployed_optimizer"] = "stable_shrinkage"
        path.write_text(json.dumps(audit), encoding="utf-8")
        _, eligible, reason = validate_promoted_model(config, date(2026, 7, 15))
        self.assertFalse(eligible)
        self.assertEqual(
            reason,
            "portfolio_optimizer_not_confidence_calibrated_relative_black_litterman",
        )


if __name__ == "__main__":
    unittest.main()
