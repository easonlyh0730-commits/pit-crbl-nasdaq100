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
        self.assertEqual(
            validate_promoted_model(config, date(2026, 7, 15)),
            Path(config["ranking_path"]),
        )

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
        with self.assertRaisesRegex(RuntimeError, "Black-Litterman"):
            validate_promoted_model(config, date(2026, 7, 15))


if __name__ == "__main__":
    unittest.main()
