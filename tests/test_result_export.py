from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

from scripts.export_paper_result import build_snapshot, write_outputs


class ResultExportTest(unittest.TestCase):
    def test_export_is_allowlisted_and_computes_returns(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            paper = root / "data" / "paper_trading"
            paper.mkdir(parents=True)
            with (paper / "daily_portfolio.csv").open(
                "w", encoding="utf-8", newline=""
            ) as handle:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=[
                        "Date",
                        "Cash",
                        "HoldingsValue",
                        "TotalEquity",
                        "DailyTrades",
                        "InvestedWeight",
                        "ModelVersion",
                    ],
                )
                writer.writeheader()
                writer.writerows(
                    [
                        {
                            "Date": "2026-07-15",
                            "Cash": 10000,
                            "HoldingsValue": 90000,
                            "TotalEquity": 100000,
                            "DailyTrades": 2,
                            "InvestedWeight": 0.9,
                            "ModelVersion": "v2_lightgbm_daily",
                        },
                        {
                            "Date": "2026-07-16",
                            "Cash": 9500,
                            "HoldingsValue": 91500,
                            "TotalEquity": 101000,
                            "DailyTrades": 1,
                            "InvestedWeight": 0.90594,
                            "ModelVersion": "v2_lightgbm_daily",
                        },
                    ]
                )
            (paper / "trades.csv").write_text(
                "TradeDate,Action,Ticker,Quantity,ExecutionPrice,GrossValue,ModelRank,Reason\n"
                "2026-07-16,BUY,AAPL,1,200,200,1,rank and confidence\n",
                encoding="utf-8",
            )

            snapshot, curve = build_snapshot(root, "2026-07-16", 100000)
            self.assertAlmostEqual(snapshot["account"]["daily_return"], 0.01)
            self.assertAlmostEqual(snapshot["account"]["total_return"], 0.01)
            self.assertNotIn("Source", json.dumps(snapshot))
            self.assertEqual(snapshot["trades"][0]["ticker"], "AAPL")

            repository = root / "public"
            write_outputs(repository, snapshot, curve)
            self.assertTrue((repository / "results" / "2026-07-16.json").exists())
            with (repository / "results" / "equity_curve.csv").open(
                encoding="utf-8"
            ) as handle:
                self.assertEqual(len(list(csv.DictReader(handle))), 2)


if __name__ == "__main__":
    unittest.main()
