from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent
PRICE_DIR = ROOT / "data" / "connectors" / "financial_datasets" / "prices"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ingest completed Financial Datasets daily bars.")
    parser.add_argument(
        "--input",
        default="data/connectors/financial_datasets/recent_prices.csv",
    )
    parser.add_argument("--trade-date", required=True, help="US trade date, YYYY-MM-DD.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    incoming = pd.read_csv(ROOT / args.input, parse_dates=["Date"])
    required = {"Ticker", "Date", "Open", "High", "Low", "Close", "Volume"}
    if not required.issubset(incoming.columns):
        raise ValueError(f"Input is missing columns: {sorted(required - set(incoming.columns))}")

    trade_date = pd.Timestamp(args.trade_date)
    incoming = incoming[incoming["Date"] < trade_date].copy()
    if incoming.empty:
        print("No completed bars to ingest.")
        return
    incoming["Adj Close"] = incoming.get("Adj Close", incoming["Close"])
    PRICE_DIR.mkdir(parents=True, exist_ok=True)

    updated = 0
    for ticker, rows in incoming.groupby("Ticker"):
        path = PRICE_DIR / f"{ticker}.csv"
        existing = pd.read_csv(path, parse_dates=["Date"]) if path.exists() else pd.DataFrame()
        merged = pd.concat(
            [existing, rows[["Date", "Open", "High", "Low", "Close", "Adj Close", "Volume"]]],
            ignore_index=True,
        )
        merged = merged.drop_duplicates("Date", keep="last").sort_values("Date")
        merged.to_csv(path, index=False)
        updated += 1
    print(f"Updated completed daily bars for {updated} tickers through {incoming['Date'].max().date()}.")


if __name__ == "__main__":
    main()
