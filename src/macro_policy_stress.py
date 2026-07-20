from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


MACRO_SYMBOLS = ["QQQ", "HYG", "UUP", "TLT"]


def _rolling_zscore(series: pd.Series, window: int = 60) -> pd.Series:
    mean = series.rolling(window, min_periods=30).mean()
    std = series.rolling(window, min_periods=30).std()
    return (series - mean) / std.replace(0, np.nan)


def load_macro_histories(price_dir: Path) -> dict[str, pd.DataFrame]:
    histories: dict[str, pd.DataFrame] = {}
    for symbol in MACRO_SYMBOLS:
        path = price_dir / f"{symbol}.csv"
        if not path.exists():
            continue
        data = pd.read_csv(path, parse_dates=["Date"])
        data = data.drop_duplicates("Date", keep="last").sort_values("Date")
        data["Price"] = data["Adj Close"].fillna(data["Close"])
        histories[symbol] = data[["Date", "Price"]]
    missing = sorted(set(MACRO_SYMBOLS) - set(histories))
    if missing:
        raise RuntimeError(f"Missing macro stress histories: {', '.join(missing)}")
    return histories


def build_stress_index(histories: dict[str, pd.DataFrame]) -> pd.DataFrame:
    merged: pd.DataFrame | None = None
    for symbol in MACRO_SYMBOLS:
        current = histories[symbol].rename(columns={"Price": symbol})
        merged = current if merged is None else merged.merge(current, on="Date", how="inner")
    assert merged is not None
    merged = merged.sort_values("Date")
    raw_shocks = pd.DataFrame(
        {
            "equity_shock": -merged["QQQ"].pct_change(),
            "credit_shock": -merged["HYG"].pct_change(),
            "usd_shock": merged["UUP"].pct_change(),
            "duration_shock": -merged["TLT"].pct_change(),
        }
    )
    normalized = raw_shocks.apply(_rolling_zscore)
    merged["macro_policy_stress_shock"] = normalized.mean(axis=1, skipna=False)
    stress_20 = merged["macro_policy_stress_shock"].rolling(20).sum()
    merged["macro_policy_stress_level"] = _rolling_zscore(stress_20)
    return merged[["Date", "macro_policy_stress_shock", "macro_policy_stress_level"]]


def build_macro_resilience(
    stock_histories: dict[str, pd.DataFrame], stress_index: pd.DataFrame, tickers: list[str]
) -> pd.DataFrame:
    rows = []
    for ticker in tickers:
        if ticker not in stock_histories:
            continue
        stock = stock_histories[ticker][["Date", "Price"]].copy().sort_values("Date")
        stock["stock_return"] = stock["Price"].pct_change()
        data = stock.merge(stress_index, on="Date", how="inner")
        shock = data["macro_policy_stress_shock"]
        beta = data["stock_return"].rolling(60, min_periods=30).cov(shock) / shock.rolling(
            60, min_periods=30
        ).var()
        data["Ticker"] = ticker
        data["macro_policy_resilience"] = -beta
        rows.append(
            data[[
                "Date",
                "Ticker",
                "macro_policy_resilience",
                "macro_policy_stress_level",
            ]]
        )
    return pd.concat(rows, ignore_index=True).replace([np.inf, -np.inf], np.nan)
