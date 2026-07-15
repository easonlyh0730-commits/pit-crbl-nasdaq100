from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


FORECAST_HORIZON = 21
TRAINING_WINDOW_DAYS = 1260
RIDGE_ALPHA = 20.0
SAMPLE_EVERY_N_DAYS = 5

FEATURE_COLUMNS = [
    "ret_5",
    "ret_21",
    "ret_63",
    "ret_126",
    "trend_20_60",
    "volatility_20",
    "downside_volatility_60",
    "drawdown_63",
    "relative_return_21",
    "qqq_ret_21",
    "qqq_volatility_20",
]


def load_price_histories(
    price_dir: Path,
    tickers: list[str],
    recent_price_dir: Path | None = None,
) -> dict[str, pd.DataFrame]:
    histories: dict[str, pd.DataFrame] = {}
    for ticker in sorted(set(tickers + ["QQQ"])):
        candidates = sorted(price_dir.glob(f"{ticker}_2015-01-01_latest.csv"))
        if ticker == "QQQ" and not candidates:
            candidates = sorted(price_dir.parent.glob("QQQ_*_latest.csv"))
        if not candidates:
            continue
        data = pd.read_csv(candidates[-1], parse_dates=["Date"])
        recent_path = recent_price_dir / f"{ticker}.csv" if recent_price_dir else None
        if recent_path is not None and recent_path.exists():
            recent = pd.read_csv(recent_path, parse_dates=["Date"])
            data = pd.concat([data, recent], ignore_index=True)
        data = data.drop_duplicates("Date", keep="last").sort_values("Date")
        data["Price"] = data["Adj Close"].fillna(data["Close"])
        histories[ticker] = data
    return histories


def build_forecast_panel(histories: dict[str, pd.DataFrame], tickers: list[str]) -> pd.DataFrame:
    qqq = histories["QQQ"][["Date", "Price"]].copy().sort_values("Date")
    qqq["qqq_return"] = qqq["Price"].pct_change()
    qqq["qqq_ret_21"] = qqq["Price"].pct_change(21)
    qqq["qqq_volatility_20"] = qqq["qqq_return"].rolling(20).std()
    qqq["qqq_forward_21"] = qqq["Price"].shift(-FORECAST_HORIZON) / qqq["Price"] - 1
    qqq["target_date"] = qqq["Date"].shift(-FORECAST_HORIZON)

    rows = []
    for ticker in tickers:
        if ticker not in histories:
            continue
        data = histories[ticker][["Date", "Price"]].copy().sort_values("Date")
        data = data.merge(
            qqq[[
                "Date",
                "qqq_ret_21",
                "qqq_volatility_20",
                "qqq_forward_21",
                "target_date",
            ]],
            on="Date",
            how="inner",
        )
        returns = data["Price"].pct_change()
        data["Ticker"] = ticker
        data["ret_5"] = data["Price"].pct_change(5)
        data["ret_21"] = data["Price"].pct_change(21)
        data["ret_63"] = data["Price"].pct_change(63)
        data["ret_126"] = data["Price"].pct_change(126)
        data["trend_20_60"] = (
            data["Price"].rolling(20).mean() / data["Price"].rolling(60).mean() - 1
        )
        data["volatility_20"] = returns.rolling(20).std()
        data["downside_volatility_60"] = returns.where(returns < 0).rolling(
            60, min_periods=20
        ).std()
        data["drawdown_63"] = data["Price"] / data["Price"].rolling(63).max() - 1
        data["relative_return_21"] = data["ret_21"] - data["qqq_ret_21"]
        data["forward_excess_return_21"] = (
            data["Price"].shift(-FORECAST_HORIZON) / data["Price"]
            - 1
            - data["qqq_forward_21"]
        )
        rows.append(
            data[
                ["Date", "target_date", "Ticker", "forward_excess_return_21"]
                + FEATURE_COLUMNS
            ]
        )
    return pd.concat(rows, ignore_index=True).replace([np.inf, -np.inf], np.nan)


def _fit_ridge(train: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    x = train[FEATURE_COLUMNS].to_numpy(dtype=float)
    y = train["forward_excess_return_21"].to_numpy(dtype=float)
    mean = np.nanmean(x, axis=0)
    scale = np.nanstd(x, axis=0)
    scale[~np.isfinite(scale) | (scale == 0)] = 1.0
    x = (x - mean) / scale
    lower, upper = np.quantile(y, [0.02, 0.98])
    y = np.clip(y, lower, upper)
    design = np.column_stack([np.ones(len(x)), x])
    penalty = np.eye(design.shape[1]) * RIDGE_ALPHA
    penalty[0, 0] = 0.0
    coefficients = np.linalg.solve(design.T @ design + penalty, design.T @ y)
    residuals = y - design @ coefficients
    rmse = float(np.sqrt(np.mean(residuals**2)))
    return coefficients, mean, scale, rmse


def walk_forward_forecasts(
    panel: pd.DataFrame,
    forecast_dates: list[pd.Timestamp] | pd.DatetimeIndex,
) -> pd.DataFrame:
    outputs = []
    for forecast_date in pd.DatetimeIndex(forecast_dates).sort_values().unique():
        train = panel[
            (panel["target_date"] <= forecast_date)
            & (panel["Date"] >= forecast_date - pd.offsets.BDay(TRAINING_WINDOW_DAYS))
        ].dropna(subset=FEATURE_COLUMNS + ["forward_excess_return_21"])
        train = train[train["Date"].rank(method="dense").astype(int) % SAMPLE_EVERY_N_DAYS == 0]
        current = panel[panel["Date"] == forecast_date].dropna(subset=FEATURE_COLUMNS).copy()
        if len(train) < 500 or current.empty:
            continue
        coefficients, mean, scale, rmse = _fit_ridge(train)
        x_current = (current[FEATURE_COLUMNS].to_numpy(dtype=float) - mean) / scale
        predictions = np.column_stack([np.ones(len(current)), x_current]) @ coefficients
        current["ts_predicted_excess_return_21"] = predictions
        current["ts_forecast"] = np.clip(predictions / max(rmse, 1e-8), -3.0, 3.0)
        current["ts_model_rmse"] = rmse
        current["ts_training_rows"] = len(train)
        current["ts_training_end"] = train["target_date"].max()
        current["ts_forecast_as_of"] = forecast_date
        outputs.append(
            current[[
                "Date",
                "Ticker",
                "ts_predicted_excess_return_21",
                "ts_forecast",
                "ts_model_rmse",
                "ts_training_rows",
                "ts_training_end",
                "ts_forecast_as_of",
            ]]
        )
    if not outputs:
        return pd.DataFrame()
    return pd.concat(outputs, ignore_index=True)
