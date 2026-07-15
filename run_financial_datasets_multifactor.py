from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.time_series_forecast import (
    build_forecast_panel,
    load_price_histories,
    walk_forward_forecasts,
)
from src.macro_policy_stress import (
    build_macro_resilience,
    build_stress_index,
    load_macro_histories,
)


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "connectors" / "financial_datasets"
REPORT_DIR = ROOT / "reports" / "multifactor" / "financial_datasets"

FACTOR_WEIGHTS = {
    "momentum_9_1": 0.025,
    "momentum_6m": 0.015,
    "low_volatility": 0.15,
    "downside_risk": 0.10,
    "max_drawdown_120d": 0.10,
    "low_beta": 0.02,
    "trend_200d": 0.025,
    "short_reversal": 0.015,
    "liquidity": 0.01,
    "value": 0.03,
    "quality": 0.20,
    "growth": 0.20,
    "ts_forecast": 0.07,
    "macro_policy_resilience": 0.04,
}

FACTOR_LABELS = {
    "momentum_9_1": "9-1月动量",
    "momentum_6m": "6个月动量",
    "low_volatility": "低波动",
    "downside_risk": "低下行风险",
    "max_drawdown_120d": "低最大回撤",
    "low_beta": "低Beta",
    "trend_200d": "200日趋势",
    "short_reversal": "短期反转",
    "liquidity": "流动性",
    "value": "价值",
    "quality": "质量",
    "growth": "成长",
    "ts_forecast": "时间序列预测",
    "macro_policy_resilience": "地缘政策压力韧性",
}


def zscore(series: pd.Series) -> pd.Series:
    valid = series.replace([np.inf, -np.inf], np.nan)
    lower, upper = valid.quantile([0.05, 0.95])
    clipped = valid.clip(lower, upper)
    std = clipped.std(ddof=0)
    if not np.isfinite(std) or std == 0:
        return pd.Series(0.0, index=series.index)
    return (clipped - clipped.mean()) / std


def mean_available(frame: pd.DataFrame, columns: list[str]) -> pd.Series:
    return frame[columns].mean(axis=1, skipna=True)


def load_price_factors(tickers: list[str]) -> pd.DataFrame:
    rows = []
    qqq = pd.read_csv(DATA_DIR / "prices" / "QQQ.csv", parse_dates=["Date"]).sort_values("Date")
    qqq_price = qqq["Adj Close"].fillna(qqq["Close"])
    qqq_returns = pd.DataFrame({"Date": qqq["Date"], "qqq_return": qqq_price.pct_change()})
    for ticker in tickers:
        path = DATA_DIR / "prices" / f"{ticker}.csv"
        if not path.exists():
            continue
        prices = pd.read_csv(path, parse_dates=["Date"]).sort_values("Date")
        price = prices["Adj Close"].fillna(prices["Close"])
        returns = price.pct_change()
        dollar_volume = price * prices["Volume"].replace(0, np.nan)
        aligned = pd.DataFrame({"Date": prices["Date"], "stock_return": returns}).merge(
            qqq_returns, on="Date", how="left"
        )
        beta = (
            aligned["stock_return"].rolling(60).cov(aligned["qqq_return"])
            / aligned["qqq_return"].rolling(60).var()
        )
        rows.append(
            {
                "Ticker": ticker,
                "price_date": prices["Date"].iloc[-1],
                "close": price.iloc[-1],
                "momentum_9_1": price.shift(21).iloc[-1] / price.shift(189).iloc[-1] - 1,
                "momentum_6m": price.pct_change(126).iloc[-1],
                "low_volatility": -returns.rolling(60).std().iloc[-1],
                "downside_risk": -returns.where(returns < 0).rolling(60, min_periods=20).std().iloc[-1],
                "max_drawdown_120d": price.iloc[-1] / price.rolling(120).max().iloc[-1] - 1,
                "low_beta": -beta.iloc[-1],
                "trend_200d": price.iloc[-1] / price.rolling(200).mean().iloc[-1] - 1,
                "short_reversal": -price.pct_change(21).iloc[-1],
                "liquidity": np.log(dollar_volume.rolling(20).mean().iloc[-1]),
            }
        )
    return pd.DataFrame(rows)


def build_fundamental_scores(fundamentals: pd.DataFrame) -> pd.DataFrame:
    data = fundamentals.copy()
    pe = data["price_to_earnings_ratio"].where(data["price_to_earnings_ratio"] > 0)
    ps = data["price_to_sales_ratio"].where(data["price_to_sales_ratio"] > 0)
    ev_ebitda = data["enterprise_value_to_ebitda_ratio"].where(
        data["enterprise_value_to_ebitda_ratio"] > 0
    )
    data["earnings_yield"] = 1 / pe
    data["sales_yield"] = 1 / ps
    data["ebitda_yield"] = 1 / ev_ebitda
    data["low_leverage"] = -data["debt_to_equity"]

    raw_columns = [
        "earnings_yield",
        "sales_yield",
        "ebitda_yield",
        "operating_margin",
        "return_on_assets",
        "return_on_invested_capital",
        "low_leverage",
        "revenue_growth",
        "earnings_per_share_growth",
        "ebitda_growth",
    ]
    for column in raw_columns:
        data[f"z_{column}"] = zscore(data[column])

    data["value"] = mean_available(
        data, ["z_earnings_yield", "z_sales_yield", "z_ebitda_yield"]
    )
    data["quality"] = mean_available(
        data,
        ["z_operating_margin", "z_return_on_assets", "z_return_on_invested_capital", "z_low_leverage"],
    )
    data["growth"] = mean_available(
        data, ["z_revenue_growth", "z_earnings_per_share_growth", "z_ebitda_growth"]
    )
    return data


def explain_factors(row: pd.Series) -> tuple[str, str]:
    contributions = {
        factor: row[f"contribution_{factor}"] for factor in FACTOR_WEIGHTS
    }
    positive = [
        FACTOR_LABELS[name]
        for name, value in sorted(contributions.items(), key=lambda item: item[1], reverse=True)
        if value > 0
    ][:3]
    negative = [
        FACTOR_LABELS[name]
        for name, value in sorted(contributions.items(), key=lambda item: item[1])
        if value < 0
    ][:2]
    return "、".join(positive) or "无明显正向因子", "、".join(negative) or "无明显负向因子"


def write_report(
    ranking: pd.DataFrame, holdings_as_of: str, price_as_of: str, forecast_as_of: str
) -> None:
    lines = [
        "# Financial Datasets 稳健成长多因子选股",
        "",
        f"- 股票池：QQQ 权重前 30（持仓日期 {holdings_as_of}，去除重复 GOOG 股类）",
        f"- 行情日期：{price_as_of}",
        "- 风格：侧重稳定、低风险和高成长",
        "- 核心权重：风险稳定性 37%，质量 20%，成长 20%，地缘政策压力韧性 4%，时间序列预测 7%",
        f"- 时间序列预测日期：{forecast_as_of}（预测未来 21 个交易日相对 QQQ 超额收益）",
        "- 压力指数：VIX 上升、HYG 下跌、UUP 上升、TLT 下跌的标准化复合冲击",
        "- 数据源：Financial Datasets（QQQ N-PORT 持仓、日线行情、TTM 财务指标）",
        "",
        "## 最新研究候选",
        "",
        "| 排名 | 股票 | 总分 | 市场风险因子 | 价值 | 质量 | 成长 | 重要正向因子 | 重要风险因子 |",
        "|---:|---|---:|---:|---:|---:|---:|---|---|",
    ]
    for row in ranking.head(10).itertuples():
        lines.append(
            f"| {int(row.rank)} | {row.Ticker} | {row.composite_score:.3f} | "
            f"{row.price_factor_score:.3f} | {row.value:.3f} | {row.quality:.3f} | "
            f"{row.growth:.3f} | {row.important_positive_factors} | "
            f"{row.important_risk_factors} |"
        )
    lines += [
        "",
        "## 重要量化因子",
        "",
        "- **低波动（15%）**：60 日收益波动率取负值。",
        "- **低下行风险（10%）**：只计算负收益日的 60 日波动。",
        "- **低最大回撤（10%）**：当前价格相对 120 日最高点的回撤。",
        "- **低 Beta（2%）**：60 日相对 QQQ Beta 取负值。",
        "- **质量（20%）**：营业利润率、ROA、ROIC 和低杠杆。",
        "- **成长（20%）**：收入、EPS 和 EBITDA 增长。",
        "- **地缘政策压力韧性（4%）**：126 日个股对复合压力指数的负 Beta，偏好压力期更有韧性的股票。",
        "- **时间序列预测（7%）**：滚动 Ridge 模型预测未来 21 日相对 QQQ 超额收益，按训练残差风险缩放。",
        "- **价值（3%）**：盈利收益率、销售收益率和 EBITDA 收益率。",
        "- **趋势与执行（9%）**：动量、200 日趋势、短期反转和流动性。",
        "",
        "## 使用限制",
        "",
        "- 这是最新截面研究排序，不是买入建议。",
        "- TTM 指标的报告期和披露日期因公司而异；明细保留在 CSV 中。",
        "- 时间序列模型仅使用预测日以前已完整实现的目标收益，避免训练标签穿越。",
        "- QQQ 持仓来自最近可用 N-PORT 文件，并非实时指数成分。",
    ]
    (REPORT_DIR / "summary_stable_growth.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    holdings = pd.read_csv(DATA_DIR / "qqq_top_holdings.csv")
    fundamentals = pd.read_csv(DATA_DIR / "fundamentals_ttm.csv")
    holdings = holdings[holdings["Ticker"] != "GOOG"].copy()

    price = load_price_factors(holdings["Ticker"].tolist())
    fundamental = build_fundamental_scores(fundamentals)
    histories = load_price_histories(
        ROOT / "data" / "raw" / "stocks",
        holdings["Ticker"].tolist(),
        DATA_DIR / "prices",
    )
    forecast_panel = build_forecast_panel(histories, holdings["Ticker"].tolist())
    forecast_date = forecast_panel["Date"].max()
    forecasts = walk_forward_forecasts(forecast_panel, [forecast_date]).drop(columns="Date")
    macro_histories = load_macro_histories(ROOT / "data" / "raw", DATA_DIR / "prices")
    stress_index = build_stress_index(macro_histories)
    macro_panel = build_macro_resilience(histories, stress_index, holdings["Ticker"].tolist())
    macro_date = macro_panel["Date"].max()
    macro_latest = macro_panel[macro_panel["Date"] == macro_date].drop(columns="Date")
    ranking = holdings.merge(price, on="Ticker", how="inner").merge(
        fundamental, left_on="Ticker", right_on="ticker", how="inner"
    ).merge(forecasts, on="Ticker", how="left").merge(macro_latest, on="Ticker", how="left")

    price_factors = [
        "momentum_9_1",
        "momentum_6m",
        "low_volatility",
        "downside_risk",
        "max_drawdown_120d",
        "low_beta",
        "trend_200d",
        "short_reversal",
        "liquidity",
        "ts_forecast",
        "macro_policy_resilience",
    ]
    for factor in price_factors:
        ranking[f"z_{factor}"] = zscore(ranking[factor])
    for factor in ["value", "quality", "growth"]:
        ranking[f"z_{factor}_category"] = zscore(ranking[factor])

    for factor, weight in FACTOR_WEIGHTS.items():
        source = f"z_{factor}" if factor in price_factors else f"z_{factor}_category"
        ranking[f"contribution_{factor}"] = ranking[source].fillna(0.0) * weight

    ranking["price_factor_score"] = sum(
        ranking[f"contribution_{factor}"] for factor in price_factors
    ) / sum(FACTOR_WEIGHTS[factor] for factor in price_factors)
    ranking["composite_score"] = sum(
        ranking[f"contribution_{factor}"] for factor in FACTOR_WEIGHTS
    )
    explanations = ranking.apply(explain_factors, axis=1, result_type="expand")
    ranking["important_positive_factors"] = explanations[0]
    ranking["important_risk_factors"] = explanations[1]
    ranking = ranking.sort_values("composite_score", ascending=False).reset_index(drop=True)
    ranking["rank"] = np.arange(1, len(ranking) + 1)

    output_columns = [
        "rank",
        "Ticker",
        "Name",
        "QQQWeight",
        "price_date",
        "report_period",
        "filing_date",
        "close",
        "composite_score",
        "price_factor_score",
        "value",
        "quality",
        "growth",
        "ts_predicted_excess_return_21",
        "ts_forecast",
        "ts_model_rmse",
        "ts_training_rows",
        "ts_training_end",
        "ts_forecast_as_of",
        "macro_policy_resilience",
        "macro_policy_stress_level",
        "important_positive_factors",
        "important_risk_factors",
    ] + [f"contribution_{factor}" for factor in FACTOR_WEIGHTS]
    ranking[output_columns].to_csv(REPORT_DIR / "latest_ranking_stable_growth.csv", index=False)

    holdings_as_of = "2026-03-31"
    price_as_of = str(pd.to_datetime(ranking["price_date"]).max().date())
    write_report(ranking, holdings_as_of, price_as_of, str(forecast_date.date()))
    print(f"Ranked: {len(ranking)} stocks")
    print(f"Price as of: {price_as_of}")
    print("Top candidates: " + ", ".join(ranking.head(10)["Ticker"]))
    print(f"Report: {REPORT_DIR / 'summary_stable_growth.md'}")


if __name__ == "__main__":
    main()
