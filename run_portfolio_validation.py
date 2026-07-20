from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.portfolio_optimizer import (
    optimize_black_litterman_long_only,
    optimize_stable_long_only,
)


ROOT = Path(__file__).resolve().parent
PRICE_DIR = ROOT / "data" / "connectors" / "financial_datasets" / "prices"
REPORT_DIR = ROOT / "reports" / "portfolio_validation"
COST_BPS = 10.0
REBALANCE_INTERVAL = 5


def load_returns(tickers: list[str]) -> pd.DataFrame:
    series = {}
    for ticker in tickers:
        data = pd.read_csv(PRICE_DIR / f"{ticker}.csv", parse_dates=["Date"]).sort_values(
            "Date"
        )
        price = data["Adj Close"].fillna(data["Close"])
        series[ticker] = pd.Series(price.pct_change().to_numpy(), index=data["Date"])
    return pd.DataFrame(series).sort_index()


def metrics(daily: pd.DataFrame) -> dict[str, float]:
    values = daily["return"]
    curve = (1 + values).cumprod()
    volatility = float(values.std(ddof=0) * np.sqrt(252))
    return {
        "total_return": float(curve.iloc[-1] - 1),
        "annualized_volatility": volatility,
        "sharpe": float(values.mean() / values.std(ddof=0) * np.sqrt(252))
        if values.std(ddof=0) > 0
        else 0.0,
        "max_drawdown": float((curve / curve.cummax() - 1).min()),
        "average_turnover": float(daily["turnover"].mean()),
        "average_invested_fraction": float(daily["invested_fraction"].mean()),
    }


def backtest(
    predictions: pd.DataFrame, returns: pd.DataFrame, strategy: str
) -> tuple[pd.DataFrame, dict[str, float]]:
    previous = pd.Series(dtype=float)
    rows = []
    for day_index, (date, cross_section) in enumerate(
        predictions.groupby("Date", sort=True)
    ):
        should_rebalance = previous.empty or day_index % REBALANCE_INTERVAL == 0
        if should_rebalance and strategy in {
            "stable",
            "black_litterman_innovative",
            "black_litterman_fixed",
        }:
            selected = cross_section.sort_values(
                ["lightgbm_score", "Ticker"], ascending=[False, True]
            ).head(10).copy()
            scores = selected.set_index("Ticker")["lightgbm_score"]
            history = returns.loc[returns.index < date, scores.index].tail(126)
            if strategy == "black_litterman_innovative":
                flow_score = selected.set_index("Ticker")["flow_direction_score"].fillna(0.0)
                confidence_multiplier = pd.Series(1.0, index=flow_score.index)
                confidence_multiplier.loc[flow_score <= -0.5] = 0.75
                confidence_multiplier.loc[flow_score <= -1.0] = 0.50
                confidence = (
                    selected.set_index("Ticker")["bl_view_confidence"]
                    .mul(confidence_multiplier)
                    .clip(0.20, 0.85)
                )
                caps = pd.Series(0.12, index=flow_score.index)
                caps.loc[flow_score <= -1.50] = 0.05
                qqq_volatility = float(
                    selected["qqq_volatility_20d"].median() * np.sqrt(252)
                )
                tau = 0.05 * float(np.clip(0.13 / max(qqq_volatility, 0.01), 0.50, 1.50))
                tau *= float(np.clip(confidence.mean() / 0.60, 0.75, 1.25))
                weights, _ = optimize_black_litterman_long_only(
                    scores,
                    selected.set_index("Ticker")["qqq_weight"],
                    history,
                    previous,
                    confidence=confidence,
                    position_caps=caps,
                    tau=tau,
                )
            elif strategy == "black_litterman_fixed":
                weights, _ = optimize_black_litterman_long_only(
                    scores,
                    selected.set_index("Ticker")["qqq_weight"],
                    history,
                    previous,
                    tau=0.05,
                    relative_views=False,
                )
            else:
                alpha = pd.Series(
                    -np.arange(1, len(selected) + 1, dtype=float),
                    index=selected["Ticker"],
                )
                weights = optimize_stable_long_only(alpha, history, previous)
        elif should_rebalance:
            selected = cross_section.sort_values(
                ["lightgbm_score", "Ticker"], ascending=[False, True]
            ).head(8).copy()
            weights = pd.Series(0.99 / len(selected), index=selected["Ticker"])
        else:
            weights = previous.copy()
        union = weights.index.union(previous.index)
        turnover = float(
            weights.reindex(union, fill_value=0).sub(
                previous.reindex(union, fill_value=0)
            ).abs().sum()
        )
        realized = cross_section.set_index("Ticker")["next_day_return"].fillna(0.0)
        portfolio_return = float(
            weights.mul(realized.reindex(weights.index).fillna(0.0)).sum()
        )
        rows.append(
            {
                "Date": date,
                "return": portfolio_return - turnover * COST_BPS / 10000,
                "benchmark_return": float(
                    cross_section["next_day_qqq_return"].iloc[0] * weights.sum()
                ),
                "turnover": turnover,
                "invested_fraction": float(weights.sum()),
            }
        )
        previous = weights
    daily = pd.DataFrame(rows)
    return daily, metrics(daily)


def main() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    predictions = pd.read_csv(
        ROOT / "reports" / "lightgbm_daily" / "test_predictions.csv",
        parse_dates=["Date"],
    )
    returns = load_returns(sorted(predictions["Ticker"].unique()))
    bl_daily, bl_stats = backtest(
        predictions, returns, strategy="black_litterman_innovative"
    )
    fixed_bl_daily, fixed_bl_stats = backtest(
        predictions, returns, strategy="black_litterman_fixed"
    )
    stable_daily, stable_stats = backtest(predictions, returns, strategy="stable")
    equal_daily, equal_stats = backtest(predictions, returns, strategy="equal")
    benchmark_daily = bl_daily.copy()
    benchmark_daily["return"] = benchmark_daily["benchmark_return"]
    benchmark_daily["turnover"] = 0.0
    benchmark_stats = metrics(benchmark_daily)
    model_audit = json.loads(
        (ROOT / "reports" / "lightgbm_daily" / "audit.json").read_text(
            encoding="utf-8"
        )
    )
    stable_lower_risk = (
        stable_stats["annualized_volatility"] < equal_stats["annualized_volatility"]
        and stable_stats["max_drawdown"] >= equal_stats["max_drawdown"]
    )
    benchmark_aware = (
        bl_stats["total_return"] >= benchmark_stats["total_return"]
        and bl_stats["sharpe"] >= benchmark_stats["sharpe"] - 0.05
        and bl_stats["max_drawdown"] >= benchmark_stats["max_drawdown"] - 0.01
    )
    bl_eligible = (
        model_audit.get("status") == "eligible"
        and stable_lower_risk
        and benchmark_aware
        and bl_stats["annualized_volatility"] <= stable_stats["annualized_volatility"] * 1.05
        and bl_stats["max_drawdown"] >= stable_stats["max_drawdown"] - 0.005
        and bl_stats["sharpe"] >= stable_stats["sharpe"] - 0.15
        and bl_stats["max_drawdown"] >= fixed_bl_stats["max_drawdown"] - 0.005
    )
    deployed_optimizer = (
        "confidence_calibrated_relative_black_litterman"
        if bl_eligible
        else "stable_shrinkage"
    )
    audit = {
        "status": "eligible" if bl_eligible else "blocked",
        "objective": "lower_volatility_and_drawdown",
        "data_provider": "financial_datasets",
        "test_dates": int(predictions["Date"].nunique()),
        "deployed_optimizer": deployed_optimizer,
        "black_litterman_status": "eligible" if bl_eligible else "blocked",
        "black_litterman": bl_stats,
        "cash_scaled_qqq_benchmark": benchmark_stats,
        "benchmark_aware_gate": benchmark_aware,
        "model_gate_status": model_audit.get("status", "unknown"),
        "fixed_absolute_black_litterman": fixed_bl_stats,
        "innovation_layers": [
            "out_of_sample_confidence_calibration",
            "relative_market_views",
            "flow_risk_veto",
            "regime_adaptive_tau",
        ],
        "stable_portfolio": stable_stats,
        "legacy_equal_weight": equal_stats,
    }
    (REPORT_DIR / "audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    bl_daily.to_csv(REPORT_DIR / "black_litterman_daily_returns.csv", index=False)
    fixed_bl_daily.to_csv(
        REPORT_DIR / "fixed_absolute_bl_daily_returns.csv", index=False
    )
    stable_daily.to_csv(REPORT_DIR / "stable_daily_returns.csv", index=False)
    lines = [
        "# 稳健组合优化验证",
        "",
        f"- 组合状态：{'通过' if stable_lower_risk else '未通过'}",
        f"- BL挑战状态：{'通过' if bl_eligible else '未通过'}",
        f"- 实际部署优化器：{deployed_optimizer}",
        f"- 独立测试日期：{audit['test_dates']}",
        "",
        "| Metric | Calibrated relative BL | Fixed absolute BL | Stable optimized | Legacy top-8 equal |",
        "|---|---:|---:|---:|---:|",
        f"| Total return | {bl_stats['total_return']:.2%} | {fixed_bl_stats['total_return']:.2%} | {stable_stats['total_return']:.2%} | {equal_stats['total_return']:.2%} |",
        f"| Annualized volatility | {bl_stats['annualized_volatility']:.2%} | {fixed_bl_stats['annualized_volatility']:.2%} | {stable_stats['annualized_volatility']:.2%} | {equal_stats['annualized_volatility']:.2%} |",
        f"| Sharpe | {bl_stats['sharpe']:.3f} | {fixed_bl_stats['sharpe']:.3f} | {stable_stats['sharpe']:.3f} | {equal_stats['sharpe']:.3f} |",
        f"| Max drawdown | {bl_stats['max_drawdown']:.2%} | {fixed_bl_stats['max_drawdown']:.2%} | {stable_stats['max_drawdown']:.2%} | {equal_stats['max_drawdown']:.2%} |",
        f"| Average turnover | {bl_stats['average_turnover']:.2%} | {fixed_bl_stats['average_turnover']:.2%} | {stable_stats['average_turnover']:.2%} | {equal_stats['average_turnover']:.2%} |",
        f"| Average invested | {bl_stats['average_invested_fraction']:.2%} | {fixed_bl_stats['average_invested_fraction']:.2%} | {stable_stats['average_invested_fraction']:.2%} | {equal_stats['average_invested_fraction']:.2%} |",
    ]
    (REPORT_DIR / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(
        f"Portfolio status={audit['status']}; BL={audit['black_litterman_status']}; "
        f"volatility={bl_stats['annualized_volatility']:.2%} vs stable "
        f"{stable_stats['annualized_volatility']:.2%}; maxDD={bl_stats['max_drawdown']:.2%}"
    )


if __name__ == "__main__":
    main()
