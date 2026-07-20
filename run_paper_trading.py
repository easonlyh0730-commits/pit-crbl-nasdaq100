from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.portfolio_optimizer import optimize_black_litterman_long_only


ROOT = Path(__file__).resolve().parent
PAPER_DIR = ROOT / "data" / "paper_trading"
REPORT_DIR = ROOT / "reports" / "paper_trading"
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Execute an idempotent paper-trading rebalance.")
    parser.add_argument(
        "--prices",
        default="data/connectors/financial_datasets/live_prices.csv",
    )
    parser.add_argument("--trade-date", required=True, help="US trade date, YYYY-MM-DD.")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--refresh-existing-hold",
        action="store_true",
        help="Recompute diagnostics for an existing zero-trade HOLD date without rebalancing.",
    )
    return parser.parse_args()


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def configured_path(config: dict, key: str) -> Path:
    path = Path(config[key])
    return path if path.is_absolute() else ROOT / path


def validate_promoted_model(config: dict, trade_date) -> tuple[Path, bool, str]:
    audit = load_json(configured_path(config, "model_audit_path"))
    if audit.get("model_id") != config.get("model_version"):
        raise RuntimeError("The configured model version does not match its audit record.")
    if audit.get("data_provider") != "financial_datasets":
        raise RuntimeError("The promoted model must use Financial Datasets exclusively.")
    if audit.get("macro_data_provider") != "financial_datasets_etf_proxies":
        raise RuntimeError("Macro-policy features must use Financial Datasets ETF proxies.")
    required_macro = {"macro_policy_stress_level", "macro_policy_resilience"}
    if not required_macro.issubset(set(audit.get("macro_features", []))):
        raise RuntimeError("The promoted model is missing required macro-policy features.")
    if audit.get("training_scheme") != (
        "expanding_train_latest_holdout_then_full_matured_refit"
    ):
        raise RuntimeError("The promoted model is not using the expanding PIT refit scheme.")
    if int(audit.get("train_dates", 0)) < 60 or int(audit.get("pit_violations", 1)) != 0:
        raise RuntimeError("The promoted model does not satisfy the 60-date PIT gate.")
    signal_date = pd.Timestamp(audit["latest_signal_date"]).date()
    signal_age = (trade_date - signal_date).days
    if signal_age < 1 or signal_age > 4:
        raise RuntimeError(
            f"Model signal is not a recent completed session: {signal_date}."
        )
    ranking_path = configured_path(config, "ranking_path")
    model_gate_eligible = audit.get("status") == "eligible"
    model_gate_reason = f"model_gate_{audit.get('status', 'unknown')}"
    portfolio_audit = load_json(configured_path(config, "portfolio_audit_path"))
    if portfolio_audit.get("data_provider") != "financial_datasets":
        raise RuntimeError("Portfolio validation must use Financial Datasets exclusively.")
    if portfolio_audit.get("status") != "eligible":
        return ranking_path, False, f"portfolio_gate_{portfolio_audit.get('status', 'unknown')}"
    if not portfolio_audit.get("benchmark_aware_gate", False):
        return ranking_path, False, "portfolio_benchmark_gate_blocked"
    if (
        portfolio_audit.get("deployed_optimizer")
        != "confidence_calibrated_relative_black_litterman"
    ):
        return (
            ranking_path,
            False,
            "portfolio_optimizer_not_confidence_calibrated_relative_black_litterman",
        )
    required_layers = {
        "out_of_sample_confidence_calibration",
        "relative_market_views",
        "flow_risk_veto",
        "regime_adaptive_tau",
    }
    if not required_layers.issubset(set(portfolio_audit.get("innovation_layers", []))):
        return ranking_path, False, "portfolio_innovation_layers_missing"
    if not model_gate_eligible:
        return ranking_path, False, model_gate_reason
    return ranking_path, True, "eligible"


def append_csv(path: Path, rows: pd.DataFrame, dedupe: list[str] | None = None) -> None:
    existing = pd.read_csv(path) if path.exists() else pd.DataFrame()
    output = pd.concat([existing, rows], ignore_index=True)
    if dedupe:
        output = output.drop_duplicates(dedupe, keep="last")
    output.to_csv(path, index=False)


def load_return_history(
    tickers: list[str], lookback: int, trade_date
) -> pd.DataFrame:
    series = {}
    price_dir = ROOT / "data" / "connectors" / "financial_datasets" / "prices"
    for ticker in tickers:
        path = price_dir / f"{ticker}.csv"
        if not path.exists():
            raise RuntimeError(f"Missing Financial Datasets price history for: {ticker}")
        data = pd.read_csv(path, parse_dates=["Date"]).sort_values("Date")
        data = data[data["Date"] < pd.Timestamp(trade_date)]
        price = data["Adj Close"].fillna(data["Close"])
        series[ticker] = pd.Series(price.pct_change().to_numpy(), index=data["Date"])
    returns = pd.DataFrame(series).sort_index().tail(lookback)
    if len(returns.dropna(how="all")) < 60:
        raise RuntimeError("At least 60 daily returns are required for portfolio optimization.")
    return returns


def factor_reason(
    row: pd.Series, action: str, target_weight: float, target_positions: int
) -> str:
    positive = row.get("important_positive_factors", "未提供")
    risks = row.get("important_risk_factors", "未提供")
    confidence = row.get("AdjustedViewConfidence", row.get("bl_view_confidence", np.nan))
    flow_veto = row.get("FlowVeto", "none")
    confidence_text = (
        f"；校准观点置信度{float(confidence):.1%}；资金流否决={flow_veto}"
        if pd.notna(confidence)
        else ""
    )
    rank = int(float(row["rank"]))
    if action == "BUY":
        return (
            f"进入稳健成长模型前{target_positions}（排名{rank}）；正向因子：{positive}；"
            f"Black-Litterman后验目标权重约{target_weight:.2%}{confidence_text}"
        )
    if action == "SELL":
        return f"跌出模型前{target_positions}或不再属于候选池；风险因子：{risks}"
    if action == "TRIM":
        return f"仍在模型前{target_positions}（排名{rank}），但持仓高于目标权重；风险因子：{risks}{confidence_text}"
    return f"模型排名{rank}；正向因子：{positive}"


def main() -> None:
    args = parse_args()
    trade_date = pd.Timestamp(args.trade_date).date()
    config = load_json(PAPER_DIR / "config.json")
    state = load_json(PAPER_DIR / "state.json")
    refresh_existing_hold = (
        state.get("last_trade_date") == str(trade_date) and args.refresh_existing_hold
    )
    if state.get("last_trade_date") == str(trade_date) and not refresh_existing_hold:
        print(f"No action: {trade_date} has already been traded.")
        return

    ranking_path, gate_eligible, gate_reason = validate_promoted_model(config, trade_date)
    ranking = pd.read_csv(ranking_path).sort_values("rank")
    required_ranking = {
        "rank",
        "Ticker",
        "composite_score",
        "important_positive_factors",
        "important_risk_factors",
        "bl_view_confidence",
        "flow_direction_score",
        "qqq_volatility_20d",
        "qqq_weight",
    }
    if not required_ranking.issubset(ranking.columns):
        raise ValueError(
            f"Model ranking is missing: {sorted(required_ranking - set(ranking.columns))}"
        )
    target_positions = int(config["target_positions"])
    target = ranking.head(target_positions).copy()
    live = pd.read_csv(ROOT / args.prices)
    required = {"Ticker", "Price", "Timestamp", "Source"}
    if not required.issubset(live.columns):
        raise ValueError(f"Live price file is missing: {sorted(required - set(live.columns))}")
    live["Price"] = pd.to_numeric(live["Price"], errors="coerce")
    live = live.dropna(subset=["Ticker", "Price"]).drop_duplicates("Ticker", keep="last")
    live_dates = (
        pd.to_datetime(live["Timestamp"], utc=True, errors="coerce")
        .dt.tz_convert("America/New_York")
        .dt.date
    )
    stale = live[live_dates != trade_date]
    if not stale.empty:
        raise RuntimeError(
            "Executable prices are not from the current New York trade date for: "
            + ", ".join(sorted(stale["Ticker"].astype(str).unique()))
        )
    source_policy = load_json(ROOT / "data" / "source_policy.json")
    if source_policy["primary_provider"] != "financial_datasets":
        raise RuntimeError("Paper trading requires Financial Datasets as the primary provider.")
    invalid_sources = live[
        ~live["Source"].astype(str).str.contains("Financial Datasets", case=False, na=False)
    ]
    if not invalid_sources.empty:
        raise RuntimeError(
            "Non-Financial Datasets executable prices are forbidden for: "
            + ", ".join(sorted(invalid_sources["Ticker"].astype(str).unique()))
        )
    prices = live.set_index("Ticker")["Price"].to_dict()

    holdings = {ticker: int(qty) for ticker, qty in state.get("holdings", {}).items()}
    previous_rebalance = pd.to_datetime(
        state.get("last_rebalance_date", state.get("last_trade_date")), errors="coerce"
    )
    frequency = config.get("rebalance_frequency", "daily")
    if frequency == "monthly":
        should_rebalance = pd.isna(previous_rebalance) or (
            previous_rebalance.year,
            previous_rebalance.month,
        ) != (trade_date.year, trade_date.month)
    elif frequency == "weekly":
        should_rebalance = pd.isna(previous_rebalance) or previous_rebalance.isocalendar()[
            :2
        ] != pd.Timestamp(trade_date).isocalendar()[:2]
    else:
        should_rebalance = True
    should_rebalance = should_rebalance and gate_eligible and not refresh_existing_hold
    required_tickers = set(target["Ticker"]) | set(holdings)
    missing = sorted(required_tickers - set(prices))
    if missing:
        raise RuntimeError(f"Missing executable prices for: {', '.join(missing)}")

    cash = float(state["cash"])
    equity_before = cash + sum(qty * prices[ticker] for ticker, qty in holdings.items())
    return_history = load_return_history(
        target["Ticker"].tolist(),
        int(config.get("risk_lookback_days", 126)),
        trade_date,
    )
    previous_weights = pd.Series(
        {
            ticker: holdings.get(ticker, 0) * prices[ticker] / equity_before
            for ticker in target["Ticker"]
        },
        dtype=float,
    )
    base_cap = float(config.get("max_position_weight", 0.12))
    flow_score = target.set_index("Ticker")["flow_direction_score"].fillna(0.0)
    flow_confidence_multiplier = pd.Series(1.0, index=flow_score.index)
    flow_confidence_multiplier.loc[flow_score <= -0.5] = 0.75
    flow_confidence_multiplier.loc[flow_score <= -1.0] = 0.50
    adjusted_confidence = (
        target.set_index("Ticker")["bl_view_confidence"]
        .mul(flow_confidence_multiplier)
        .clip(0.20, 0.85)
    )
    position_caps = pd.Series(base_cap, index=flow_score.index)
    position_caps.loc[flow_score <= -1.50] = min(base_cap, 0.05)
    qqq_annual_volatility = float(
        target["qqq_volatility_20d"].median() * np.sqrt(252)
    )
    base_tau = float(config.get("bl_tau", 0.05))
    volatility_multiplier = float(
        np.clip(
            float(config.get("target_annual_volatility", 0.13))
            / max(qqq_annual_volatility, 0.01),
            0.50,
            1.50,
        )
    )
    confidence_multiplier = float(
        np.clip(adjusted_confidence.mean() / 0.60, 0.75, 1.25)
    )
    dynamic_tau = base_tau * volatility_multiplier * confidence_multiplier
    market_regime = (
        "high_risk"
        if qqq_annual_volatility > 0.25
        else "low_risk"
        if qqq_annual_volatility < 0.15
        else "normal"
    )
    optimized_weights, bl_posterior = optimize_black_litterman_long_only(
        target.set_index("Ticker")["composite_score"],
        target.set_index("Ticker")["qqq_weight"],
        return_history,
        previous_weights,
        confidence=adjusted_confidence,
        position_caps=position_caps,
        max_invested_fraction=float(config["invested_fraction"]),
        min_invested_fraction=float(config.get("min_invested_fraction", 0.65)),
        max_weight=base_cap,
        target_volatility=float(config.get("target_annual_volatility", 0.13)),
        equilibrium_risk_aversion=float(
            config.get("bl_equilibrium_risk_aversion", 3.0)
        ),
        portfolio_risk_aversion=float(config.get("bl_portfolio_risk_aversion", 8.0)),
        tau=dynamic_tau,
        view_scale=float(config.get("bl_view_scale", 0.04)),
        turnover_penalty=float(config.get("turnover_penalty", 0.008)),
        equal_weight_blend=float(config.get("bl_equal_weight_blend", 0.25)),
        shrinkage=float(config.get("covariance_shrinkage", 0.70)),
    )
    estimated_volatility = float(optimized_weights.attrs["estimated_volatility"])
    target_invested_fraction = float(optimized_weights.attrs["invested_fraction"])
    target_weights = optimized_weights.to_dict()
    target["TargetWeight"] = target["Ticker"].map(target_weights)
    target["AdjustedViewConfidence"] = target["Ticker"].map(adjusted_confidence)
    target["PositionCap"] = target["Ticker"].map(position_caps)
    target["FlowVeto"] = target["flow_direction_score"].map(
        lambda value: "hard" if value <= -1.50 else "soft" if value <= -0.5 else "none"
    )
    for column in [
        "market_weight",
        "prior_return",
        "model_view",
        "active_relative_view",
        "confidence",
        "posterior_return",
    ]:
        target[column] = target["Ticker"].map(bl_posterior[column])
    target_shares = (
        {
            row.Ticker: int(
                np.floor(equity_before * target_weights[row.Ticker] / prices[row.Ticker])
            )
            for row in target.itertuples()
        }
        if should_rebalance
        else holdings.copy()
    )
    rank_lookup = ranking.set_index("Ticker")
    enriched_target = target.set_index("Ticker")
    for column in [
        "AdjustedViewConfidence",
        "PositionCap",
        "FlowVeto",
        "active_relative_view",
        "posterior_return",
    ]:
        rank_lookup.loc[enriched_target.index, column] = enriched_target[column]
    slippage = float(config["slippage_bps"]) / 10000
    max_trades = int(config["max_trades_per_day"])
    min_trade_weight = float(config.get("min_trade_weight", 0.0))
    trades = []

    def add_trade(action: str, ticker: str, quantity: int, model_row: pd.Series | None) -> None:
        nonlocal cash
        if quantity <= 0 or len(trades) >= max_trades:
            return
        market_price = prices[ticker]
        execution_price = market_price * (1 + slippage if action == "BUY" else 1 - slippage)
        value = execution_price * quantity
        if action == "BUY":
            affordable = int(np.floor(cash / execution_price))
            quantity = min(quantity, affordable)
            if quantity <= 0:
                return
            value = execution_price * quantity
            cash -= value
            holdings[ticker] = holdings.get(ticker, 0) + quantity
            reason = factor_reason(
                model_row, "BUY", target_weights.get(ticker, 0.0), target_positions
            )
        else:
            quantity = min(quantity, holdings.get(ticker, 0))
            if quantity <= 0:
                return
            value = execution_price * quantity
            cash += value
            holdings[ticker] -= quantity
            if holdings[ticker] == 0:
                del holdings[ticker]
            reason_action = "TRIM" if ticker in target_shares else "SELL"
            reason = (
                factor_reason(
                    model_row,
                    reason_action,
                    target_weights.get(ticker, 0.0),
                    target_positions,
                )
                if model_row is not None
                else f"跌出模型前{target_positions}或不再属于候选池"
            )
        trades.append(
            {
                "TradeDate": str(trade_date),
                "Timestamp": live[live["Ticker"] == ticker]["Timestamp"].iloc[-1],
                "Action": action,
                "Ticker": ticker,
                "Quantity": quantity,
                "MarketPrice": market_price,
                "ExecutionPrice": execution_price,
                "GrossValue": value,
                "ModelRank": float(model_row["rank"]) if model_row is not None else np.nan,
                "PositiveFactors": model_row.get("important_positive_factors", "")
                if model_row is not None
                else "",
                "RiskFactors": model_row.get("important_risk_factors", "")
                if model_row is not None
                else "",
                "Reason": reason,
                "BLViewConfidence": model_row.get("AdjustedViewConfidence", np.nan)
                if model_row is not None
                else np.nan,
                "BLTau": dynamic_tau,
                "FlowVeto": model_row.get("FlowVeto", "")
                if model_row is not None
                else "",
                "Source": live[live["Ticker"] == ticker]["Source"].iloc[-1],
            }
        )

    for ticker in sorted(holdings):
        desired = target_shares.get(ticker, 0)
        difference_weight = (holdings[ticker] - desired) * prices[ticker] / equity_before
        is_exit = ticker not in target_shares
        if holdings[ticker] > desired and (is_exit or difference_weight >= min_trade_weight):
            row = rank_lookup.loc[ticker] if ticker in rank_lookup.index else None
            add_trade("SELL", ticker, holdings[ticker] - desired, row)

    for row in target.itertuples():
        current = holdings.get(row.Ticker, 0)
        desired = target_shares.get(row.Ticker, current)
        if desired > current:
            difference_weight = (desired - current) * prices[row.Ticker] / equity_before
            if difference_weight >= min_trade_weight:
                add_trade("BUY", row.Ticker, desired - current, rank_lookup.loc[row.Ticker])

    if len(trades) > max_trades:
        raise AssertionError(f"Trade limit exceeded: {len(trades)} > {max_trades}")
    equity_after = cash + sum(qty * prices[ticker] for ticker, qty in holdings.items())

    holding_rows = []
    for ticker, quantity in sorted(holdings.items()):
        row = rank_lookup.loc[ticker] if ticker in rank_lookup.index else None
        market_value = quantity * prices[ticker]
        holding_rows.append(
            {
                "AsOfDate": str(trade_date),
                "Ticker": ticker,
                "Quantity": quantity,
                "Price": prices[ticker],
                "MarketValue": market_value,
                "Weight": market_value / equity_after if equity_after else 0.0,
                "TargetWeight": target_weights.get(ticker, 0.0),
                "ModelRank": float(row["rank"]) if row is not None else np.nan,
                "PositiveFactors": row.get("important_positive_factors", "") if row is not None else "",
                "RiskFactors": row.get("important_risk_factors", "") if row is not None else "",
            }
        )

    selection = target[
        [
            "rank",
            "Ticker",
            "composite_score",
            "TargetWeight",
            "market_weight",
            "prior_return",
            "model_view",
            "active_relative_view",
            "confidence",
            "posterior_return",
            "AdjustedViewConfidence",
            "PositionCap",
            "FlowVeto",
            "important_positive_factors",
            "important_risk_factors",
        ]
    ].copy()
    selection.insert(0, "TradeDate", str(trade_date))
    selection["SelectionReason"] = selection.apply(
        lambda row: factor_reason(
            row, "BUY", float(target_weights[row["Ticker"]]), target_positions
        ),
        axis=1,
    )
    portfolio_row = pd.DataFrame(
        [
            {
                "Date": str(trade_date),
                "Cash": cash,
                "HoldingsValue": equity_after - cash,
                "TotalEquity": equity_after,
                "DailyTrades": len(trades),
                "InvestedWeight": (equity_after - cash) / equity_after if equity_after else 0.0,
                "TargetInvestedWeight": target_invested_fraction,
                "EstimatedAnnualVolatility": estimated_volatility,
                "PortfolioOptimizer": "black_litterman",
                "BLTau": dynamic_tau,
                "MeanBLViewConfidence": float(adjusted_confidence.mean()),
                "QQQAnnualVolatility": qqq_annual_volatility,
                "MarketRegime": market_regime,
                "IsRebalanceDay": should_rebalance,
                "ModelVersion": config.get("model_version", "unversioned"),
                "GateStatus": "eligible" if gate_eligible else "blocked",
                "GateReason": "" if gate_eligible else gate_reason,
            }
        ]
    )

    print(f"Trade date: {trade_date}; equity=USD {equity_after:,.2f}; cash=USD {cash:,.2f}")
    print(
        f"Trades: {len(trades)}/{max_trades}; holdings={len(holdings)}; "
        f"rebalance={'yes' if should_rebalance else 'no'}; gate={gate_reason}"
    )
    for trade in trades:
        print(
            f"{trade['Action']} {trade['Ticker']} {trade['Quantity']} @ "
            f"USD {trade['ExecutionPrice']:.2f} - {trade['Reason']}"
        )

    if args.dry_run:
        print("Dry run: state and ledgers were not changed.")
        return

    PAPER_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    state.update(
        {
            "cash": cash,
            "holdings": holdings,
            "last_trade_date": str(trade_date),
            "last_equity": equity_after,
            "last_model_version": config.get("model_version", "unversioned"),
        }
    )
    if should_rebalance:
        state["last_rebalance_date"] = str(trade_date)
    (PAPER_DIR / "state.json").write_text(
        json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    pd.DataFrame(holding_rows).to_csv(PAPER_DIR / "holdings.csv", index=False)
    if trades:
        append_csv(PAPER_DIR / "trades.csv", pd.DataFrame(trades))
    bl_posterior.reset_index(names="Ticker").to_csv(
        PAPER_DIR / "bl_views_latest.csv", index=False
    )
    append_csv(PAPER_DIR / "daily_portfolio.csv", portfolio_row, ["Date"])
    append_csv(PAPER_DIR / "daily_selections.csv", selection, ["TradeDate", "Ticker"])

    report = [
        f"# 模拟交易日报 {trade_date}",
        "",
        f"- 总资产：USD {equity_after:,.2f}",
        f"- 现金：USD {cash:,.2f}",
        f"- 当日交易：{len(trades)} / {max_trades}",
        f"- 持仓数量：{len(holdings)}",
        f"- 模型版本：{config.get('model_version', 'unversioned')}",
        f"- 目标投资比例：{target_invested_fraction:.2%}",
        f"- 组合预估年化波动：{estimated_volatility:.2%}",
        f"- QQQ年化波动/市场状态：{qqq_annual_volatility:.2%} / {market_regime}",
        f"- 动态BL tau：{dynamic_tau:.4f}",
        f"- 平均观点置信度：{adjusted_confidence.mean():.2%}",
        f"- 是否调仓日：{'是' if should_rebalance else '否，仅更新估值'}",
        "",
        "## 当日交易",
        "",
    ]
    if trades:
        for trade in trades:
            report.append(
                f"- {trade['Action']} {trade['Ticker']} {trade['Quantity']} 股，"
                f"成交价 USD {trade['ExecutionPrice']:.2f}：{trade['Reason']}"
            )
    else:
        report.append(
            "- 非月度调仓日，仅更新账户估值。"
            if not should_rebalance
            else "- 无交易，目标变化未超过无交易阈值或现有持仓已接近模型目标。"
        )
    (REPORT_DIR / f"{trade_date}.md").write_text("\n".join(report), encoding="utf-8")


if __name__ == "__main__":
    main()
