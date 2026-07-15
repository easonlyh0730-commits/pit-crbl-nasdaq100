from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export an allowlisted paper-trading snapshot for public release."
    )
    parser.add_argument("--project-root", default=".")
    parser.add_argument("--repository-root", default=None)
    parser.add_argument("--trade-date", default=None)
    parser.add_argument("--initial-capital", type=float, default=100_000.0)
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def read_json(path: Path) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def number(value, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def integer(value, default: int = 0) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def optional_number(value):
    if value in (None, ""):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def clean_text(value, limit: int = 500) -> str:
    return " ".join(str(value or "").split())[:limit]


def build_snapshot(
    project_root: Path, trade_date: str | None, initial_capital: float
) -> tuple[dict, list[dict]]:
    paper = project_root / "data" / "paper_trading"
    portfolio = sorted(read_csv(paper / "daily_portfolio.csv"), key=lambda row: row["Date"])
    if not portfolio:
        raise RuntimeError("No paper-trading portfolio rows are available.")

    selected_date = trade_date or portfolio[-1]["Date"]
    matching = [row for row in portfolio if row.get("Date") == selected_date]
    if not matching:
        raise RuntimeError(f"No paper-trading portfolio row exists for {selected_date}.")
    row = matching[-1]
    prior_rows = [item for item in portfolio if item.get("Date", "") < selected_date]

    equity = number(row.get("TotalEquity"))
    prior_equity = number(prior_rows[-1].get("TotalEquity")) if prior_rows else initial_capital
    daily_return = equity / prior_equity - 1.0 if prior_equity else 0.0
    total_return = equity / initial_capital - 1.0 if initial_capital else 0.0

    trades = []
    for item in read_csv(paper / "trades.csv"):
        if item.get("TradeDate") != selected_date:
            continue
        trades.append(
            {
                "action": clean_text(item.get("Action"), 12),
                "ticker": clean_text(item.get("Ticker"), 16),
                "quantity": integer(item.get("Quantity")),
                "execution_price": optional_number(item.get("ExecutionPrice")),
                "gross_value": optional_number(item.get("GrossValue")),
                "model_rank": optional_number(item.get("ModelRank")),
                "reason": clean_text(item.get("Reason")),
            }
        )

    holdings = []
    for item in read_csv(paper / "holdings.csv"):
        if item.get("AsOfDate") != selected_date:
            continue
        holdings.append(
            {
                "ticker": clean_text(item.get("Ticker"), 16),
                "quantity": integer(item.get("Quantity")),
                "price": optional_number(item.get("Price")),
                "market_value": optional_number(item.get("MarketValue")),
                "weight": optional_number(item.get("Weight")),
                "model_rank": optional_number(item.get("ModelRank")),
                "positive_factors": clean_text(item.get("PositiveFactors"), 200),
                "risk_factors": clean_text(item.get("RiskFactors"), 200),
            }
        )
    holdings.sort(key=lambda item: (-number(item.get("weight")), item["ticker"]))

    selections = []
    for item in read_csv(paper / "daily_selections.csv"):
        if item.get("TradeDate") != selected_date:
            continue
        selections.append(
            {
                "rank": integer(item.get("rank")),
                "ticker": clean_text(item.get("Ticker"), 16),
                "score": optional_number(item.get("composite_score")),
                "target_weight": optional_number(item.get("TargetWeight")),
                "view_confidence": optional_number(
                    item.get("AdjustedViewConfidence", item.get("confidence"))
                ),
                "flow_veto": clean_text(item.get("FlowVeto"), 32),
                "reason": clean_text(item.get("SelectionReason")),
            }
        )
    selections.sort(key=lambda item: (item["rank"], item["ticker"]))

    state = read_json(paper / "state.json")
    model_audit = read_json(project_root / "reports" / "lightgbm_daily" / "audit.json")
    portfolio_audit = read_json(
        project_root / "reports" / "portfolio_validation" / "audit.json"
    )
    model_version = clean_text(row.get("ModelVersion"), 80)
    if not model_version and state.get("last_trade_date") == selected_date:
        model_version = clean_text(state.get("last_model_version"), 80)
    current_model_id = clean_text(model_audit.get("model_id"), 80)
    is_current_model = bool(model_version and model_version == current_model_id)

    snapshot = {
        "schema_version": 1,
        "experiment": "PIT-CRBL USD 100,000 paper portfolio",
        "trade_date": selected_date,
        "execution_mode": "paper_trading_only",
        "data_provider": "financial_datasets",
        "account": {
            "initial_capital": initial_capital,
            "total_equity": equity,
            "cash": number(row.get("Cash")),
            "holdings_value": number(row.get("HoldingsValue")),
            "daily_return": daily_return,
            "total_return": total_return,
            "invested_weight": number(row.get("InvestedWeight")),
            "target_invested_weight": optional_number(row.get("TargetInvestedWeight")),
            "daily_trades": integer(row.get("DailyTrades")),
        },
        "model": {
            "model_id": model_version,
            "model_status": (
                clean_text(model_audit.get("status"), 32)
                if is_current_model
                else "legacy_or_unverified_record"
            ),
            "optimizer": (
                clean_text(portfolio_audit.get("deployed_optimizer"), 100)
                if is_current_model
                else ""
            ),
            "portfolio_status": (
                clean_text(portfolio_audit.get("status"), 32)
                if is_current_model
                else "legacy_or_unverified_record"
            ),
            "validation_mean_rank_ic": optional_number(
                model_audit.get("validation_mean_rank_ic")
            ) if is_current_model else None,
            "estimated_annual_volatility": optional_number(
                row.get("EstimatedAnnualVolatility")
            ),
            "bl_tau": optional_number(row.get("BLTau")),
            "mean_view_confidence": optional_number(row.get("MeanBLViewConfidence")),
            "qqq_annual_volatility": optional_number(row.get("QQQAnnualVolatility")),
            "market_regime": clean_text(row.get("MarketRegime"), 32),
        },
        "holdings": holdings,
        "selections": selections,
        "trades": trades,
        "disclaimer": "Research-only simulated execution; not investment advice or brokerage activity.",
    }

    curve = []
    previous = initial_capital
    for item in portfolio:
        item_equity = number(item.get("TotalEquity"))
        curve.append(
            {
                "date": item.get("Date", ""),
                "total_equity": item_equity,
                "daily_return": item_equity / previous - 1.0 if previous else 0.0,
                "total_return": item_equity / initial_capital - 1.0,
                "invested_weight": number(item.get("InvestedWeight")),
                "daily_trades": integer(item.get("DailyTrades")),
                "model_version": clean_text(item.get("ModelVersion"), 80),
            }
        )
        previous = item_equity
    return snapshot, curve


def markdown(snapshot: dict) -> str:
    account = snapshot["account"]
    model = snapshot["model"]
    lines = [
        f"# Paper Trading Result: {snapshot['trade_date']}",
        "",
        "> Research-only simulated execution. No brokerage orders were submitted.",
        "",
        "## Portfolio",
        "",
        f"- Total equity: USD {account['total_equity']:,.2f}",
        f"- Daily return: {account['daily_return']:.2%}",
        f"- Return since inception: {account['total_return']:.2%}",
        f"- Cash: USD {account['cash']:,.2f}",
        f"- Invested weight: {account['invested_weight']:.2%}",
        f"- Trades: {account['daily_trades']} / 20",
        f"- Model: {model['model_id'] or 'not recorded'}",
        f"- Optimizer: {model['optimizer'] or 'not recorded'}",
        "",
        "## Holdings",
        "",
        "| Ticker | Quantity | Weight | Model rank | Positive factors | Risk factors |",
        "|---|---:|---:|---:|---|---|",
    ]
    for item in snapshot["holdings"]:
        weight = item["weight"] or 0.0
        rank = "" if item["model_rank"] is None else f"{item['model_rank']:.0f}"
        lines.append(
            f"| {item['ticker']} | {item['quantity']} | {weight:.2%} | {rank} | "
            f"{item['positive_factors']} | {item['risk_factors']} |"
        )
    if not snapshot["holdings"]:
        lines.append("| No same-day holdings snapshot |  |  |  |  |  |")

    lines.extend(
        [
            "",
            "## Trades",
            "",
            "| Action | Ticker | Quantity | Execution price | Reason |",
            "|---|---|---:|---:|---|",
        ]
    )
    for item in snapshot["trades"]:
        price = item["execution_price"] or 0.0
        lines.append(
            f"| {item['action']} | {item['ticker']} | {item['quantity']} | "
            f"USD {price:,.2f} | {item['reason']} |"
        )
    if not snapshot["trades"]:
        lines.append("| HOLD | - | 0 | - | No simulated trades recorded |")
    lines.append("")
    return "\n".join(lines)


def write_outputs(repository_root: Path, snapshot: dict, curve: list[dict]) -> None:
    results = repository_root / "results"
    results.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(snapshot, ensure_ascii=False, indent=2) + "\n"
    report = markdown(snapshot)
    trade_date = snapshot["trade_date"]
    (results / f"{trade_date}.json").write_text(payload, encoding="utf-8")
    (results / f"{trade_date}.md").write_text(report, encoding="utf-8")
    (results / "latest.json").write_text(payload, encoding="utf-8")
    (results / "latest.md").write_text(report, encoding="utf-8")

    fields = [
        "date",
        "total_equity",
        "daily_return",
        "total_return",
        "invested_weight",
        "daily_trades",
        "model_version",
    ]
    with (results / "equity_curve.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(curve)


def main() -> None:
    args = parse_args()
    project_root = Path(args.project_root).resolve()
    repository_root = (
        Path(args.repository_root).resolve()
        if args.repository_root
        else Path(__file__).resolve().parents[1]
    )
    snapshot, curve = build_snapshot(project_root, args.trade_date, args.initial_capital)
    write_outputs(repository_root, snapshot, curve)
    print(
        f"Exported public paper result for {snapshot['trade_date']}: "
        f"USD {snapshot['account']['total_equity']:,.2f}"
    )


if __name__ == "__main__":
    main()
