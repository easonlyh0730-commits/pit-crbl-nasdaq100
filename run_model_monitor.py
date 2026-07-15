from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent
PAPER_DIR = ROOT / "data" / "paper_trading"
REPORT_DIR = ROOT / "reports" / "monitoring"


def main() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    config = json.loads((PAPER_DIR / "config.json").read_text(encoding="utf-8"))
    state = json.loads((PAPER_DIR / "state.json").read_text(encoding="utf-8"))
    portfolio = pd.read_csv(PAPER_DIR / "daily_portfolio.csv", parse_dates=["Date"])
    portfolio = portfolio.sort_values("Date")
    curve = portfolio["TotalEquity"]
    drawdown = curve / curve.cummax() - 1
    oos_start = pd.Timestamp("2026-07-15")
    oos = portfolio[portfolio["Date"] >= oos_start]
    oos_return = (
        float(oos["TotalEquity"].iloc[-1] / oos["TotalEquity"].iloc[0] - 1)
        if len(oos) >= 2
        else None
    )
    audit_path = ROOT / config["model_audit_path"]
    model_audit = json.loads(audit_path.read_text(encoding="utf-8")) if audit_path.exists() else {}
    portfolio_audit_path = ROOT / config["portfolio_audit_path"]
    portfolio_audit = (
        json.loads(portfolio_audit_path.read_text(encoding="utf-8"))
        if portfolio_audit_path.exists()
        else {}
    )
    alerts = []
    if state.get("last_model_version") not in {None, config.get("model_version")}:
        alerts.append("账户状态中的模型版本与配置不一致")
    if model_audit.get("status") != "eligible":
        alerts.append("当前模型未通过晋级门槛，禁止执行新的模拟交易")
    if portfolio_audit.get("status") != "eligible":
        alerts.append("稳健组合优化器未通过风险门槛，禁止执行新的模拟交易")
    payload = {
        "as_of": str(portfolio["Date"].max().date()),
        "model_version": config.get("model_version"),
        "last_equity": float(curve.iloc[-1]),
        "paper_max_drawdown": float(drawdown.min()),
        "oos_start": str(oos_start.date()),
        "oos_observations": len(oos),
        "oos_return": oos_return,
        "last_rebalance_date": state.get("last_rebalance_date"),
        "model_gate_status": model_audit.get("status", "missing"),
        "model_train_dates": model_audit.get("train_dates"),
        "model_test_dates": model_audit.get("test_dates"),
        "model_pit_violations": model_audit.get("pit_violations"),
        "flow_challenger_status": model_audit.get("flow_challenger_status", "missing"),
        "validation_selected_flow_weight": model_audit.get(
            "validation_selected_flow_weight", 0.0
        ),
        "deployed_flow_weight": model_audit.get("deployed_flow_weight", 0.0),
        "portfolio_gate_status": portfolio_audit.get("status", "missing"),
        "portfolio_optimizer": portfolio_audit.get("deployed_optimizer", "missing"),
        "black_litterman_status": portfolio_audit.get(
            "black_litterman_status", "missing"
        ),
        "black_litterman_stats": portfolio_audit.get("black_litterman", {}),
        "fixed_bl_stats": portfolio_audit.get(
            "fixed_absolute_black_litterman", {}
        ),
        "innovation_layers": portfolio_audit.get("innovation_layers", []),
        "stable_portfolio_stats": portfolio_audit.get("stable_portfolio", {}),
        "legacy_portfolio_stats": portfolio_audit.get("legacy_equal_weight", {}),
        "alerts": alerts,
    }
    (REPORT_DIR / "latest.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    oos_return_text = (
        "数据不足" if payload["oos_return"] is None else f"{payload['oos_return']:.2%}"
    )
    lines = [
        "# 模型与模拟账户监控",
        "",
        f"- 日期：{payload['as_of']}",
        f"- 冠军模型：{payload['model_version']}",
        f"- 账户净值：USD {payload['last_equity']:,.2f}",
        f"- 模拟账户历史最大回撤：{payload['paper_max_drawdown']:.2%}",
        f"- 真正外样本起点：{payload['oos_start']}",
        f"- 外样本观测数：{payload['oos_observations']}",
        f"- 外样本收益：{oos_return_text}",
        f"- 最近调仓：{payload['last_rebalance_date'] or '尚未记录'}",
        f"- 资金流挑战层：{payload['flow_challenger_status']}",
        f"- 资金流验证/部署权重：{payload['validation_selected_flow_weight']:.0%} / {payload['deployed_flow_weight']:.0%}",
        f"- 稳健组合闸门：{payload['portfolio_gate_status']}",
        f"- 已部署组合优化器：{payload['portfolio_optimizer']}",
        f"- Black-Litterman状态：{payload['black_litterman_status']}",
        f"- Black-Litterman测试波动：{payload['black_litterman_stats'].get('annualized_volatility', 0):.2%}",
        f"- 固定绝对观点BL测试波动：{payload['fixed_bl_stats'].get('annualized_volatility', 0):.2%}",
        f"- 创新层：{', '.join(payload['innovation_layers']) or '未记录'}",
        f"- 稳健组合测试波动：{payload['stable_portfolio_stats'].get('annualized_volatility', 0):.2%}",
        f"- 稳健组合测试最大回撤：{payload['stable_portfolio_stats'].get('max_drawdown', 0):.2%}",
        "",
        "## 告警",
        "",
        *([f"- {alert}" for alert in alerts] if alerts else ["- 无"]),
    ]
    (REPORT_DIR / "latest.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Monitor written: model={payload['model_version']}; alerts={len(alerts)}")


if __name__ == "__main__":
    main()
