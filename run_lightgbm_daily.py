from __future__ import annotations

import json
from pathlib import Path

try:
    import lightgbm as lgb
except ModuleNotFoundError as exc:
    lgb = None
    LIGHTGBM_IMPORT_ERROR = str(exc)
else:
    LIGHTGBM_IMPORT_ERROR = None
import numpy as np
import pandas as pd

from run_financial_datasets_multifactor import build_fundamental_scores, zscore
from src.macro_policy_stress import (
    build_macro_resilience,
    build_stress_index,
    load_macro_histories,
)


ROOT = Path(__file__).resolve().parent
FD_DIR = ROOT / "data" / "connectors" / "financial_datasets"
PRICE_DIR = FD_DIR / "prices"
REPORT_DIR = ROOT / "reports" / "lightgbm_daily"
MODEL_DIR = ROOT / "models" / "registry" / "v2_lightgbm_daily"
HORIZON = 5
MIN_TRAIN_DATES = 60
VALIDATION_DATES = 20
EMBARGO_DATES = HORIZON
MIN_TEST_DATES = 12
MAX_TEST_DATES = 30
TOP_N = 8
COST_BPS = 10.0
STABILITY_ANCHOR_WEIGHT = 0.30

FLOW_FEATURES = [
    "signed_dollar_flow_20d",
    "money_flow_index_14d",
    "chaikin_money_flow_20d",
    "abnormal_volume_20d",
    "volume_price_corr_20d",
    "amihud_illiquidity_20d",
]
PRICE_FEATURES = [
    "return_5d",
    "return_21d",
    "return_63d",
    "return_126d",
    "relative_return_21d",
    "trend_20_60",
    "volatility_20d",
    "volatility_60d",
    "downside_volatility_60d",
    "drawdown_63d",
    "drawdown_126d",
    "beta_60d",
    "liquidity_20d",
    *FLOW_FEATURES,
    "qqq_return_21d",
    "qqq_volatility_20d",
]
MACRO_FEATURES = [
    "macro_policy_stress_level",
    "macro_policy_resilience",
]
FEATURES = PRICE_FEATURES + MACRO_FEATURES + [
    "qqq_weight",
    "value",
    "quality",
    "growth",
]
CORE_FEATURES = [feature for feature in FEATURES if feature not in FLOW_FEATURES]
FACTOR_LABELS = {
    "return_5d": "5日动量",
    "return_21d": "21日动量",
    "return_63d": "63日动量",
    "return_126d": "126日动量",
    "relative_return_21d": "相对QQQ强弱",
    "trend_20_60": "20/60日趋势",
    "volatility_20d": "20日波动率",
    "volatility_60d": "60日波动率",
    "downside_volatility_60d": "下行波动率",
    "drawdown_63d": "63日回撤",
    "drawdown_126d": "126日回撤",
    "beta_60d": "QQQ Beta",
    "liquidity_20d": "成交金额流动性",
    "signed_dollar_flow_20d": "资金流:20日方向性成交额",
    "money_flow_index_14d": "资金流:MFI",
    "chaikin_money_flow_20d": "资金流:CMF",
    "abnormal_volume_20d": "资金流:异常成交量",
    "volume_price_corr_20d": "资金流:量价相关性",
    "amihud_illiquidity_20d": "资金流:Amihud价格冲击",
    "qqq_return_21d": "QQQ市场动量",
    "qqq_volatility_20d": "QQQ市场波动",
    "qqq_weight": "QQQ成分权重",
    "value": "价值",
    "quality": "质量",
    "growth": "成长",
}


FACTOR_LABELS.update(
    {
        "macro_policy_stress_level": "macro policy stress",
        "macro_policy_resilience": "macro stress resilience",
    }
)


def load_prices(tickers: list[str]) -> dict[str, pd.DataFrame]:
    histories = {}
    for ticker in sorted(set(tickers + ["QQQ"])):
        path = PRICE_DIR / f"{ticker}.csv"
        if not path.exists():
            continue
        data = pd.read_csv(path, parse_dates=["Date"]).sort_values("Date")
        data["Price"] = data["Adj Close"].fillna(data["Close"])
        data["Return"] = data["Price"].pct_change()
        histories[ticker] = data
    if "QQQ" not in histories:
        raise RuntimeError("Financial Datasets QQQ price history is required.")
    return histories


def build_price_panel(histories: dict[str, pd.DataFrame], tickers: list[str]) -> pd.DataFrame:
    qqq = histories["QQQ"][["Date", "Price", "Return"]].copy()
    qqq["qqq_return_21d"] = qqq["Price"].pct_change(21)
    qqq["qqq_volatility_20d"] = qqq["Return"].rolling(20).std()
    qqq["qqq_forward_5d"] = qqq["Price"].shift(-HORIZON) / qqq["Price"] - 1
    qqq["target_end_date"] = qqq["Date"].shift(-HORIZON)
    rows = []
    for ticker in tickers:
        if ticker not in histories:
            continue
        data = histories[ticker].copy().merge(
            qqq[[
                "Date",
                "Return",
                "qqq_return_21d",
                "qqq_volatility_20d",
                "qqq_forward_5d",
                "target_end_date",
            ]].rename(columns={"Return": "qqq_return"}),
            on="Date",
            how="inner",
        )
        price = data["Price"]
        returns = data["Return"]
        volume = data["Volume"].replace(0, np.nan)
        dollar_volume = price * volume
        typical_price = (data["High"] + data["Low"] + data["Close"]) / 3
        raw_money_flow = typical_price * volume
        positive_flow = raw_money_flow.where(typical_price.diff() > 0, 0.0).rolling(14).sum()
        negative_flow = raw_money_flow.where(typical_price.diff() < 0, 0.0).rolling(14).sum()
        money_ratio = positive_flow / negative_flow.replace(0, np.nan)
        price_range = (data["High"] - data["Low"]).replace(0, np.nan)
        close_location = (
            (data["Close"] - data["Low"]) - (data["High"] - data["Close"])
        ) / price_range
        data["Ticker"] = ticker
        data["return_5d"] = price.pct_change(5)
        data["return_21d"] = price.pct_change(21)
        data["return_63d"] = price.pct_change(63)
        data["return_126d"] = price.pct_change(126)
        data["relative_return_21d"] = data["return_21d"] - data["qqq_return_21d"]
        data["trend_20_60"] = price.rolling(20).mean() / price.rolling(60).mean() - 1
        data["volatility_20d"] = returns.rolling(20).std()
        data["volatility_60d"] = returns.rolling(60).std()
        data["downside_volatility_60d"] = returns.where(returns < 0).rolling(
            60, min_periods=20
        ).std()
        data["drawdown_63d"] = price / price.rolling(63).max() - 1
        data["drawdown_126d"] = price / price.rolling(126).max() - 1
        data["beta_60d"] = returns.rolling(60).cov(data["qqq_return"]) / data[
            "qqq_return"
        ].rolling(60).var()
        data["liquidity_20d"] = np.log(dollar_volume.rolling(20).mean())
        data["signed_dollar_flow_20d"] = (
            (np.sign(returns) * dollar_volume).rolling(20).sum()
            / dollar_volume.rolling(20).sum()
        )
        data["money_flow_index_14d"] = (100 - 100 / (1 + money_ratio)) / 100
        data["chaikin_money_flow_20d"] = (
            (close_location * volume).rolling(20).sum() / volume.rolling(20).sum()
        )
        data["abnormal_volume_20d"] = (
            volume - volume.rolling(20).mean()
        ) / volume.rolling(20).std()
        data["volume_price_corr_20d"] = returns.rolling(20).corr(volume.pct_change())
        amihud = (returns.abs() / dollar_volume).rolling(20).mean()
        data["amihud_illiquidity_20d"] = np.log(amihud.clip(lower=1e-20))
        data["forward_excess_return_5d"] = (
            price.shift(-HORIZON) / price - 1 - data["qqq_forward_5d"]
        )
        rows.append(
            data[
                [
                    "Date",
                    "target_end_date",
                    "Ticker",
                    "Return",
                    "forward_excess_return_5d",
                ]
                + PRICE_FEATURES
            ]
        )
    return pd.concat(rows, ignore_index=True).replace([np.inf, -np.inf], np.nan)


def latest_snapshot(data: pd.DataFrame, date: pd.Timestamp, group: str) -> pd.DataFrame:
    available = data[data["filing_date"] <= date].copy()
    if available.empty:
        return available
    latest = available.groupby(group)["filing_date"].transform("max")
    return available[available["filing_date"] == latest].drop_duplicates(group, keep="last")


def build_pit_panel(
    price_panel: pd.DataFrame, holdings: pd.DataFrame, fundamentals: pd.DataFrame
) -> pd.DataFrame:
    rows = []
    valid_dates = price_panel.dropna(subset=["return_126d"])["Date"].drop_duplicates().sort_values()
    for date in valid_dates:
        available_holdings = holdings[holdings["filing_date"] <= date]
        if available_holdings.empty:
            continue
        filing_date = available_holdings["filing_date"].max()
        universe = available_holdings[available_holdings["filing_date"] == filing_date].copy()
        universe = universe[universe["Ticker"] != "GOOG"].rename(
            columns={"Weight": "qqq_weight", "filing_date": "holdings_filing_date"}
        )
        facts = latest_snapshot(fundamentals, date, "ticker")
        if facts.empty:
            continue
        facts = build_fundamental_scores(facts).rename(
            columns={"filing_date": "financial_filing_date"}
        )
        current = price_panel[price_panel["Date"] == date]
        scored = universe.merge(current, on="Ticker", how="inner").merge(
            facts[["ticker", "financial_filing_date", "value", "quality", "growth"]],
            left_on="Ticker",
            right_on="ticker",
            how="left",
        )
        scored = scored.drop(columns="ticker")
        if len(scored) >= TOP_N:
            rows.append(scored)
    panel = pd.concat(rows, ignore_index=True)
    panel["relevance"] = panel.groupby("Date")["forward_excess_return_5d"].transform(
        lambda values: pd.qcut(
            values.rank(method="first"), 5, labels=False, duplicates="drop"
        )
    )
    return panel


def ordered_dataset(
    frame: pd.DataFrame,
    features: list[str] = FEATURES,
    medians: pd.Series | None = None,
):
    ordered = frame.sort_values(["Date", "Ticker"]).copy()
    if medians is None:
        medians = ordered[features].median()
    x = ordered[features].fillna(medians).to_numpy(float)
    y = ordered["relevance"].fillna(0).astype(int).to_numpy()
    groups = ordered.groupby("Date", sort=True).size().to_list()
    return ordered, x, y, groups, medians


def contribution_reasons(contributions: np.ndarray) -> tuple[list[str], list[str]]:
    positive_reasons = []
    risk_reasons = []
    for row in contributions:
        values = dict(zip(FEATURES, row[: len(FEATURES)]))
        positive = sorted(values.items(), key=lambda item: item[1], reverse=True)
        negative = sorted(values.items(), key=lambda item: item[1])
        positive_reasons.append(
            "；".join(
                f"{FACTOR_LABELS[name]}({value:+.3f})"
                for name, value in [item for item in positive if item[1] > 0][:3]
            )
            or "无显著正向贡献"
        )
        risk_reasons.append(
            "；".join(
                f"{FACTOR_LABELS[name]}({value:+.3f})"
                for name, value in [item for item in negative if item[1] < 0][:3]
            )
            or "无显著负向贡献"
        )
    return positive_reasons, risk_reasons


def add_flow_assessment(frame: pd.DataFrame) -> pd.DataFrame:
    output = frame.copy()
    directional = [
        "signed_dollar_flow_20d",
        "money_flow_index_14d",
        "chaikin_money_flow_20d",
        "volume_price_corr_20d",
    ]
    standardized = pd.concat(
        [zscore(output[feature]).rename(feature) for feature in directional], axis=1
    )
    output["flow_direction_score"] = standardized.mean(axis=1).fillna(0.0)
    output["flow_assessment"] = np.select(
        [output["flow_direction_score"] >= 0.5, output["flow_direction_score"] <= -0.5],
        ["资金流代理偏强", "资金流代理偏弱"],
        default="资金流代理中性",
    )
    return output


def split_dates(panel: pd.DataFrame) -> tuple[pd.DatetimeIndex, pd.DatetimeIndex, pd.DatetimeIndex]:
    dates = pd.DatetimeIndex(panel.dropna(subset=["forward_excess_return_5d"])["Date"].unique()).sort_values()
    minimum = MIN_TRAIN_DATES + EMBARGO_DATES + VALIDATION_DATES + EMBARGO_DATES + MIN_TEST_DATES
    if len(dates) < minimum:
        raise RuntimeError(f"Need at least {minimum} eligible daily PIT dates; found {len(dates)}.")
    test_count = min(
        MAX_TEST_DATES,
        len(dates) - MIN_TRAIN_DATES - VALIDATION_DATES - 2 * EMBARGO_DATES,
    )
    test_start = len(dates) - test_count
    validation_end = test_start - EMBARGO_DATES
    validation_start = validation_end - VALIDATION_DATES
    train_end = validation_start - EMBARGO_DATES
    train = dates[:train_end]
    validation = dates[validation_start:validation_end]
    test = dates[test_start:]
    return train, validation, test


def ranker_params() -> dict:
    return {
        "objective": "lambdarank",
        "metric": "ndcg",
        "ndcg_eval_at": [TOP_N],
        "learning_rate": 0.03,
        "num_leaves": 15,
        "max_depth": 4,
        "min_data_in_leaf": 20,
        "feature_fraction": 0.85,
        "bagging_fraction": 0.85,
        "bagging_freq": 1,
        "lambda_l1": 0.5,
        "lambda_l2": 2.0,
        "verbosity": -1,
        "seed": 42,
        "deterministic": True,
        "force_col_wise": True,
    }


def fit_ranker(
    train: pd.DataFrame, validation: pd.DataFrame, features: list[str] = FEATURES
):
    train_ordered, x_train, y_train, train_groups, medians = ordered_dataset(
        train, features
    )
    valid_ordered, x_valid, y_valid, valid_groups, _ = ordered_dataset(
        validation, features, medians
    )
    train_data = lgb.Dataset(x_train, label=y_train, group=train_groups, feature_name=features)
    valid_data = lgb.Dataset(
        x_valid, label=y_valid, group=valid_groups, feature_name=features, reference=train_data
    )
    model = lgb.train(
        ranker_params(),
        train_data,
        num_boost_round=500,
        valid_sets=[valid_data],
        callbacks=[lgb.early_stopping(40, verbose=False)],
    )
    return model, medians, train_ordered, valid_ordered


def fit_ranker_full(
    frame: pd.DataFrame,
    features: list[str],
    num_boost_round: int,
):
    ordered, x, y, groups, medians = ordered_dataset(frame, features)
    data = lgb.Dataset(x, label=y, group=groups, feature_name=features)
    model = lgb.train(
        ranker_params(),
        data,
        num_boost_round=max(20, int(num_boost_round)),
    )
    return model, medians


def percentile_score(frame: pd.DataFrame, column: str) -> pd.Series:
    return frame.groupby("Date")[column].rank(method="average", pct=True)


def mean_ndcg(frame: pd.DataFrame, score_column: str) -> float:
    values = []
    for _, cross_section in frame.groupby("Date"):
        predicted = cross_section.nlargest(TOP_N, score_column)["relevance"].fillna(0).to_numpy()
        ideal = cross_section.nlargest(TOP_N, "relevance")["relevance"].fillna(0).to_numpy()
        discounts = np.log2(np.arange(2, len(predicted) + 2))
        dcg = np.sum((2**predicted - 1) / discounts)
        ideal_dcg = np.sum((2**ideal - 1) / discounts)
        values.append(float(dcg / ideal_dcg) if ideal_dcg else 0.0)
    return float(np.mean(values))


def select_flow_weight(validation: pd.DataFrame) -> tuple[float, dict[str, float]]:
    candidate_weights = [0.0, 0.10, 0.20, 0.35, 0.50, 1.0]
    core_rank = percentile_score(validation, "core_score")
    flow_rank = percentile_score(validation, "flow_score")
    scores = {}
    for weight in candidate_weights:
        column = f"blend_{weight:.2f}"
        validation[column] = (1 - weight) * core_rank + weight * flow_rank
        scores[f"{weight:.2f}"] = mean_ndcg(validation, column)
    best_weight = max(candidate_weights, key=lambda weight: scores[f"{weight:.2f}"])
    if scores[f"{best_weight:.2f}"] < scores["0.00"] + 0.002:
        best_weight = 0.0
    return best_weight, scores


def validation_rank_skill(frame: pd.DataFrame, score_column: str) -> tuple[float, float]:
    daily_ic = frame.groupby("Date").apply(
        lambda cross_section: cross_section[score_column].corr(
            cross_section["forward_excess_return_5d"], method="spearman"
        )
    )
    mean_ic = float(daily_ic.replace([np.inf, -np.inf], np.nan).mean())
    if not np.isfinite(mean_ic):
        mean_ic = 0.0
    # Treat 0.10 mean Rank IC as strong evidence and do not reward negative IC.
    calibrated_skill = float(np.clip(mean_ic / 0.10, 0.0, 1.0))
    return mean_ic, calibrated_skill


def calibrate_view_confidence(
    frame: pd.DataFrame, validation_skill: float
) -> pd.DataFrame:
    output = frame.sort_values(["Date", "Ticker"]).copy()
    output["core_rank_percentile"] = percentile_score(output, "core_score")
    output["flow_rank_percentile"] = percentile_score(output, "flow_score")
    rank_volatility = output.groupby("Ticker")["core_rank_percentile"].transform(
        lambda values: values.rolling(20, min_periods=5).std()
    )
    output["confidence_rank_stability"] = (1 - rank_volatility.fillna(0.50)).clip(
        0.0, 1.0
    )
    output["confidence_model_agreement"] = (
        1
        - (output["core_rank_percentile"] - output["flow_rank_percentile"]).abs()
    ).clip(0.0, 1.0)
    output["confidence_data_completeness"] = output[FEATURES].notna().mean(axis=1)
    output["confidence_signal_extremity"] = (
        (output["core_rank_percentile"] - 0.50).abs() * 2
    ).clip(0.0, 1.0)
    output["confidence_validation_skill"] = validation_skill
    output["bl_view_confidence"] = (
        0.10
        + 0.30 * output["confidence_validation_skill"]
        + 0.20 * output["confidence_rank_stability"]
        + 0.15 * output["confidence_model_agreement"]
        + 0.10 * output["confidence_data_completeness"]
        + 0.15 * output["confidence_signal_extremity"]
    ).clip(0.15, 0.75)
    return output


def baseline_score(frame: pd.DataFrame) -> pd.Series:
    data = frame.copy()
    definitions = {
        "return_126d": 0.08,
        "relative_return_21d": 0.05,
        "volatility_60d": -0.15,
        "downside_volatility_60d": -0.10,
        "drawdown_126d": 0.10,
        "beta_60d": -0.05,
        "trend_20_60": 0.05,
        "liquidity_20d": 0.02,
        "value": 0.08,
        "quality": 0.16,
        "growth": 0.16,
    }
    score = pd.Series(0.0, index=data.index)
    for feature, weight in definitions.items():
        standardized = data.groupby("Date")[feature].transform(zscore).fillna(0.0)
        score += standardized * weight
    return score / sum(abs(weight) for weight in definitions.values())


def strategy_metrics(predictions: pd.DataFrame, score_column: str) -> dict[str, float]:
    daily = []
    previous = pd.Series(dtype=float)
    for day_index, (date, cross_section) in enumerate(
        predictions.groupby("Date", sort=True)
    ):
        should_rebalance = previous.empty or day_index % HORIZON == 0
        if should_rebalance:
            selected = cross_section.sort_values(
                [score_column, "Ticker"], ascending=[False, True]
            ).head(TOP_N)
            weights = pd.Series(1 / len(selected), index=selected["Ticker"])
        else:
            weights = previous.copy()
        turnover = float(
            weights.reindex(weights.index.union(previous.index), fill_value=0).sub(
                previous.reindex(weights.index.union(previous.index), fill_value=0)
            ).abs().sum()
        )
        realized = cross_section.set_index("Ticker")["next_day_return"].fillna(0.0)
        next_return = float(weights.mul(realized.reindex(weights.index).fillna(0.0)).sum())
        benchmark = float(cross_section["next_day_qqq_return"].iloc[0])
        daily.append(
            {
                "Date": date,
                "return": next_return - turnover * COST_BPS / 10000,
                "benchmark": benchmark,
                "turnover": turnover,
            }
        )
        previous = weights
    result = pd.DataFrame(daily)

    def metrics(values: pd.Series) -> dict[str, float]:
        curve = (1 + values).cumprod()
        total = float(curve.iloc[-1] - 1)
        std = values.std(ddof=0)
        return {
            "total_return": total,
            "sharpe": float(values.mean() / std * np.sqrt(252)) if std > 0 else 0.0,
            "max_drawdown": float((curve / curve.cummax() - 1).min()),
        }

    stats = metrics(result["return"])
    benchmark_stats = metrics(result["benchmark"])
    stats.update({f"benchmark_{key}": value for key, value in benchmark_stats.items()})
    excess = result["return"] - result["benchmark"]
    excess_std = excess.std(ddof=0)
    stats["excess_total_return"] = (
        stats["total_return"] - benchmark_stats["total_return"]
    )
    stats["information_ratio"] = (
        float(excess.mean() / excess_std * np.sqrt(252)) if excess_std > 0 else 0.0
    )
    stats["average_turnover"] = float(result["turnover"].mean())
    return stats


def add_next_day_returns(panel: pd.DataFrame, histories: dict[str, pd.DataFrame]) -> pd.DataFrame:
    stock_returns = pd.concat(
        [
            data.assign(Ticker=ticker)[["Date", "Ticker", "Return"]]
            for ticker, data in histories.items()
            if ticker != "QQQ"
        ],
        ignore_index=True,
    )
    stock_returns["signal_date"] = stock_returns.groupby("Ticker")["Date"].shift(1)
    stock_returns = stock_returns.rename(columns={"Return": "next_day_return"})
    qqq = histories["QQQ"][["Date", "Return"]].copy()
    qqq["signal_date"] = qqq["Date"].shift(1)
    qqq = qqq.rename(columns={"Return": "next_day_qqq_return"})
    return panel.merge(
        stock_returns[["signal_date", "Ticker", "next_day_return"]],
        left_on=["Date", "Ticker"],
        right_on=["signal_date", "Ticker"],
        how="left",
    ).merge(
        qqq[["signal_date", "next_day_qqq_return"]],
        left_on="Date",
        right_on="signal_date",
        how="left",
        suffixes=("", "_qqq"),
    )


def main() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    if lgb is None:
        audit_path = REPORT_DIR / "audit.json"
        previous = (
            json.loads(audit_path.read_text(encoding="utf-8"))
            if audit_path.exists()
            else {}
        )
        previous_version = previous.get("lightgbm_version")
        qqq_path = PRICE_DIR / "QQQ.csv"
        latest_completed_price_date = None
        if qqq_path.exists():
            qqq_dates = pd.read_csv(qqq_path, usecols=["Date"])["Date"]
            if not qqq_dates.empty:
                latest_completed_price_date = str(pd.to_datetime(qqq_dates).max().date())
        previous.update(
            {
                "model_id": "v2_lightgbm_daily",
                "status": "blocked",
                "data_provider": "financial_datasets",
                "execution_status": "blocked_missing_dependency",
                "execution_attempt_at": pd.Timestamp.now(
                    tz="America/New_York"
                ).isoformat(),
                "dependency_error": LIGHTGBM_IMPORT_ERROR,
                "lightgbm_version": None,
                "last_successful_lightgbm_version": previous_version,
                "latest_completed_price_date": latest_completed_price_date,
            }
        )
        audit_path.write_text(
            json.dumps(previous, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(
            "Model status=blocked; execution=blocked_missing_dependency; "
            f"error={LIGHTGBM_IMPORT_ERROR}"
        )
        return
    holdings = pd.read_csv(FD_DIR / "qqq_holdings_pit.csv", parse_dates=["as_of", "filing_date"])
    fundamentals = pd.read_csv(
        FD_DIR / "fundamentals_ttm_pit.csv", parse_dates=["report_period", "filing_date"]
    )
    tickers = sorted(set(holdings["Ticker"]) - {"GOOG"})
    histories = load_prices(tickers)
    price_panel = build_price_panel(histories, tickers)
    macro_histories = load_macro_histories(PRICE_DIR)
    macro_stress = build_stress_index(macro_histories)
    macro_panel = build_macro_resilience(histories, macro_stress, tickers)
    price_panel = price_panel.merge(
        macro_panel,
        on=["Date", "Ticker"],
        how="left",
        validate="one_to_one",
    )
    panel = build_pit_panel(price_panel, holdings, fundamentals)
    train_dates, validation_dates, test_dates = split_dates(panel)
    train = panel[panel["Date"].isin(train_dates)]
    validation = panel[panel["Date"].isin(validation_dates)]
    test = panel[panel["Date"].isin(test_dates)].copy()
    model, medians, _, _ = fit_ranker(train, validation, FEATURES)
    core_model, core_medians, _, _ = fit_ranker(train, validation, CORE_FEATURES)
    validation_scores = validation.copy()
    validation_scores["flow_score"] = model.predict(
        validation_scores[FEATURES].fillna(medians)
    )
    validation_scores["core_score"] = core_model.predict(
        validation_scores[CORE_FEATURES].fillna(core_medians)
    )
    validation_flow_weight, validation_ndcg = select_flow_weight(validation_scores)
    validation_mean_rank_ic, validation_skill = validation_rank_skill(
        validation_scores, "core_score"
    )
    test["flow_score"] = model.predict(test[FEATURES].fillna(medians))
    test["core_score"] = core_model.predict(test[CORE_FEATURES].fillna(core_medians))
    confidence_history = pd.concat(
        [validation_scores, test], ignore_index=True, sort=False
    )
    confidence_history = calibrate_view_confidence(
        confidence_history, validation_skill
    )
    test = confidence_history[confidence_history["Date"].isin(test_dates)].copy()
    test = pd.concat(
        [add_flow_assessment(cross_section) for _, cross_section in test.groupby("Date")],
        ignore_index=True,
    )
    test["flow_challenger_score"] = (
        (1 - validation_flow_weight) * percentile_score(test, "core_score")
        + validation_flow_weight * percentile_score(test, "flow_score")
    )
    test["baseline_score"] = baseline_score(test)
    test = add_next_day_returns(test, histories)
    challenger_stats = strategy_metrics(test, "flow_challenger_score")
    core_stats = strategy_metrics(test, "core_score")
    flow_only_stats = strategy_metrics(test, "flow_score")
    baseline_stats = strategy_metrics(test, "baseline_score")
    flow_challenger_eligible = (
        challenger_stats["sharpe"] >= core_stats["sharpe"] - 0.10
        and challenger_stats["max_drawdown"] >= core_stats["max_drawdown"] - 0.02
    )
    deployed_flow_weight = validation_flow_weight if flow_challenger_eligible else 0.0
    test["unanchored_model_score"] = (
        (1 - deployed_flow_weight) * percentile_score(test, "core_score")
        + deployed_flow_weight * percentile_score(test, "flow_score")
    )
    test["lightgbm_score"] = (
        (1 - STABILITY_ANCHOR_WEIGHT)
        * percentile_score(test, "unanchored_model_score")
        + STABILITY_ANCHOR_WEIGHT * percentile_score(test, "baseline_score")
    )
    candidate_stats = strategy_metrics(test, "lightgbm_score")
    disclosure_violations = int(
        (panel["holdings_filing_date"] > panel["Date"]).sum()
        + (panel["financial_filing_date"] > panel["Date"]).sum()
        + (panel["target_end_date"] < panel["Date"]).sum()
    )
    split_leakage_violations = int(
        (train["target_end_date"] >= validation_dates.min()).sum()
        + (validation["target_end_date"] >= test_dates.min()).sum()
    )
    pit_violations = disclosure_violations + split_leakage_violations
    eligible = (
        len(train_dates) >= MIN_TRAIN_DATES
        and len(test_dates) >= MIN_TEST_DATES
        and pit_violations == 0
        and candidate_stats["sharpe"] >= baseline_stats["sharpe"] + 0.10
        and candidate_stats["max_drawdown"] >= baseline_stats["max_drawdown"] - 0.02
        and candidate_stats["sharpe"] >= core_stats["sharpe"] - 0.10
        and candidate_stats["max_drawdown"] >= core_stats["max_drawdown"] - 0.02
        and candidate_stats["excess_total_return"] >= 0.0
        and candidate_stats["information_ratio"] >= 0.0
        and candidate_stats["sharpe"] >= candidate_stats["benchmark_sharpe"] - 0.10
        and candidate_stats["max_drawdown"]
        >= candidate_stats["benchmark_max_drawdown"] - 0.02
    )

    latest_date = panel["Date"].max()
    deployment_fit = panel[
        panel["target_end_date"].notna()
        & (panel["target_end_date"] < latest_date)
    ].copy()
    model, medians = fit_ranker_full(
        deployment_fit,
        FEATURES,
        model.best_iteration or 100,
    )
    core_model, core_medians = fit_ranker_full(
        deployment_fit,
        CORE_FEATURES,
        core_model.best_iteration or 100,
    )
    deployment_fit_dates = int(deployment_fit["Date"].nunique())
    confidence_panel = panel[panel["Date"] <= latest_date].copy()
    confidence_panel["flow_score"] = model.predict(
        confidence_panel[FEATURES].fillna(medians)
    )
    confidence_panel["core_score"] = core_model.predict(
        confidence_panel[CORE_FEATURES].fillna(core_medians)
    )
    confidence_panel = calibrate_view_confidence(confidence_panel, validation_skill)
    latest = confidence_panel[confidence_panel["Date"] == latest_date].copy()
    latest_features = latest[FEATURES].fillna(medians)
    latest["baseline_score"] = baseline_score(latest)
    latest["unanchored_model_score"] = (
        (1 - deployed_flow_weight) * latest["core_score"].rank(pct=True)
        + deployed_flow_weight * latest["flow_score"].rank(pct=True)
    )
    latest["lightgbm_score"] = (
        (1 - STABILITY_ANCHOR_WEIGHT)
        * latest["unanchored_model_score"].rank(pct=True)
        + STABILITY_ANCHOR_WEIGHT * latest["baseline_score"].rank(pct=True)
    )
    flow_contributions = model.predict(latest_features, pred_contrib=True)
    core_raw = core_model.predict(
        latest[CORE_FEATURES].fillna(core_medians), pred_contrib=True
    )
    core_contributions = np.zeros_like(flow_contributions)
    for core_index, feature in enumerate(CORE_FEATURES):
        core_contributions[:, FEATURES.index(feature)] = core_raw[:, core_index]
    core_contributions[:, -1] = core_raw[:, -1]
    contributions = (
        (1 - deployed_flow_weight) * core_contributions
        + deployed_flow_weight * flow_contributions
    )
    positive_reasons, risk_reasons = contribution_reasons(contributions)
    latest["important_positive_factors"] = positive_reasons
    latest["important_risk_factors"] = risk_reasons
    positive_anchor = latest["baseline_score"] > 0
    negative_anchor = latest["baseline_score"] < 0
    latest.loc[positive_anchor, "important_positive_factors"] += latest.loc[
        positive_anchor, "baseline_score"
    ].map(lambda value: f"; stability anchor({value:+.3f})")
    latest.loc[negative_anchor, "important_risk_factors"] += latest.loc[
        negative_anchor, "baseline_score"
    ].map(lambda value: f"; stability anchor({value:+.3f})")
    latest = add_flow_assessment(latest)
    strong_flow = latest["flow_direction_score"] >= 0.5
    weak_flow = latest["flow_direction_score"] <= -0.5
    latest.loc[strong_flow, "important_positive_factors"] += latest.loc[
        strong_flow, "flow_direction_score"
    ].map(lambda value: f"；资金流观察:偏强({value:+.2f})")
    latest.loc[weak_flow, "important_risk_factors"] += latest.loc[
        weak_flow, "flow_direction_score"
    ].map(lambda value: f"；资金流观察:偏弱({value:+.2f})")
    latest = latest.sort_values(
        ["lightgbm_score", "Ticker"], ascending=[False, True]
    ).reset_index(drop=True)
    latest["rank"] = np.arange(1, len(latest) + 1)
    latest["composite_score"] = latest["lightgbm_score"]
    latest.to_csv(REPORT_DIR / "latest_ranking.csv", index=False)
    test.to_csv(REPORT_DIR / "test_predictions.csv", index=False)
    panel.to_csv(REPORT_DIR / "pit_daily_panel.csv", index=False)
    # LightGBM's native Windows writer cannot reliably handle non-ASCII paths.
    (MODEL_DIR / "model.txt").write_text(model.model_to_string(), encoding="utf-8")
    (MODEL_DIR / "core_model.txt").write_text(
        core_model.model_to_string(), encoding="utf-8"
    )
    medians.to_json(MODEL_DIR / "feature_medians.json", force_ascii=False, indent=2)
    core_medians.to_json(
        MODEL_DIR / "core_feature_medians.json", force_ascii=False, indent=2
    )
    (MODEL_DIR / "ensemble_config.json").write_text(
        json.dumps(
            {
                "validation_selected_flow_weight": validation_flow_weight,
                "deployed_flow_weight": deployed_flow_weight,
                "flow_challenger_status": (
                    "eligible" if flow_challenger_eligible else "blocked"
                ),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    audit = {
        "model_id": "v2_lightgbm_daily",
        "status": "eligible" if eligible else "blocked",
        "data_provider": "financial_datasets",
        "macro_data_provider": "financial_datasets_etf_proxies",
        "macro_features": MACRO_FEATURES,
        "training_scheme": "expanding_train_latest_holdout_then_full_matured_refit",
        "stability_anchor_weight": STABILITY_ANCHOR_WEIGHT,
        "lightgbm_version": lgb.__version__,
        "feature_count": len(FEATURES),
        "flow_feature_count": len(FLOW_FEATURES),
        "flow_features": FLOW_FEATURES,
        "validation_selected_flow_weight": validation_flow_weight,
        "deployed_flow_weight": deployed_flow_weight,
        "flow_challenger_status": "eligible" if flow_challenger_eligible else "blocked",
        "validation_ndcg_by_flow_weight": validation_ndcg,
        "validation_mean_rank_ic": validation_mean_rank_ic,
        "validation_confidence_skill": validation_skill,
        "confidence_method": (
            "nonnegative_rank_ic_skill+rolling_rank_stability+model_agreement+"
            "data_completeness+signal_extremity"
        ),
        "confidence_is_probability": False,
        "feature_importance_gain": {
            name: float(value)
            for name, value in sorted(
                zip(FEATURES, model.feature_importance(importance_type="gain")),
                key=lambda item: item[1],
                reverse=True,
            )
        },
        "train_dates": deployment_fit_dates,
        "selection_train_dates": len(train_dates),
        "validation_dates": len(validation_dates),
        "test_dates": len(test_dates),
        "embargo_dates": EMBARGO_DATES,
        "pit_violations": pit_violations,
        "disclosure_violations": disclosure_violations,
        "split_leakage_violations": split_leakage_violations,
        "candidate_stats": candidate_stats,
        "core_model_stats": core_stats,
        "flow_challenger_stats": challenger_stats,
        "flow_only_stats": flow_only_stats,
        "baseline_stats": baseline_stats,
        "latest_signal_date": str(latest_date.date()),
        "ranking_path": "reports/lightgbm_daily/latest_ranking.csv",
    }
    (REPORT_DIR / "audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    lines = [
        "# Financial Datasets 日频 LightGBM 审计",
        "",
        f"- 状态：{'可晋级' if eligible else '不可晋级'}",
        f"- 训练/验证/测试日期：{len(train_dates)} / {len(validation_dates)} / {len(test_dates)}",
        f"- 隔离期：{EMBARGO_DATES} 个交易日",
        f"- PIT违规：{pit_violations}",
        f"- 资金流代理因子：{len(FLOW_FEATURES)} 个（MFI、CMF、方向性成交额、异常成交量、量价相关性、Amihud冲击）",
        f"- 验证集选择的资金流权重：{validation_flow_weight:.0%}",
        f"- 实际部署资金流权重：{deployed_flow_weight:.0%}（挑战者{'通过' if flow_challenger_eligible else '未通过'}核心模型闸门）",
        f"- 验证期平均Rank IC：{validation_mean_rank_ic:.3f}",
        f"- BL观点置信度：样本外技能、排名稳定性、模型一致性与数据完整度联合校准",
        f"- 最新信号：{latest_date.date()}",
        "",
        "| Metric | Deployed | Flow challenger | Core model | Flow-only | Manual baseline | QQQ |",
        "|---|---:|---:|---:|---:|---:|---:|",
        f"| Total return | {candidate_stats['total_return']:.2%} | {challenger_stats['total_return']:.2%} | {core_stats['total_return']:.2%} | {flow_only_stats['total_return']:.2%} | {baseline_stats['total_return']:.2%} | {candidate_stats['benchmark_total_return']:.2%} |",
        f"| Sharpe | {candidate_stats['sharpe']:.3f} | {challenger_stats['sharpe']:.3f} | {core_stats['sharpe']:.3f} | {flow_only_stats['sharpe']:.3f} | {baseline_stats['sharpe']:.3f} | {candidate_stats['benchmark_sharpe']:.3f} |",
        f"| Max drawdown | {candidate_stats['max_drawdown']:.2%} | {challenger_stats['max_drawdown']:.2%} | {core_stats['max_drawdown']:.2%} | {flow_only_stats['max_drawdown']:.2%} | {baseline_stats['max_drawdown']:.2%} | {candidate_stats['benchmark_max_drawdown']:.2%} |",
        "",
        "只有状态为可晋级时，自动化才允许切换到该排名。",
    ]
    (REPORT_DIR / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(
        f"LightGBM daily status={audit['status']}; dates="
        f"{len(train_dates)}/{len(validation_dates)}/{len(test_dates)}; PIT={pit_violations}"
    )
    print(
        f"Candidate Sharpe={candidate_stats['sharpe']:.3f}, "
        f"baseline={baseline_stats['sharpe']:.3f}, maxDD={candidate_stats['max_drawdown']:.2%}"
    )


if __name__ == "__main__":
    main()
