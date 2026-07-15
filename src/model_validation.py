from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


MIN_PROMOTION_REBALANCES = 60
MIN_UNTOUCHED_TEST_REBALANCES = 12


@dataclass(frozen=True)
class WalkForwardSplit:
    train_dates: pd.DatetimeIndex
    validation_dates: pd.DatetimeIndex
    test_dates: pd.DatetimeIndex


def purged_walk_forward_splits(
    dates: pd.Series | pd.DatetimeIndex,
    min_train_periods: int = 36,
    validation_periods: int = 12,
    test_periods: int = 6,
    embargo_periods: int = 1,
) -> list[WalkForwardSplit]:
    unique = pd.DatetimeIndex(pd.to_datetime(dates).drop_duplicates()).sort_values()
    splits = []
    cursor = min_train_periods
    while cursor + embargo_periods + validation_periods + embargo_periods + test_periods <= len(
        unique
    ):
        validation_start = cursor + embargo_periods
        test_start = validation_start + validation_periods + embargo_periods
        splits.append(
            WalkForwardSplit(
                train_dates=unique[:cursor],
                validation_dates=unique[
                    validation_start : validation_start + validation_periods
                ],
                test_dates=unique[test_start : test_start + test_periods],
            )
        )
        cursor += test_periods
    return splits


def rank_ic(frame: pd.DataFrame, prediction: str, target: str, date: str) -> pd.Series:
    def cross_section(group: pd.DataFrame) -> float:
        valid = group[[prediction, target]].dropna()
        if len(valid) < 5:
            return np.nan
        return float(valid[prediction].rank().corr(valid[target].rank()))

    return frame.groupby(date, observed=True).apply(cross_section, include_groups=False)


def promotion_gate(
    rebalance_count: int,
    untouched_test_count: int,
    pit_violations: int,
    candidate_sharpe: float | None = None,
    champion_sharpe: float | None = None,
    candidate_max_drawdown: float | None = None,
    champion_max_drawdown: float | None = None,
) -> dict[str, object]:
    reasons = []
    if rebalance_count < MIN_PROMOTION_REBALANCES:
        reasons.append(
            f"需要至少 {MIN_PROMOTION_REBALANCES} 次调仓，当前只有 {rebalance_count} 次"
        )
    if untouched_test_count < MIN_UNTOUCHED_TEST_REBALANCES:
        reasons.append(
            f"需要至少 {MIN_UNTOUCHED_TEST_REBALANCES} 次未参与调参的测试调仓，当前只有 {untouched_test_count} 次"
        )
    if pit_violations:
        reasons.append(f"存在 {pit_violations} 条 point-in-time 违规")
    if candidate_sharpe is not None and champion_sharpe is not None:
        if candidate_sharpe < champion_sharpe + 0.10:
            reasons.append("候选模型 Sharpe 未比冠军模型高至少 0.10")
    if candidate_max_drawdown is not None and champion_max_drawdown is not None:
        if candidate_max_drawdown < champion_max_drawdown - 0.02:
            reasons.append("候选模型最大回撤恶化超过 2 个百分点")
    return {"eligible": not reasons, "reasons": reasons}
