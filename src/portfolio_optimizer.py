from __future__ import annotations

import numpy as np
import pandas as pd


def project_capped_simplex(values: np.ndarray, total: float, cap: float) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if total < 0 or cap <= 0 or cap * len(values) + 1e-12 < total:
        raise ValueError("Infeasible capped-simplex constraints.")
    low = float(values.min() - cap)
    high = float(values.max())
    for _ in range(100):
        midpoint = (low + high) / 2
        projected = np.clip(values - midpoint, 0.0, cap)
        if projected.sum() > total:
            low = midpoint
        else:
            high = midpoint
    projected = np.clip(values - high, 0.0, cap)
    if projected.sum() > 0:
        projected *= total / projected.sum()
    return projected


def project_variable_capped_simplex(
    values: np.ndarray, total: float, caps: np.ndarray
) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    caps = np.asarray(caps, dtype=float)
    if (
        total < 0
        or len(values) != len(caps)
        or np.any(caps <= 0)
        or caps.sum() + 1e-12 < total
    ):
        raise ValueError("Infeasible variable capped-simplex constraints.")
    low = float(np.min(values - caps))
    high = float(np.max(values))
    for _ in range(150):
        midpoint = (low + high) / 2
        projected = np.clip(values - midpoint, 0.0, caps)
        if projected.sum() > total:
            low = midpoint
        else:
            high = midpoint
    return np.clip(values - high, 0.0, caps)


def shrink_covariance(returns: pd.DataFrame, shrinkage: float = 0.50) -> np.ndarray:
    clean = returns.fillna(0.0)
    sample = clean.cov().to_numpy(dtype=float) * 252
    diagonal = np.diag(np.diag(sample))
    covariance = (1 - shrinkage) * sample + shrinkage * diagonal
    return covariance + np.eye(len(covariance)) * 1e-6


def optimize_long_only(
    alpha: pd.Series,
    returns: pd.DataFrame,
    previous_weights: pd.Series | None = None,
    invested_fraction: float = 0.95,
    max_weight: float = 0.10,
    risk_aversion: float = 5.0,
    alpha_scale: float = 0.04,
    turnover_penalty: float = 0.004,
    covariance_shrinkage: float = 0.50,
) -> pd.Series:
    tickers = list(alpha.index)
    covariance = shrink_covariance(
        returns.reindex(columns=tickers), covariance_shrinkage
    )
    score = alpha.replace([np.inf, -np.inf], np.nan).fillna(alpha.median()).to_numpy(float)
    score_std = score.std()
    score = (score - score.mean()) / (score_std if score_std > 0 else 1.0)
    expected_alpha = score * alpha_scale
    previous = (
        previous_weights.reindex(tickers).fillna(0.0).to_numpy(float)
        if previous_weights is not None
        else np.full(len(tickers), invested_fraction / len(tickers))
    )
    previous = project_capped_simplex(previous, invested_fraction, max_weight)
    weights = previous.copy()
    lipschitz = 2 * risk_aversion * max(float(np.linalg.eigvalsh(covariance).max()), 1e-6)
    step = min(0.5, 1 / lipschitz)
    for _ in range(500):
        gradient = 2 * risk_aversion * covariance @ weights - expected_alpha
        candidate = weights - step * gradient
        delta = candidate - previous
        candidate = previous + np.sign(delta) * np.maximum(
            np.abs(delta) - step * turnover_penalty, 0.0
        )
        updated = project_capped_simplex(candidate, invested_fraction, max_weight)
        if np.max(np.abs(updated - weights)) < 1e-9:
            weights = updated
            break
        weights = updated
    return pd.Series(weights, index=tickers, name="target_weight")


def optimize_stable_long_only(
    alpha: pd.Series,
    returns: pd.DataFrame,
    previous_weights: pd.Series | None = None,
    max_invested_fraction: float = 0.90,
    min_invested_fraction: float = 0.65,
    max_weight: float = 0.12,
    target_volatility: float = 0.13,
    risk_aversion: float = 12.0,
    alpha_scale: float = 0.015,
    turnover_penalty: float = 0.008,
    equal_weight_blend: float = 0.35,
    shrinkage: float = 0.70,
) -> pd.Series:
    if not 0 <= min_invested_fraction <= max_invested_fraction <= 1:
        raise ValueError("Invalid invested-fraction limits.")
    if max_weight * len(alpha) < max_invested_fraction - 1e-12:
        raise ValueError("Position cap is infeasible for the selected portfolio.")
    if not 0 <= equal_weight_blend <= 1:
        raise ValueError("equal_weight_blend must be between zero and one.")

    optimized = optimize_long_only(
        alpha,
        returns,
        previous_weights,
        invested_fraction=max_invested_fraction,
        max_weight=max_weight,
        risk_aversion=risk_aversion,
        alpha_scale=alpha_scale,
        turnover_penalty=turnover_penalty,
        covariance_shrinkage=shrinkage,
    )
    equal = pd.Series(
        max_invested_fraction / len(alpha), index=alpha.index, dtype=float
    )
    weights = (1 - equal_weight_blend) * optimized + equal_weight_blend * equal

    covariance = shrink_covariance(returns.reindex(columns=alpha.index), shrinkage)
    estimated_volatility = float(
        np.sqrt(max(weights.to_numpy() @ covariance @ weights.to_numpy(), 0.0))
    )
    scale = (
        min(1.0, target_volatility / estimated_volatility)
        if estimated_volatility > 0
        else 1.0
    )
    minimum_scale = min_invested_fraction / max_invested_fraction
    weights *= max(scale, minimum_scale)
    weights.name = "target_weight"
    weights.attrs["estimated_volatility_before_scaling"] = estimated_volatility
    weights.attrs["estimated_volatility"] = estimated_volatility * max(scale, minimum_scale)
    weights.attrs["invested_fraction"] = float(weights.sum())
    return weights


def black_litterman_posterior(
    covariance: pd.DataFrame,
    market_weights: pd.Series,
    model_scores: pd.Series,
    confidence: pd.Series | None = None,
    risk_aversion: float = 3.0,
    tau: float = 0.05,
    view_scale: float = 0.04,
    relative_views: bool = True,
) -> pd.DataFrame:
    tickers = list(model_scores.index)
    sigma = covariance.reindex(index=tickers, columns=tickers).to_numpy(float)
    market = market_weights.reindex(tickers).fillna(0.0).clip(lower=0.0)
    market = market / market.sum() if market.sum() > 0 else market + 1 / len(market)
    scores = model_scores.reindex(tickers).replace([np.inf, -np.inf], np.nan)
    scores = scores.fillna(scores.median()).to_numpy(float)
    score_std = scores.std()
    standardized = (scores - scores.mean()) / (score_std if score_std > 0 else 1.0)
    if confidence is None:
        ranks = pd.Series(scores, index=tickers).rank(pct=True).to_numpy(float)
        confidence_values = 0.50 + 0.25 * ranks
    else:
        confidence_values = confidence.reindex(tickers).fillna(0.55).to_numpy(float)
    confidence_values = np.clip(confidence_values, 0.05, 0.95)

    prior = risk_aversion * sigma @ market.to_numpy(float)
    active_views = standardized * view_scale
    if relative_views:
        order = np.argsort(-standardized)
        pairs = [(order[index], order[-(index + 1)]) for index in range(len(tickers) // 2)]
        pick_matrix = np.zeros((len(pairs), len(tickers)))
        pair_confidence = np.zeros(len(pairs))
        pair_active_views = np.zeros(len(pairs))
        for row, (winner, loser) in enumerate(pairs):
            pick_matrix[row, winner] = 1.0
            pick_matrix[row, loser] = -1.0
            pair_confidence[row] = np.sqrt(
                confidence_values[winner] * confidence_values[loser]
            )
            pair_active_views[row] = active_views[winner] - active_views[loser]
        views = pick_matrix @ prior + pair_active_views
        omega_confidence = pair_confidence
    else:
        pick_matrix = np.eye(len(tickers))
        views = prior + active_views
        omega_confidence = confidence_values
    view_variance = np.diag(pick_matrix @ (tau * sigma) @ pick_matrix.T)
    omega = np.diag(
        np.maximum(
            view_variance * (1 - omega_confidence) / omega_confidence,
            1e-8,
        )
    )
    prior_precision = np.linalg.pinv(tau * sigma)
    view_precision = np.linalg.pinv(omega)
    posterior_covariance = np.linalg.pinv(
        prior_precision + pick_matrix.T @ view_precision @ pick_matrix
    )
    posterior = posterior_covariance @ (
        prior_precision @ prior + pick_matrix.T @ view_precision @ views
    )
    return pd.DataFrame(
        {
            "market_weight": market.to_numpy(float),
            "prior_return": prior,
            "model_view": prior + active_views,
            "active_relative_view": active_views,
            "confidence": confidence_values,
            "posterior_return": posterior,
        },
        index=tickers,
    )


def optimize_black_litterman_long_only(
    model_scores: pd.Series,
    market_weights: pd.Series,
    returns: pd.DataFrame,
    previous_weights: pd.Series | None = None,
    confidence: pd.Series | None = None,
    position_caps: pd.Series | None = None,
    max_invested_fraction: float = 0.90,
    min_invested_fraction: float = 0.65,
    max_weight: float = 0.12,
    target_volatility: float = 0.13,
    equilibrium_risk_aversion: float = 3.0,
    portfolio_risk_aversion: float = 8.0,
    tau: float = 0.05,
    view_scale: float = 0.04,
    relative_views: bool = True,
    turnover_penalty: float = 0.008,
    equal_weight_blend: float = 0.25,
    shrinkage: float = 0.70,
) -> tuple[pd.Series, pd.DataFrame]:
    tickers = list(model_scores.index)
    caps = (
        position_caps.reindex(tickers)
        .fillna(max_weight)
        .clip(lower=0.01, upper=max_weight)
        .to_numpy(float)
        if position_caps is not None
        else np.full(len(tickers), max_weight)
    )
    veto_cash_reserve = float(np.maximum(max_weight - caps, 0.0).sum())
    effective_invested_fraction = min(
        max(max_invested_fraction - veto_cash_reserve, 0.0), float(caps.sum())
    )
    effective_minimum = min(min_invested_fraction, effective_invested_fraction)
    if caps.sum() < effective_minimum - 1e-12:
        raise ValueError("Position cap is infeasible for the selected portfolio.")
    covariance_values = shrink_covariance(
        returns.reindex(columns=tickers), shrinkage
    )
    covariance = pd.DataFrame(
        covariance_values, index=tickers, columns=tickers
    )
    posterior = black_litterman_posterior(
        covariance,
        market_weights,
        model_scores,
        confidence=confidence,
        risk_aversion=equilibrium_risk_aversion,
        tau=tau,
        view_scale=view_scale,
        relative_views=relative_views,
    )
    previous = (
        previous_weights.reindex(tickers).fillna(0.0).to_numpy(float)
        if previous_weights is not None
        else np.full(len(tickers), effective_invested_fraction / len(tickers))
    )
    previous = project_variable_capped_simplex(
        previous, effective_invested_fraction, caps
    )
    weights = previous.copy()
    sigma = covariance.to_numpy(float)
    expected = posterior["posterior_return"].to_numpy(float)
    lipschitz = 2 * portfolio_risk_aversion * max(
        float(np.linalg.eigvalsh(sigma).max()), 1e-6
    )
    step = min(0.5, 1 / lipschitz)
    for _ in range(500):
        gradient = 2 * portfolio_risk_aversion * sigma @ weights - expected
        candidate = weights - step * gradient
        delta = candidate - previous
        candidate = previous + np.sign(delta) * np.maximum(
            np.abs(delta) - step * turnover_penalty, 0.0
        )
        updated = project_variable_capped_simplex(
            candidate, effective_invested_fraction, caps
        )
        if np.max(np.abs(updated - weights)) < 1e-9:
            weights = updated
            break
        weights = updated

    equal = project_variable_capped_simplex(
        np.full(len(tickers), effective_invested_fraction / len(tickers)),
        effective_invested_fraction,
        caps,
    )
    weights = (1 - equal_weight_blend) * weights + equal_weight_blend * equal
    weights = project_variable_capped_simplex(
        weights, effective_invested_fraction, caps
    )
    estimated_volatility = float(np.sqrt(max(weights @ sigma @ weights, 0.0)))
    scale = (
        min(1.0, target_volatility / estimated_volatility)
        if estimated_volatility > 0
        else 1.0
    )
    scale = max(scale, effective_minimum / effective_invested_fraction)
    output = pd.Series(weights * scale, index=tickers, name="target_weight")
    output.attrs["estimated_volatility_before_scaling"] = estimated_volatility
    output.attrs["estimated_volatility"] = estimated_volatility * scale
    output.attrs["invested_fraction"] = float(output.sum())
    output.attrs["effective_max_invested_fraction"] = effective_invested_fraction
    output.attrs["flow_veto_cash_reserve"] = veto_cash_reserve
    posterior["target_weight"] = output
    posterior["position_cap"] = caps
    return output, posterior


def build_rebalance_weights(
    scores: pd.DataFrame,
    returns: pd.DataFrame,
    score_column: str = "enhanced_score",
    rank_column: str = "enhanced_rank",
    top_n: int = 12,
    invested_fraction: float = 0.95,
    max_weight: float = 0.10,
) -> pd.DataFrame:
    rows = []
    previous = pd.Series(dtype=float)
    for date, cross_section in scores.groupby("rebalance_date", sort=True):
        selected = cross_section.nsmallest(top_n, rank_column).set_index("Ticker")
        history = returns.loc[returns.index <= pd.Timestamp(date)].tail(252)
        weights = optimize_long_only(
            selected[score_column],
            history,
            previous,
            invested_fraction=invested_fraction,
            max_weight=max_weight,
        )
        rows.append(pd.DataFrame({"rebalance_date": date, "Ticker": weights.index, "weight": weights.values}))
        previous = weights
    long = pd.concat(rows, ignore_index=True)
    return long.pivot(index="rebalance_date", columns="Ticker", values="weight").fillna(0.0)
