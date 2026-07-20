# Model Card

## Model Name

Nasdaq-100 PIT Multi-Factor LambdaRank with Black-Litterman Portfolio Construction

## Intended Use

- Quantitative research and education
- Cross-sectional ranking of QQQ constituents
- Auditable paper-trading experiments
- Research on risk-constrained portfolio construction

The model is not intended for autonomous live trading, personalized investment advice, guaranteed return generation, or use without independent validation.

## Prediction Target

For each eligible QQQ constituent on signal date `t`:

```text
stock return from t to t+5 - QQQ return from t to t+5
```

The target is converted into cross-sectional relevance levels and optimized by LightGBM LambdaRank.

## Feature Groups

| Group | Examples |
|---|---|
| Momentum | 5/21/63/126-day returns, relative strength |
| Trend | 20/60-day moving-average relationship |
| Risk | 20/60-day volatility, downside volatility, drawdown, Beta |
| Liquidity | 20-day dollar volume, Amihud price impact |
| Money-flow proxies | Signed dollar flow, MFI, CMF, abnormal volume, volume-price correlation |
| Market state | QQQ momentum and volatility |
| Macro-policy proxies | QQQ, HYG, UUP and TLT stress; stock stress resilience |
| Fundamentals | Value, quality, growth |
| Index context | Point-in-time QQQ weight |

## Time and Leakage Controls

- QQQ holdings become available only after their filing/effective date.
- Financial snapshots become available only after filing date.
- Features use completed daily bars only.
- The target horizon is five trading days.
- A five-trading-day embargo separates train, validation, and test sets.
- The selection split expands as history grows; after evaluation, deployment is refit on every matured PIT label.
- Promotion requires at least 60 train dates, zero recorded PIT violations, nonnegative excess return and information ratio, and benchmark-aware drawdown controls.

## Money-Flow Challenger

Daily OHLCV money-flow proxies are evaluated in a separate challenger layer. Their weight is selected on validation data and promoted only if independent test risk/return constraints pass. A blocked challenger may still produce monitoring labels but cannot silently change production ranking.

These features do not represent true trade classification, order-book imbalance, dark-pool flow, or ETF creation/redemption flow.

## Confidence-Calibrated Relative Black-Litterman Layer

- Market prior: normalized QQQ constituent weights
- Prior returns: risk aversion multiplied by shrinkage covariance and market weights
- Views: non-redundant high-rank versus low-rank stock pairs, aligned with LambdaRank's relative objective
- Confidence: nonnegative validation Rank IC skill, rolling rank stability, core/challenger agreement, feature completeness, and signal extremity; it is not a probability
- Money-flow veto: weak flow reduces confidence; only extreme weakness lowers the hard cap and preserves extra cash
- Prior uncertainty: regime-adaptive `tau` based on QQQ volatility and mean calibrated confidence
- Constraints: long-only, 12% per-name cap, target volatility, dynamic cash, turnover penalty, and equal-weight blending

The output includes market weight, prior return, active relative view, confidence components, dynamic `tau`, flow veto, posterior return, position cap, and target weight.

## Evaluation Snapshot

The current documentation reports one 30-trading-day weekly-rebalanced holdout. It is too short to establish persistent alpha or statistical novelty. The ranking produced positive excess return, but its drawdown failed the predefined risk gate. The BL portfolio passed the cash-scaled QQQ comparison but remains blocked because the upstream model is blocked.

## Known Limitations

- Short PIT history and small cross-section
- Survivorship and coverage risks if constituent history is incomplete
- Daily money-flow proxies rather than transaction-level flow
- Simplified transaction-cost and execution assumptions
- No sector-neutrality constraint in the current optimizer
- Results may be sensitive to market regime and data-provider coverage
- Cash allocation is a material contributor to lower realized volatility

## Required Monitoring

- Data freshness and provider provenance
- PIT and split-leakage violations
- Feature drift and missingness
- Ranking turnover and concentration
- Realized versus target volatility
- Drawdown, transaction costs, and cash allocation
- Champion/challenger status for flow and portfolio layers

## Disclaimer

This software and model documentation are provided for research and educational purposes only. They are not financial advice, a solicitation, or a guarantee of performance.
