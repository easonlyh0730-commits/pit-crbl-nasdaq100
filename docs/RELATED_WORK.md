# Related Work and Originality Boundary

This repository does **not** claim to invent Black-Litterman, LambdaRank, point-in-time backtesting, factor investing, shrinkage covariance, volatility targeting, or machine-learning-generated investment views.

Its contribution is an engineering integration of these established ideas into an auditable Nasdaq-100 research and paper-trading workflow:

- filing-date-aware QQQ membership and fundamentals;
- a five-day cross-sectional excess-return LambdaRank target;
- a separately gated OHLCV money-flow challenger;
- QQQ weights as the Black-Litterman market prior;
- validation-calibrated pairwise rank views and confidence;
- model and portfolio promotion gates;
- stale-data refusal and reason-coded paper trades.

## Closely Related Research

1. **Spears, Zohren, and Roberts (2023), _View fusion vis-à-vis a Bayesian interpretation of Black-Litterman for portfolio allocation_.**  Demonstrates machine-learning-derived views and uncertainty estimates inside a Black-Litterman framework.  
   <https://arxiv.org/abs/2301.13594>

2. **Zhao (2023), _Portfolio Construction using Black-Litterman Model and Factors_.**  Combines factor selection, multiple allocation methods, and deep-learning-generated views for Black-Litterman.  
   <https://arxiv.org/abs/2311.04475>

3. **Yang and Lu (2025), _Enhancing Black-Litterman Portfolio via Hybrid Forecasting Model Combining Multivariate Decomposition and Noise Reduction_.**  Applies forecast-generated Black-Litterman views to 20 representative Nasdaq-100 stocks.  
   <https://arxiv.org/abs/2505.01781>

4. **Sun et al. (2024), _Combining Transformer based Deep Reinforcement Learning with Black-Litterman Model for Portfolio Optimization_.**  Combines learned policies with Black-Litterman portfolio construction.  
   <https://arxiv.org/abs/2402.16609>

## Related Open-Source Software

- **LightGBM** provides the LambdaRank objective used by this project.  
  <https://github.com/microsoft/LightGBM>
- **PyPortfolioOpt** provides established Black-Litterman and portfolio-optimization implementations. This repository does not vendor its code.  
  <https://github.com/PyPortfolio/PyPortfolioOpt>
- **skfolio** provides Black-Litterman, factor models, risk optimization, and purged cross-validation tools. This repository does not vendor its code.  
  <https://github.com/skfolio/skfolio>
- **Riskfolio-Lib** includes factor Black-Litterman and many portfolio risk measures. This repository does not vendor its code.  
  <https://github.com/dcajasn/Riskfolio-Lib>
- **StockMachina** is another open-source trading stack emphasizing point-in-time data and leakage controls.  
  <https://github.com/StockMachina/StockMachina>

## What Is Different Here

No individual component is unique. The narrower combination appears less common: a QQQ-specific PIT constituent universe, five-day relative-return LambdaRank, out-of-sample confidence calibration, non-redundant high-versus-low rank BL views, asymmetric money-flow vetoes, regime-adaptive `tau`, and independent gates before paper trading.

That statement is a scoped comparison, not a claim that no similar private or public implementation exists.

## Attribution Policy

- Do not copy source code, notebooks, charts, or prose from another project without following its license and preserving required notices.
- Cite research that materially informs model design.
- Clearly separate established methods from repository-specific implementation choices.
- Record the origin and license of any future contributed code.
