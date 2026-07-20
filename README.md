# Nasdaq-100 PIT Multi-Factor + Black-Litterman

[English summary](#english-summary) | [模型卡](MODEL_CARD.md) | [相关工作与原创边界](docs/RELATED_WORK.md) | [数据格式](docs/DATA_SCHEMA.md)

一个面向 Nasdaq-100 的开源量化研究与模拟交易框架。项目使用 Point-in-Time 基本面、价格与风险因子、LightGBM LambdaRank 和 Black-Litterman 组合优化，对 QQQ 成分股未来 5 个交易日相对 QQQ 的超额收益进行排序，并构建风险受控的多头组合。

> 本项目仅用于研究、教学和模拟交易，不构成投资建议，也不承诺未来收益。仓库不包含 API Key、商业数据、真实账户信息或可执行的券商接口。

## 核心特性

- **Point-in-Time 数据纪律**：成分与财务数据只能在披露日之后进入特征。
- **横截面机器学习排序**：使用 LightGBM LambdaRank，而非简单涨跌分类。
- **25 个量化因子**：价值、质量、成长、动量、趋势、低波动、回撤、Beta、流动性、QQQ 市场状态和资金流代理。
- **资金流观察层**：MFI、CMF、方向性成交额、异常成交量、量价相关性与 Amihud 冲击。
- **严格时间切分**：60 个训练日、20 个验证日、5 日 embargo 和独立测试期。
- **置信度校准相对观点 BL**：QQQ 权重形成市场先验，LambdaRank 高低排名形成成对观点。
- **市场状态自适应**：验证 Rank IC、排名稳定性、模型一致性和完整度校准置信度，QQQ 波动驱动动态 `tau`。
- **资金流风险否决**：偏弱资金流降低置信度，只有极端偏弱才触发硬上限和现金保留。
- **风险约束**：协方差收缩、单股上限、动态现金、目标波动和换手惩罚。
- **可审计模拟交易**：保存目标权重、买卖数量、成交价、因子贡献和交易原因。
- **晋级闸门**：模型、资金流挑战层和组合优化器不能绕过独立风险验证。

## 模型流程

```mermaid
flowchart LR
    A["PIT QQQ holdings"] --> D["Daily cross-section"]
    B["PIT fundamentals"] --> D
    C["Completed OHLCV bars"] --> D
    D --> E["25 factors"]
    E --> F["LightGBM LambdaRank"]
    F --> G["5-day excess-return ranking"]
    A --> H["QQQ market prior"]
    G --> I["Views and confidence"]
    H --> J["Black-Litterman posterior"]
    I --> J
    J --> K["Risk-constrained weights"]
    K --> L["Audited paper trading"]
```

## Black-Litterman 设计

1. QQQ 成分权重作为市场组合权重。
2. 收缩协方差与风险厌恶系数生成市场隐含均衡收益。
3. LightGBM 高排名股票与低排名股票组成非冗余的成对相对观点。
4. 使用非负验证期 Rank IC、20 日排名稳定性、核心/挑战模型一致性、数据完整度和信号极值程度构造观点置信度分数；该分数不是概率。
5. 资金流偏弱只削减置信度；极端偏弱才降低单股上限并把释放权重保留为现金。
6. `tau` 根据 QQQ 年化波动与组合平均置信度动态调整，高风险时更依赖市场先验。
7. 使用 70% 机器学习排序与 30% 稳健成长因子锚，并在 12% 基础单股上限、动态现金、13% 波动目标和换手惩罚下求解多头权重。
8. 预测和回测均采用 5 个交易日持有周期；每日估值，但仅按周调仓。

每次组合生成都保存市场权重、先验收益、主动相对观点、置信度组成、动态 `tau`、资金流否决、后验收益与目标权重。

## 研究快照

以下是重新加固后 30 个测试交易日的开发快照，不应解释为长期业绩。模型和 BL 组合当前均为 `blocked`，不会触发新调仓：

| 指标 | 稳健锚选股 | 校准相对观点 BL | 现金缩放 QQQ | 稳健优化 |
|---|---:|---:|---:|---:|
| 总收益 | 0.50% | -0.25% | -2.70% | -0.06% |
| 年化波动 | - | 31.49% | 22.28% | 31.91% |
| Sharpe | 0.361 | 0.091 | -0.921 | 0.145 |
| 最大回撤 | -12.97% | -6.16% | -6.12% | -6.38% |
| 平均换手 | 10.83% | 10.14% | 0.00% | 9.91% |

选股层虽然取得正超额收益，但最大回撤未通过预设风险门槛；BL 层通过了现金缩放 QQQ 比较，却因上游模型被阻止而不能部署。更长 PIT 历史、行业中性约束和持续模拟交易仍是必要验证。

## 安装

```bash
python -m venv .venv
```

Windows PowerShell：

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt -r requirements-ml.txt
python verify_lightgbm.py
```

macOS / Linux：

```bash
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt -r requirements-ml.txt
python verify_lightgbm.py
```

## 数据准备

本仓库不分发 Financial Datasets 或其他商业供应商的数据。请按照 [数据格式](docs/DATA_SCHEMA.md) 将自己有权使用的数据导出到：

```text
data/connectors/financial_datasets/
```

核心代码只读取本地 CSV，不读取仓库中的 API Key。不要提交 `.env`、原始行情、财务快照或模拟账户日志。

## 运行

```bash
# 1. 训练日频 PIT LambdaRank
python run_lightgbm_daily.py

# 2. 验证 BL、稳健优化与等权组合
python run_portfolio_validation.py

# 3. 初始化本地模拟配置和状态后进行安全试跑
python run_paper_trading.py --trade-date YYYY-MM-DD --dry-run

# 4. 更新监控报告
python run_model_monitor.py
```

先将 `config/paper_trading.example.json` 和 `config/state.example.json` 分别复制到本地的 `data/paper_trading/config.json` 与 `state.json`。这些实际状态文件被 `.gitignore` 排除。

## 安全发布

发布前运行：

```bash
python scripts/security_scan.py
python -m unittest discover -s tests -v
```

扫描范围包括常见 API Key、Bearer Token、密码、个人 Windows 路径、邮箱以及不应提交的数据目录。详细规则见 [SECURITY.md](SECURITY.md)。

## 项目边界

- 资金流指标是日线 OHLCV 代理，不是逐笔主动买卖、暗池或订单簿资金流。
- 组合只做多，不包含融资、期权或真实券商下单。
- 固定滑点是简化假设，不能替代真实点差和市场冲击模型。
- 当前样本较短，任何超额收益指标都可能不稳定。
- 使用者负责确认数据授权、交易规则、税务与监管要求。

## English Summary

An open-source Nasdaq-100 quantitative research and paper-trading framework combining point-in-time fundamentals, 27 factors, LightGBM LambdaRank, a 30% stable-growth anchor, and confidence-calibrated relative-view Black-Litterman allocation. Financial Datasets ETF proxies provide macro-policy stress and stock resilience features. The current research gates are blocked, so the framework permits mark-to-market updates but no new rebalancing.

No credentials, licensed datasets, brokerage integrations, personal account state, or trained model artifacts are included. Research and educational use only.

## One-Month Public Paper-Trading Experiment

From July 15 through August 14, 2026, this repository publishes an allowlisted
snapshot for each US trading session that passes the data and model promotion gates.
The experiment starts with USD 100,000 and permits at most 20 simulated trades per day.

See [`results/latest.md`](results/latest.md) for the latest account result and
[`results/equity_curve.csv`](results/equity_curve.csv) for the public performance series.
The exporter intentionally excludes API credentials, licensed datasets, full price
history, trained models, and local paper-account state.

## License

[MIT](LICENSE)
