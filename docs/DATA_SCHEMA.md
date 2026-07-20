# Data Schema

The repository does not include provider data. Export data you are licensed to use into the paths below.

## Daily Prices

Path: `data/connectors/financial_datasets/prices/{TICKER}.csv`

```csv
Date,Open,High,Low,Close,Adj Close,Volume
```

Use completed daily bars only. `Date` must be `YYYY-MM-DD`.

The macro-policy stress layer requires Financial Datasets daily histories for
`QQQ`, `HYG`, `UUP`, and `TLT` in the same directory. These proxies represent
equity stress, credit stress, US-dollar pressure, and duration stress. Raw files
from unapproved providers must not be substituted.

## Point-in-Time QQQ Holdings

Path: `data/connectors/financial_datasets/qqq_holdings_pit.csv`

```csv
as_of,filing_date,Ticker,Name,Weight
```

`filing_date` is the first date on which the snapshot was publicly available. Do not backfill a recent constituent list into older dates.

## Point-in-Time Fundamentals

Path: `data/connectors/financial_datasets/fundamentals_ttm_pit.csv`

Required identifiers:

```csv
ticker,report_period,filing_date
```

The current feature builder also expects the financial metric columns referenced by `build_fundamental_scores()` in `run_financial_datasets_multifactor.py`. Keep the original numeric column names and preserve every historical filing snapshot.

## Recent Completed Bars

Path: `data/connectors/financial_datasets/recent_prices.csv`

```csv
Ticker,Date,Open,High,Low,Close,Adj Close,Volume,Source
```

`ingest_recent_prices.py` rejects bars dated on or after the requested trade date.

## Executable Paper Price Snapshot

Path: `data/connectors/financial_datasets/live_prices.csv`

```csv
Ticker,Price,Timestamp,Source
```

`Timestamp` must map to the current New York trade date. `Source` must identify the configured provider. Missing or stale executable prices stop paper trading.

## Data Licensing

Financial Datasets and other vendors may restrict redistribution. Keep downloaded data outside Git and verify your agreement before publishing derived artifacts.
