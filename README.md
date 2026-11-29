# merton_dd

Merton distance-to-default for a single ticker, using SEC XBRL statements, Yahoo Finance prices and a local PostgreSQL database.

## Run

```bash
pip install -r requirements.txt
python -m merton_dd        # or: python main.py
```

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

| File | What it checks |
|---|---|
| `tests/test_merton.py` | the solver recovers known asset values/volatilities; default probabilities |
| `tests/test_volatility.py` | annualized volatility on prices with known answers |
| `tests/test_sec.py` | SEC parsing: tag fallbacks, 10-K/10-Q filtering, year cutoff, gap filling (fake data, no network) |
| `tests/test_market.py` | next-trading-day prices and back-filled yields (fake yfinance, no network) |
| `tests/test_pipeline.py` | a full run against Postgres; every value lands on the right date even with id gaps and deleted rows |

The pipeline tests need Postgres running and use a separate database, `fin_data_test` (created automatically; override with `TEST_DB_NAME`). They never touch `fin_data`, and they skip if Postgres isn't reachable. Everything else runs anywhere in a couple of seconds.

## Configuration

Database settings come from environment variables (`DB_NAME`, `DB_USER`, `DB_PASSWORD`, `DB_HOST`, `DB_PORT`, `SEC_USER_AGENT`) with the old values as defaults — see `merton_dd/config.py`.

## Layout

```
merton_dd/
├── config.py              DB + SEC settings (env-overridable)
├── cli.py                 prompts for ticker/years, runs the pipeline, plots
├── __main__.py            enables `python -m merton_dd`
├── pipeline.py            the end-to-end run, step by step
├── plotting.py            terminal plot of default probabilities
├── data/
│   ├── sec.py             EDGAR fetch + parsing into per-period rows
│   ├── sec_tags.py        XBRL tag fallbacks (edit this to add tags)
│   ├── market.py          prices, Treasury yields (yfinance)
│   └── trading_calendar.py NYSE trading-day helpers
├── db/
│   ├── connection.py      one connect() + a transaction() context manager
│   ├── statements.py      statement tables: clear, insert, date alignment
│   └── calc.py            calc table: write a column, default point, market cap, DD
└── models/
    ├── merton.py          solve_merton, default_probabilities
    └── volatility.py      annualized equity volatility
```

## Renamed functions

| Old (`main.py`) | New |
|---|---|
| `get_comp_fin` | `data.sec.get_company_financials` |
| `get_closing_prices_list` | `data.market.get_closing_prices` |
| `get_treasury_yield_list_fast` | `data.market.get_treasury_yields` |
| `get_last_nyse_open_date` | `data.trading_calendar.get_last_nyse_close_date` |
| `calculate_equity_volatility` | `models.volatility.annualized_volatility` |
| `get_probabilities` | `models.merton.default_probabilities` |
| `cleardatabase` | `db.statements.clear_database` |
| `insert_multiple_statements` | `db.statements.insert_statements` |
| `copy_dates` | `db.statements.build_calc_rows` |
| `insert_into_db` | `db.calc.write_column` |
| `find_default_point` | `db.calc.compute_default_points` |
| `copy_cap` | `db.calc.compute_market_caps` |
| `removeBadData` | `db.calc.remove_rows_without_default_point` |
| `calc_dd` | `db.calc.compute_distance_to_default` |

Removed as unused: `tracked_get` / `total_bytes` (nothing called it, so the "Total downloaded" line always printed 0), and the `sec_api`, `os`, `re`, `ast` imports.

## How values stay on the right row

Every table is keyed by `statement_date`. `calc` has one row per valuation date (its primary key) and a `filing_date` column naming the SEC filing whose figures it uses; `filing_date` is a foreign key to all three statement tables, so Postgres rejects a row whose filing isn't in every statement.

Nothing is ever matched up by list position or by surrogate `id`. `build_calc_rows()` returns the valuation dates, `write_column()` takes `(statement_date, value)` pairs, and the Merton solver reads its inputs straight from `calc` (with their dates) after bad rows are removed. Rows missing an input are skipped instead of crashing the solver.

## Fixed bugs (from the original `main.py`)

1. Market caps were read with `SELECT DISTINCT` and no `ORDER BY`, so they could come back in any order and duplicates were dropped.
2. Values were written to `calc` by list position (1, 2, 3…) rather than by `id`. Once ids had gaps, values landed on the wrong dates or were lost. Bad rows were also deleted *after* solving, so the solver ran on them.

## Worth knowing

The latest-trading-day row in `calc` has no filing of its own: its `filing_date` is the most recent filing, so it uses that quarter's share count and default point with the current share price. The statement tables only ever hold real SEC filings.

If your Docker database was created with the old schema, recreate it so `schema.sql` runs again: `docker compose down -v && docker compose up -d db` (this wipes the volume; the app clears its tables on every run anyway).
