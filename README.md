# merton_dd

Merton and Black–Cox distance-to-default for a single ticker, side by side, using SEC XBRL statements, Yahoo Finance prices and a local PostgreSQL database.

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
| `tests/test_debt_structure.py` | 10-K lookup and text extraction, the Claude request and its failure modes (fake EDGAR and client, no network, no cost) |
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
├── plotting.py            labelled chart + comparison table of both models
├── data/
│   ├── sec.py             EDGAR fetch + parsing into per-period rows
│   ├── sec_tags.py        XBRL tag fallbacks (edit this to add tags)
│   ├── debt_structure.py  latest 10-K → Claude → debt maturities + short-term funding
│   ├── market.py          prices, Treasury yields (yfinance)
│   └── trading_calendar.py NYSE trading-day helpers
├── db/
│   ├── connection.py      one connect() + a transaction() context manager
│   ├── statements.py      statement tables: clear, insert, date alignment
│   ├── calc.py            calc table: write a column, default point, market cap, DD
│   └── debt.py            debt_structure table + DebtStructure (maturity schedule)
└── models/
    ├── merton.py          Merton + Black–Cox: solvers, default probabilities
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

## Two models

Every run solves both models on the same inputs (market cap, equity volatility, default point, risk-free rate) and shows them on one labelled chart plus a table:

- **Merton**: the firm defaults only if assets are below the default point at the 1-year horizon. Columns `market_val_assets`, `asset_vol`, `distance_to_default`, `dtd_value`.
- **Black–Cox**: the firm defaults the first time assets touch the default point (the barrier), at any time before the horizon. Columns `bc_market_val_assets`, `bc_asset_vol`, `bc_distance_to_default`, `bc_default_prob`. The barrier and the debt face value are both the default point.

Both PDs are risk-neutral (asset drift = r). Black–Cox's PD is never below Merton's for the same firm. PDs are stored to 4 dp, so very safe firms show 0.0000 for both; the distance-to-default columns still show the difference.

An existing database needs the four Black–Cox columns. Either recreate it (`docker compose down -v`), or add them in place:

```sql
ALTER TABLE calc
  ADD COLUMN IF NOT EXISTS bc_market_val_assets BIGINT,
  ADD COLUMN IF NOT EXISTS bc_asset_vol NUMERIC(10, 9),
  ADD COLUMN IF NOT EXISTS bc_distance_to_default decimal(10, 4),
  ADD COLUMN IF NOT EXISTS bc_default_prob decimal(10, 4);
```

## Debt structure (Claude)

Right after the database is cleared, each run makes **one** Claude API call: it sends the company's latest 10-K (fetched from EDGAR) to `claude-opus-5-5` with a structured-output schema and stores the answer in `debt_structure`:

- principal due in each of years 1-5 after the balance-sheet date, plus "thereafter"
- short-term borrowings: commercial paper and drawn revolver balances
- undrawn committed credit lines

Amounts are whole USD; `NULL` means the filing doesn't disclose it. A 10-K is ~50-150k tokens, so a run costs roughly $0.25-0.75. Declined requests retry on another model (`fallbacks: "default"`); the `model` column records which model answered. Override the model with `DEBT_MODEL` in `.env`.

Setup: add `ANTHROPIC_API_KEY=...` to `.env`. Without it (or on any API/network error) the step prints why it was skipped and the run continues.

**Not used by the model yet.** The default point is still the constant KMV barrier `H = current liabilities + 0.5 × long-term debt`. `DebtStructure.maturity_schedule()` returns `(years, principal)` pairs ready for a future Monte Carlo barrier.

Existing database: add the table in place with the `create table debt_structure (...)` block from `db/schema.sql`, or recreate it (`docker compose down -v`).

