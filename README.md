# merton_dd

Merton, Black–Cox and KMV Monte Carlo default probabilities for a single ticker, side by side, using SEC XBRL statements, Yahoo Finance prices, a debt maturity ladder that Claude researches on the web, and a local PostgreSQL database. Diagrams of the modules, one run and the schema are in [`docs/architecture.md`](docs/architecture.md).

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
| `tests/test_monte_carlo.py` | Monte Carlo reproduces the Black–Cox closed form on a flat barrier; step-up barrier construction; term structure is cumulative |
| `tests/test_volatility.py` | annualized volatility on prices with known answers |
| `tests/test_sec.py` | SEC parsing: tag fallbacks, 10-K/10-Q filtering, year cutoff, gap filling (fake data, no network) |
| `tests/test_market.py` | next-trading-day prices and back-filled yields (fake yfinance, no network) |
| `tests/test_debt_structure.py` | 10-K lookup, the Claude web-search request, `pause_turn` resumes and its failure modes (fake EDGAR and client, no network, no cost) |
| `tests/test_pipeline.py` | a full run against Postgres (with the Claude step faked); every value lands on the right date even with id gaps and deleted rows; the ladder reaches the right rows |

The pipeline tests need Postgres running and use a separate database, `fin_data_test` (created automatically; override with `TEST_DB_NAME`). They never touch `fin_data`, and they skip if Postgres isn't reachable. Everything else runs anywhere in a couple of seconds.

## Configuration

Database settings come from environment variables (`DB_NAME`, `DB_USER`, `DB_PASSWORD`, `DB_HOST`, `DB_PORT`, `SEC_USER_AGENT`) with the old values as defaults — see `merton_dd/config.py`. `.env` is loaded automatically.

The debt-structure step also reads `ANTHROPIC_API_KEY` (required for it; without it the step is skipped) and `DEBT_MODEL` (optional, default `claude-opus-5-5`). See [Debt structure (Claude)](#debt-structure-claude).

## Layout

```
merton_dd/
├── config.py              DB + SEC settings (env-overridable)
├── cli.py                 prompts for ticker/years, runs the pipeline, plots
├── __main__.py            enables `python -m merton_dd`
├── pipeline.py            the end-to-end run, step by step
├── plotting.py            labelled chart, comparison table, Monte Carlo term structure
├── data/
│   ├── sec.py             EDGAR fetch + parsing into per-period rows
│   ├── sec_tags.py        XBRL tag fallbacks (edit this to add tags)
│   ├── debt_structure.py  Claude searches the web → debt maturities + short-term funding
│   ├── market.py          prices, Treasury yields (yfinance)
│   └── trading_calendar.py NYSE trading-day helpers
├── db/
│   ├── connection.py      one connect() + a transaction() context manager
│   ├── statements.py      statement tables: clear, insert, date alignment
│   ├── calc.py            calc table: write a column, default point, market cap, DD, model inputs/results
│   └── debt.py            debt_structure table + DebtStructure (maturity schedule)
└── models/
    ├── merton.py          Merton + Black–Cox: solvers, default probabilities
    ├── monte_carlo.py     KMV Monte Carlo: step-up barrier from the debt ladder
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

Every statement table and `calc` is keyed by `statement_date` (`debt_structure` by its 10-K's balance-sheet date, `period_end`). `calc` has one row per valuation date (its primary key) and a `filing_date` column naming the SEC filing whose figures it uses; `filing_date` is a foreign key to all three statement tables, so Postgres rejects a row whose filing isn't in every statement.

Nothing is ever matched up by list position or by surrogate `id`. `build_calc_rows()` returns the valuation dates, `write_column()` takes `(statement_date, value)` pairs, and every solver reads its inputs straight from `calc` (with their dates) after bad rows are removed. Rows missing an input are skipped instead of crashing the solver.

## Fixed bugs (from the original `main.py`)

1. Market caps were read with `SELECT DISTINCT` and no `ORDER BY`, so they could come back in any order and duplicates were dropped.
2. Values were written to `calc` by list position (1, 2, 3…) rather than by `id`. Once ids had gaps, values landed on the wrong dates or were lost. Bad rows were also deleted *after* solving, so the solver ran on them.

## Worth knowing

The latest-trading-day row in `calc` has no filing of its own: its `filing_date` is the most recent filing, so it uses that quarter's share count and default point with the current share price. The statement tables only ever hold real SEC filings.

If your Docker database was created with the old schema, recreate it so `schema.sql` runs again: `docker compose down -v && docker compose up -d db` (this wipes the volume; the app clears its tables on every run anyway).

## Merton and Black–Cox

Every run solves both closed-form models on the same inputs (market cap, equity volatility, default point, risk-free rate). They appear with the [KMV Monte Carlo](#kmv-monte-carlo) on one labelled chart plus a table:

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

Right after the database is cleared, each run asks Claude (`claude-opus-5-5`) to research the company's debt structure on the web. EDGAR supplies only the latest 10-K's balance-sheet date and accession number; Claude gets the ticker and that date, finds the figures itself with the `web_search` and `web_fetch` server tools (up to 10 of each), and reports them by calling a strict `record_debt_structure` tool. The answer is stored in `debt_structure`:

- principal due in each of years 1-5 after the balance-sheet date, plus "thereafter"
- short-term borrowings: commercial paper and drawn revolver balances
- undrawn committed credit lines

Amounts are whole USD; `NULL` means the filing doesn't disclose it. The `notes` column names the source URLs. Cost depends on how many pages Claude reads (web search is $10 per 1,000 searches, plus the tokens of every page fetched), so it varies by company. A turn paused by the server's search loop (`pause_turn`) is resumed up to 5 times. The answer comes through a tool call rather than structured output because web search results carry citations, which structured output does not allow. Declined requests retry on another model (`fallbacks: "default"`); the `model` column records which model answered. Override the model with `DEBT_MODEL` in `.env`.

Setup: add `ANTHROPIC_API_KEY=...` to `.env`. Without it (or on any API/network error) the step prints why it was skipped and the run continues.

The maturity ladder feeds the KMV Monte Carlo model below; Merton and Black–Cox still use the constant default point.

Existing database: add the table in place with the `create table debt_structure (...)` block from `db/schema.sql`, or recreate it (`docker compose down -v`).

## KMV Monte Carlo

A third model next to Merton and Black–Cox. It takes Black–Cox's solved asset value and volatility, and simulates 20,000 risk-neutral asset paths on a weekly grid for 5 years against a default barrier that **steps up as debt comes due**:

```
H(t) = CL + 0.5 × LTD + 0.5 × (principal of every tranche that has become current by t)
```

Tranche *k* (due in fiscal year *k*, from `debt_structure`) becomes current *k − 1* years after the 10-K's balance-sheet date, and the step applies from then on (it counts toward the following year). Year 1 is already in current liabilities, so it never steps the barrier; "thereafter" stays long-term.

Each row uses the most recent 10-K ladder on or before its own filing, so later 10-Q dates and the latest close use it too, with the steps timed from the valuation date. A tranche that became current on or before the row's balance sheet is already in that balance sheet's current liabilities, so it is not added again; one that became current after the balance sheet but before the valuation date raises the starting level.

- A Brownian bridge gives the exact probability of touching the barrier between weekly grid points, so nothing is missed between checks. With a flat barrier the simulation reproduces the Black–Cox closed form (tested).
- Output: cumulative PD for years 1–5 (`mc_default_prob_1y` … `_5y`), the 1-year equivalent DD (`mc_distance_to_default`, n/a when no path comes near the barrier), and `mc_barrier`: `ladder` where the row's filing has a 10-K ladder, `flat` otherwise (the constant default point; then it matches Black–Cox up to simulation error).
- Only the latest 10-K's debt structure is researched, so the ladder applies from that 10-K's date onward (its own row, later 10-Qs, the latest close); earlier dates are `flat`. Without an API key every row is `flat`.
- Results are reproducible: a fixed seed, and every date uses the same random draws.

The terminal shows all three 1-year PDs on the chart, a comparison table, and the Monte Carlo 1–5 year term structure for the latest date.

Existing database: add the columns in place with

```sql
ALTER TABLE calc
  ADD COLUMN IF NOT EXISTS mc_default_prob_1y decimal(10, 4), ADD COLUMN IF NOT EXISTS mc_default_prob_2y decimal(10, 4),
  ADD COLUMN IF NOT EXISTS mc_default_prob_3y decimal(10, 4), ADD COLUMN IF NOT EXISTS mc_default_prob_4y decimal(10, 4),
  ADD COLUMN IF NOT EXISTS mc_default_prob_5y decimal(10, 4), ADD COLUMN IF NOT EXISTS mc_distance_to_default decimal(10, 4),
  ADD COLUMN IF NOT EXISTS mc_barrier text;
```

