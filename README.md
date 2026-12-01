# merton_dd

Merton, Black–Cox and KMV Monte Carlo default probabilities for a single ticker, side by side, using SEC XBRL statements, Yahoo Finance prices, a debt maturity ladder that Claude researches on the web, and a local PostgreSQL database. Next to them it charts one of the company's bonds (yield and spread over Treasuries, from FINRA and FRED), so the models can be compared with what the market thinks. Diagrams of the modules, one run and the schema are in [`docs/architecture.md`](docs/architecture.md).

## Setup

You need [Docker](https://docs.docker.com/get-docker/). Then:

```bash
cp .env.example .env              # then edit .env: put your name and email in SEC_USER_AGENT
docker compose run --rm --build app   # builds the app, starts the database, sets up its tables, runs the app
```

Use the same command every time. `--build` copies your current code into the app image first. Without it, Docker keeps running the code from the last build, so changes you've made or pulled won't show up. When nothing has changed, the rebuild takes a second or two.

That's it. Two settings in `.env` are yours to fill in:

- `SEC_USER_AGENT` (**required**): your name and email. SEC asks every program that downloads filings to identify itself.
- `ANTHROPIC_API_KEY` (optional): lets Claude research the company's debt maturities. Without it that step is skipped and the Monte Carlo model uses a flat barrier.

Everything else has a working default. The app creates and upgrades the database tables itself on every start. If something is missing it stops straight away and tells you what to fix.

### Without Docker for the app

To run the Python yourself (e.g. while developing), keep Postgres in Docker and run the app on your machine:

```bash
docker compose up -d db           # just the database, on localhost:5433
pip install -r requirements.txt
python -m merton_dd               # or: python main.py
```

The default `DB_HOST=localhost` / `DB_PORT=5433` already point at it. For your own Postgres instead, set the `DB_*` lines in `.env` (usually port 5432); the app creates the database if it doesn't exist.

## Using it

You're asked for a ticker, how many years of data, and then which of the company's bonds to compare against (or Enter to skip). See [Bond comparison](#bond-comparison).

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
| `tests/test_bonds.py` | bond search names, picking a bond (and skipping, retrying, FINRA down), spread maths, the bond is chosen before the models run, one combined figure (fake FINRA/FRED, no network) |
| `tests/test_spreads.py` | spread formula, Merton PD, matching market spreads to valuation dates (stale trades left out), gap and correlation maths |
| `tests/test_debt_structure.py` | 10-K lookup, the Claude web-search request, `pause_turn` resumes and its failure modes (fake EDGAR and client, no network, no cost) |
| `tests/test_pipeline.py` | a full run against Postgres (with the Claude step faked); every value lands on the right date even with id gaps and deleted rows; the ladder reaches the right rows |

The pipeline tests need Postgres running and use a separate database, `fin_data_test` (created automatically; override with `TEST_DB_NAME`). They never touch `fin_data`, and they skip if Postgres isn't reachable. Everything else runs anywhere in a couple of seconds.

## Configuration

Settings come from environment variables, loaded automatically from `.env` (see [`.env.example`](.env.example) for all of them, with comments). Only `SEC_USER_AGENT` is required. The database settings default to the Docker database: `DB_NAME=fin_data`, `DB_USER=postgres`, `DB_PASSWORD=postgres`, `DB_HOST=localhost`, `DB_PORT=5433`, the same defaults in `merton_dd/config.py` and `docker-compose.yml`. That database only listens on `127.0.0.1`, so the default password isn't reachable from your network. `merton_dd/config.py` checks the settings at startup and explains anything missing.

The debt-structure step also reads `ANTHROPIC_API_KEY` (required for it; without it the step is skipped) and `DEBT_MODEL` (optional, default `claude-opus-5-5`). See [Debt structure (Claude)](#debt-structure-claude).

## Layout

```
merton_dd/
├── config.py              DB + SEC settings (env-overridable)
├── cli.py                 prompts for ticker/years/bond, runs the pipeline, plots
├── __main__.py            enables `python -m merton_dd`
├── pipeline.py            the end-to-end run, step by step
├── plotting.py            model PDs + bond spread in one figure, comparison table, term structure
├── data/
│   ├── sec.py             EDGAR fetch + parsing into per-period rows
│   ├── sec_tags.py        XBRL tag fallbacks (edit this to add tags)
│   ├── debt_structure.py  Claude searches the web → debt maturities + short-term funding
│   ├── market.py          prices, Treasury yields (yfinance)
│   ├── trading_calendar.py NYSE trading-day helpers
│   └── bonds.py           FINRA bond search + history, FRED Treasury curve, spread (also a standalone script)
├── db/
│   ├── connection.py      one connect() + a transaction() context manager
│   ├── schema.py          applies db/schema.sql on every start (creates or upgrades)
│   ├── statements.py      statement tables: clear, insert, date alignment
│   ├── calc.py            calc table: write a column, default point, market cap, DD, model inputs/results
│   └── debt.py            debt_structure table + DebtStructure (maturity schedule)
└── models/
    ├── merton.py          Merton + Black–Cox: solvers, default probabilities
    ├── monte_carlo.py     KMV Monte Carlo: step-up barrier from the debt ladder
    ├── spreads.py         model-implied credit spreads, compared with the bond's market spread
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

The app applies `db/schema.sql` every time it starts (`merton_dd/db/schema.py`), creating the database and any missing tables or columns, so a new or older database is brought up to date with nothing to run by hand. Every statement in it is `if not exists`, so on an up-to-date database it does nothing. A database from before `calc` was keyed by date can't be upgraded in place: recreate it with `docker compose down -v`, then run the app again. This wipes the database volume, which loses nothing in practice: the app clears its tables on every run anyway.

## Merton and Black–Cox

Every run solves both closed-form models on the same inputs (market cap, equity volatility, default point, risk-free rate). They appear with the [KMV Monte Carlo](#kmv-monte-carlo) on one labelled chart plus a table:

- **Merton**: the firm defaults only if assets are below the default point at the 1-year horizon. Columns `market_val_assets`, `asset_vol`, `distance_to_default`, `dtd_value`.
- **Black–Cox**: the firm defaults the first time assets touch the default point (the barrier), at any time before the horizon. Columns `bc_market_val_assets`, `bc_asset_vol`, `bc_distance_to_default`, `bc_default_prob`. The barrier and the debt face value are both the default point.

Both PDs are risk-neutral (asset drift = r). Black–Cox's PD is never below Merton's for the same firm. PDs are stored to 4 dp, so very safe firms show 0.0000 for both; the distance-to-default columns still show the difference.

An older database gets the four Black–Cox columns added automatically the next time the app starts.

## Debt structure (Claude)

Right after the database is cleared, each run asks Claude (`claude-opus-5-5`) to research the company's debt structure on the web. EDGAR supplies only the latest 10-K's balance-sheet date and accession number; Claude gets the ticker and that date, finds the figures itself with the `web_search` and `web_fetch` server tools (up to 10 of each), and reports them by calling a strict `record_debt_structure` tool. The answer is stored in `debt_structure`:

- principal due in each of years 1-5 after the balance-sheet date, plus "thereafter"
- short-term borrowings: commercial paper and drawn revolver balances
- undrawn committed credit lines

Amounts are whole USD; `NULL` means the filing doesn't disclose it. The `notes` column names the source URLs. Cost depends on how many pages Claude reads (web search is $10 per 1,000 searches, plus the tokens of every page fetched), so it varies by company. A turn paused by the server's search loop (`pause_turn`) is resumed up to 5 times. The answer comes through a tool call rather than structured output because web search results carry citations, which structured output does not allow. Declined requests retry on another model (`fallbacks: "default"`); the `model` column records which model answered. Override the model with `DEBT_MODEL` in `.env`.

Setup: add `ANTHROPIC_API_KEY=...` to `.env`. Without it (or on any API/network error) the step prints why it was skipped and the run continues.

The maturity ladder feeds the KMV Monte Carlo model below; Merton and Black–Cox still use the constant default point.

An older database gets this table created automatically the next time the app starts.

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


## Bond comparison

Right after the ticker and years, **before any model is run**, the CLI looks the company up on FINRA's public bond data (TRACE) and lists its outstanding bonds: CUSIP, coupon, maturity, callable, S&P rating, last yield and last trade. Type a number to pick one, or press Enter to skip. The search uses the SEC company name minus legal suffixes ("Apple Inc." searches "Apple"); if nothing is found you can type another issuer name, such as a finance subsidiary ("Ford Motor Credit").

After the models finish, the bond's daily closing yield is downloaded from FINRA for the same dates as the models (oldest valuation date to today), with the Treasury curve from FRED interpolated to the bond's remaining maturity (the G-spread benchmark). The output is printed together:

- **One figure, two charts on the same date axis**: the three models' 1-year PDs on top, and underneath the bond's spread over Treasuries (bp, left axis) with the bond and Treasury yields (%, right axis).
- The comparison table gains a **Spread bp** column: the spread on each valuation date (last trade on or before it).
- A short summary: latest yield, Treasury and spread, the range, and the change over 1 month, 3 months and 1 year.
- **Model vs market spreads**: each model's credit spread for the same bond, next to the market's, on every valuation date (a third chart and a table), then how well each model tracks the market. See [Model-implied spreads](#model-implied-spreads).

Spreads use the last trade's yield each day, so thinly traded bonds are noisy, and callable bonds are compared on yield to maturity. No API key is needed. If FINRA or FRED can't be reached, the bond part is skipped and the models are shown on their own.

The same module still runs on its own, with its own terminal charts and options (`--search`, `--bond "Apple 4.5 2034"`, `--cusip`, `--tenor 10Y`, `--benchmark 10Y`, `--corp-csv`, `--demo`, `--save`):

```bash
python -m merton_dd.data.bonds --search "Apple"
```

## Model-implied spreads

The models give default probabilities and the bond market gives a spread, so to compare them each model's probability is turned into the spread it implies for the chosen bond (`merton_dd/models/spreads.py`):

```
spread = −ln(1 − LGD × Q(T)) / T
```

- **T** is the bond's remaining maturity on each valuation date, so the model answers the same question the bond's price does.
- **Q(T)** is each model's cumulative risk-neutral default probability by T, from its own solved asset value and volatility: Merton N(−d₂), Black–Cox first passage, and the Monte Carlo simulated out to T (its barrier steps up only within the 10-K ladder's 5 years, then stays flat). Risk-neutral is the right measure here, because bond prices include investors' compensation for risk.
- **LGD** (loss given default) is 60%, about average for senior unsecured bonds (`spreads.LGD`).

This is a zero-coupon bond that loses LGD of its value on default before T, written as a yield over Treasuries. All three models go through the same formula, so they differ only in their default probabilities.

Each valuation date is matched with the bond's spread from the last trade on or before it, at most 10 days old (`MAX_STALE_DAYS`); dates without one are left out of the statistics. For each model the output gives:

| Column | Meaning |
|---|---|
| Model avg / Market avg | average spread over the matched dates (bp) |
| Avg gap | model − market (bp); negative = the model prices less credit risk than the market |
| Avg error | average size of the gap (bp) |
| Corr level | correlation of the two spreads |
| Corr change | correlation of their changes from one date to the next: does the model move when the market moves? |

Expect the models to come in below the market. Market spreads also pay for liquidity, taxes and jump risk (the "credit spread puzzle"), so how well a model *moves with* the market says more than whether its level matches. Valuation dates are quarterly filings plus the latest close, so there are about four comparisons per year of data.
