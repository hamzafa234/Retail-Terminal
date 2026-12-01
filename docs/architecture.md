# merton_dd architecture

Diagrams are Mermaid; they render on GitHub and in VS Code (with a Mermaid extension).

1. [Components](#1-components) — modules and the external systems they talk to
2. [Module / class diagram](#2-module--class-diagram) — every module and its public functions
3. [Sequence of one run](#3-sequence-of-one-run) — what `pipeline.run()` does, in order
4. [Database schema](#4-database-schema) — tables and how they join
5. [Life of a calc row](#5-life-of-a-calc-row) — how each column gets filled in
6. [Deployment](#6-deployment) — Docker Compose

---

## 1. Components

```mermaid
flowchart LR
    user([User at terminal])

    subgraph app["merton_dd (Python)"]
        cli["cli.py<br/>prompts + entry point"]
        pipeline["pipeline.py<br/>orchestrates the run"]
        plotting["plotting.py<br/>models + bond chart, tables"]

        subgraph data["data/"]
            sec["sec.py + sec_tags.py"]
            debt["debt_structure.py<br/>Claude + web search"]
            market["market.py"]
            cal["trading_calendar.py"]
            bonds["bonds.py<br/>bond yield + spread"]
        end

        subgraph models["models/"]
            merton["merton.py"]
            vol["volatility.py"]
            mc["monte_carlo.py"]
            spreads["spreads.py<br/>model-implied spreads"]
        end

        subgraph db["db/"]
            statements["statements.py"]
            calc["calc.py"]
            debtdb["debt.py"]
            conn["connection.py"]
            schemapy["schema.py"]
        end

        config["config.py<br/>reads .env, defaults,<br/>check() on start"]
    end

    edgar[("SEC EDGAR<br/>XBRL companyfacts")]
    yahoo[("Yahoo Finance<br/>prices + ^TNX")]
    claude[("Anthropic API<br/>Claude")]
    nyse[("NYSE calendar<br/>pandas_market_calendars")]
    finra[("FINRA TRACE<br/>corporate bond trades")]
    fred[("FRED<br/>Treasury curve")]
    pg[("PostgreSQL 17")]

    user --> cli --> pipeline
    cli --> plotting --> user
    cli -- "pick a bond, then its spread" --> bonds
    cli --> sec
    cli -- "on start" --> schemapy --> conn
    bonds --> finra & fred
    pipeline --> sec & market & cal & debt
    pipeline --> merton & vol & mc & spreads
    plotting --> spreads
    pipeline --> statements & calc & debtdb
    statements & calc & debtdb --> conn --> pg
    sec -- requests --> edgar
    debt -- "latest 10-K date" --> edgar
    debt -- "anthropic SDK<br/>web_search + web_fetch" --> claude
    market -- yfinance --> yahoo
    cal --> nyse
    sec & conn --> config
```

---

## 2. Module / class diagram

Python modules shown as classes; the "methods" are module-level functions.

```mermaid
classDiagram
    direction LR

    class cli {
        +main()
        +prompt_ticker() str
        +prompt_years(low, high) int
        +choose_bond(ticker) tuple
        +prompt_bond(listed) Bond
    }

    class pipeline {
        +HORIZON_YEARS = 1
        +run(ticker, years) list~Result~
        +load_debt_structure(ticker) DebtStructure
        +load_statements(ticker, years)
        +equity_volatilities(ticker, dates) list~float~
        +write_market_inputs(ticker, dates)
        +solve_and_store_merton(inputs)
        +store_merton_probabilities()
        +solve_and_store_black_cox(inputs)
        +solve_and_store_monte_carlo()
        +model_spreads(maturity, lgd) DataFrame
    }

    class plotting {
        +plot_default_probabilities(results, ticker, bond, spread, model_spreads)
        +print_comparison_table(results, spread)
        +print_spread_comparison(model_spreads, spread)
        +print_term_structure(results)
        +print_bond_summary(bond, spread)
        +spread_on(spread, day) float
    }

    class bonds {
        +Bond
        +BondDataError
        +FinraTrace
        +search_name(company) str
        +finra_search(trace, issuer) DataFrame
        +bond_from_row(row) Bond
        +fetch_spread(bond, start, end, trace) tuple
        +build_spread(history, maturity, coupon, benchmark) tuple
        +main() standalone script
    }

    class sec {
        +lookup_cik(ticker) str
        +lookup_company_name(ticker) str
        +fetch_us_gaap_facts(cik) dict
        +get_company_financials(ticker, statement_type, years) list~dict~
        -_values_from_fallbacks(facts, tags)
        -_fill_by_keyword_scan(periods, facts, field, ...)
    }

    class debt_structure {
        +DEBT_MODEL
        +WEB_TOOLS
        +MAX_CONTINUATIONS = 5
        +find_latest_10k(cik) TenK
        +record_tool() dict
        +extract_debt_structure(ticker, period_end) tuple
        +ExtractedDebtStructure
    }

    class debt {
        +DebtStructure
        +maturity_schedule() list~tuple~
        +insert_debt_structure(row)
        +load_latest_debt_structure() DebtStructure
    }

    class sec_tags {
        +TAG_MAP
        +BROAD_FALLBACKS
    }

    class market {
        +get_price_history(ticker, start, end) DataFrame
        +closes_on(history, dates) list~float~
        +get_closing_prices(ticker, dates) list~float~
        +get_treasury_yields(dates) list~float~
    }

    class trading_calendar {
        +get_nyse_trading_dates(start, end) list
        +get_last_n_trading_days(end_date, n=252) list
        +get_last_nyse_close_date() date
    }

    class merton {
        +solve_merton(E, sigma_E, D, r, T) tuple
        +default_probabilities(dds) list~float~
        +solve_black_cox(E, sigma_E, D, r, T, H) tuple
        +black_cox_equity(V, K, H, r, sigma, T) float
        +black_cox_default_probability(V_A, sigma_A, H, T, mu) float
        +equivalent_distance_to_default(pd) float
        -_solve_merton_one(E, sigma_E, D, r, T)
        -_solve_black_cox_one(E, sigma_E, D, H, r, T)
    }

    class monte_carlo {
        +HORIZON_YEARS = 1..5
        +N_PATHS = 20000
        +STEPS_PER_YEAR = 52
        +step_up_barrier(default_point, principal_by_year, years_since_10k, balance_sheet_years_after_10k) tuple
        +default_probabilities(V0, sigma, r, barrier_times, barrier_levels) dict
    }

    class spreads {
        +LGD = 0.60
        +MAX_STALE_DAYS = 10
        +merton_default_probability(V, sigma, D, r, T) float
        +spread_bp(default_probability, T, lgd) float
        +align(model, market) DataFrame
        +compare(model_bp, market_bp) dict
    }

    class volatility {
        +TRADING_DAYS_PER_YEAR = 252
        +annualized_volatility(prices) float
    }

    class statements {
        +clear_database()
        +insert_statements(rows, statement_type)
        +build_calc_rows(latest) list~date~
    }

    class calc {
        +write_column(column, values_by_date)
        +compute_default_points()
        +compute_market_caps()
        +remove_rows_without_default_point()
        +load_merton_inputs() list
        +compute_distance_to_default() list~tuple~
        +load_monte_carlo_inputs() list~tuple~
        +load_spread_inputs() list~tuple~
        +load_results() list~Result~
    }

    class connection {
        +connect() connection
        +transaction(label) cursor
    }

    class schema {
        +ensure_schema()
    }

    class config {
        +DB_NAME, DB_USER, DB_PASSWORD
        +DB_HOST, DB_PORT
        +SEC_HEADERS
        +check()
    }

    cli --> pipeline
    cli --> plotting
    cli --> bonds
    cli --> sec
    cli --> schema
    cli --> config
    schema --> connection
    pipeline --> sec
    pipeline --> debt_structure
    pipeline --> debt
    debt --> connection
    pipeline --> market
    pipeline --> trading_calendar
    pipeline --> merton
    pipeline --> volatility
    pipeline --> monte_carlo
    pipeline --> spreads
    plotting --> spreads
    pipeline --> statements
    pipeline --> calc
    sec --> sec_tags
    sec --> config
    statements --> connection
    calc --> connection
    connection --> config
```

---

## 3. Sequence of one run

```mermaid
sequenceDiagram
    autonumber
    actor U as User
    participant CLI as cli
    participant P as pipeline
    participant SEC as data.sec
    participant CAL as trading_calendar
    participant MKT as data.market
    participant ST as db.statements
    participant C as db.calc
    participant M as models
    participant DB as PostgreSQL
    participant EXT as SEC / Yahoo
    participant AI as Claude API
    participant B as data.bonds
    participant FIN as FINRA / FRED

    CLI->>DB: ensure_schema(): db/schema.sql, all "if not exists"
    U->>CLI: ticker, years
    rect rgb(240, 240, 240)
    note over CLI,FIN: 0. pick a bond, before any math
    CLI->>SEC: lookup_company_name(ticker)
    CLI->>B: search_name("Apple Inc.") gives "Apple"
    B->>FIN: finra_search (outstanding bonds)
    CLI->>U: numbered list of bonds
    U->>CLI: a number, or Enter to skip
    end
    CLI->>P: run(ticker, years)

    rect rgb(235, 242, 255)
    note over P,DB: 1. clear, then the one Claude request (web research)
    P->>ST: clear_database()
    ST->>DB: TRUNCATE all 5 tables
    P->>EXT: latest 10-K's balance-sheet date (EDGAR submissions)
    P->>AI: ticker + balance-sheet date, web_search + web_fetch tools
    note over AI: Claude searches and reads the web itself<br/>(pause_turn resumed up to 5 times)
    AI-->>P: record_debt_structure tool call with maturities y1-y5 + thereafter, CP, revolver, undrawn lines
    P->>DB: INSERT debt_structure (skipped on any error)
    loop income, cashflow, balance
        P->>SEC: get_company_financials(ticker, type, years)
        SEC->>EXT: company_tickers.json → CIK
        SEC->>EXT: companyfacts/CIK.json
        SEC-->>P: rows (one per period, newest first)
        P->>ST: insert_statements(rows, type)
        ST->>DB: INSERT ... VALUES
    end
    end

    rect rgb(235, 255, 240)
    note over P,DB: 2. build_calc_rows
    P->>CAL: get_last_nyse_close_date()
    P->>ST: build_calc_rows(latest)
    ST->>DB: keep filings in all 3 statements,<br/>one calc row per filing,<br/>plus latest row → most recent filing
    ST-->>P: [date, ...] newest first
    end

    rect rgb(255, 248, 230)
    note over P,EXT: 3. write_market_inputs
    P->>CAL: get_last_n_trading_days(d) for each date
    P->>MKT: get_price_history(ticker, earliest, latest)
    MKT->>EXT: ONE yfinance request
    P->>MKT: closes_on(history, window) per date
    P->>M: annualized_volatility(prices) per date
    P->>C: write_column("volatility", ...)
    P->>MKT: get_closing_prices(ticker, dates)
    MKT->>EXT: yfinance request
    P->>C: write_column("share_price", ...)
    P->>MKT: get_treasury_yields(dates)
    MKT->>EXT: yfinance ^TNX
    P->>C: write_column("riskfreerate", ...)
    end

    rect rgb(250, 235, 255)
    note over P,DB: 4. SQL-side inputs
    P->>C: compute_default_points()
    P->>C: compute_market_caps()
    P->>C: remove_rows_without_default_point()
    end

    rect rgb(255, 235, 235)
    note over P,DB: 5. Solve Merton and Black-Cox on the same inputs, then Monte Carlo
    P->>C: load_merton_inputs()
    C-->>P: (date, E, σE, D, r) rows
    P->>M: solve_merton(E, σE, D, r, T=1)
    M-->>P: V_A, σA (fsolve per row)
    P->>C: write_column("market_val_assets" / "asset_vol")
    P->>C: compute_distance_to_default()
    C-->>P: [(date, DD)]
    P->>M: default_probabilities(DDs) = N(-DD)
    P->>C: write_column("dtd_value", ...)
    P->>M: solve_black_cox(E, σE, D, r, T=1), barrier H = D
    M-->>P: V_A, σA (NaN if not converged)
    P->>M: black_cox_default_probability, equivalent_distance_to_default
    P->>C: write_column("bc_*", ...)
    P->>C: load_monte_carlo_inputs() (B-C V_A, σA + 10-K ladder)
    P->>M: step_up_barrier + default_probabilities (20k paths, 5y)
    P->>C: write_column("mc_*", ...)
    end

    P->>C: load_results()
    C-->>P: [Result(date, Merton, Black-Cox, Monte Carlo 1y + 1-5y term)]
    P-->>CLI: results
    opt a bond was picked
    CLI->>B: fetch_spread(bond, oldest result date, today)
    B->>FIN: daily yields (FINRA) + Treasury curve (FRED)
    B-->>CLI: bond yield, matching Treasury, spread bp per day
    CLI->>P: model_spreads(bond maturity)
    P->>C: load_spread_inputs() + load_monte_carlo_inputs()
    P->>M: each model's PD to the bond's maturity -> spread = -ln(1 - LGD x PD) / T
    P-->>CLI: model spreads (bp) per valuation date
    end
    CLI->>U: one figure: 3 model PDs, bond spread + yields, model vs market spread (same dates)
    CLI->>U: comparison table (+ spread column), term structure, bond summary
    CLI->>U: model vs market spread table + gap, error, correlations
```

---

## 4. Database schema

The three statement tables hold raw SEC filings only, each unique on
`statement_date`. `calc` holds model inputs and outputs, one row per valuation
date. Its `filing_date` is a **foreign key to all three statement tables**: it
names the filing whose share count and liabilities the row uses. Quarterly rows
point at their own filing; the latest-close row points at the most recent one,
so one filing backs zero, one or two calc rows.

```mermaid
erDiagram
    income_statement   ||--o{ calc : "statement_date = filing_date"
    balance_sheet      ||--o{ calc : "statement_date = filing_date"
    cashflow_statement ||--o{ calc : "statement_date = filing_date"
    debt_structure |o..o| balance_sheet : "period_end = statement_date (no FK)"
    debt_structure |o..o{ calc : "latest period_end <= filing_date (ladder for MC)"

    calc {
        date statement_date PK "valuation date"
        date filing_date FK "filing whose figures are used"
        numeric riskfreerate "Treasury ^TNX / 100"
        numeric volatility "equity sigma_E"
        decimal share_price "on statement_date"
        bigint market_cap "E = price x shares"
        bigint default_point "D = CL + 0.5 LTD"
        bigint market_val_assets "V_A (solved)"
        numeric asset_vol "sigma_A (solved)"
        decimal distance_to_default "Merton DD"
        decimal dtd_value "Merton PD = N(-DD)"
        bigint bc_market_val_assets "Black-Cox V_A"
        numeric bc_asset_vol "Black-Cox sigma_A"
        decimal bc_distance_to_default "N(-DD) = Black-Cox PD"
        decimal bc_default_prob "Black-Cox first-passage PD"
        decimal mc_default_prob_1y "to _5y: Monte Carlo cumulative PD"
        decimal mc_distance_to_default "N(-DD) = Monte Carlo 1y PD"
        text mc_barrier "ladder or flat"
    }

    income_statement {
        serial id PK "internal only"
        date statement_date UK
        bigint revenue
        bigint net_income
        bigint shares_outstanding "used for market_cap"
        string etc "17 fields total"
    }

    balance_sheet {
        serial id PK "internal only"
        date statement_date UK
        bigint total_current_liabilities "used for D"
        bigint long_term_debt "used for D"
        bigint total_assets
        string etc "30 fields total"
    }

    debt_structure {
        date period_end PK "10-K balance-sheet date"
        text accession_number
        bigint principal_year_1 "to principal_year_5"
        bigint principal_thereafter
        bigint commercial_paper
        bigint revolver_drawn
        bigint undrawn_committed_lines
        text model "model that answered"
    }

    cashflow_statement {
        serial id PK "internal only"
        date statement_date UK
        bigint operating_cash_flow
        bigint free_cash_flow
        string etc "23 fields total"
    }
```

---

## 5. Life of a calc row

Each `calc` row is one statement date. Its columns are filled step by step;
rows that can't be completed are dropped or left without a result.

```mermaid
stateDiagram-v2
    [*] --> Seeded: build_calc_rows()<br/>statement_date + filing_date
    Seeded --> MarketInputs: write_market_inputs()<br/>volatility, share_price, riskfreerate
    MarketInputs --> Derived: compute_default_points()<br/>compute_market_caps()
    Derived --> Deleted: default_point = 0
    Derived --> Skipped: any input NULL<br/>(filtered by load_merton_inputs)
    Derived --> Solved: inputs complete

    state Solved {
        direction LR
        state "Merton" as M
        state "Black-Cox" as BC
        state "KMV Monte Carlo" as MC
        [*] --> M: solve_merton()
        M --> M_PD: compute_distance_to_default()<br/>dtd_value = N(-DD)
        [*] --> BC: solve_black_cox()
        BC --> BC_PD: bc_default_prob<br/>bc_distance_to_default
        BC --> MC: solve_and_store_monte_carlo()<br/>uses B-C V_A, sigma_A + 10-K ladder
        MC --> MC_PD: mc_default_prob_1y..5y<br/>mc_distance_to_default, mc_barrier
    }

    Solved --> [*]: load_results() → chart + table
    Deleted --> [*]
    Skipped --> [*]
```

---

## 6. Deployment

```mermaid
flowchart LR
    subgraph host["Your machine"]
        term([Terminal])
        envf[".env<br/>copied from .env.example"]
    end

    subgraph compose["docker compose"]
        app["app<br/>python:3.12-slim<br/>python3 main.py<br/>stdin_open + tty<br/>applies db/schema.sql on start"]
        dbs["db<br/>postgres:17<br/>healthcheck: pg_isready"]
        vol[("volume: pgdata")]
    end

    term -- "docker compose run --rm --build app" --> app
    envf -. "env_file (optional)" .-> app
    envf -. "DB_* or defaults<br/>→ POSTGRES_*" .-> dbs
    app -- "DB_HOST=db:5432<br/>(waits for healthy)" --> dbs
    dbs --- vol
    term -. "127.0.0.1:5433" .-> dbs
    app -- internet --> ext[("SEC EDGAR<br/>Yahoo Finance")]
```
