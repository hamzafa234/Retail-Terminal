-- financial database schema for postgresql
--
-- The app runs this whole file every time it starts (merton_dd/db/schema.py),
-- so every statement must be safe to repeat: "if not exists" everywhere.
-- To change the schema, add to this file, never edit what an existing
-- database already has: a new column goes in its create table AND in an
-- "alter table ... add column if not exists" below it, so old databases get it too.

create table if not exists income_statement (
    id serial primary key,
    statement_date date not null,
    revenue bigint,
    cost_of_revenue bigint,
    gross_profit bigint,
    operating_expenses bigint,
    research_development bigint,
    selling_general_administrative bigint,
    operating_income bigint,
    interest_expense bigint,
    interest_income bigint,
    other_income_expense bigint,
    income_before_tax bigint,
    income_tax_expense bigint,
    net_income bigint,
    eps decimal(10, 2),
    diluted_eps decimal(10, 2),
    shares_outstanding bigint,
    diluted_shares_outstanding bigint,
    unique(statement_date)
);

-- cash flow statement table
create table if not exists cashflow_statement (
    id serial primary key,
    statement_date date not null,
    net_income bigint,
    depreciation_amortization bigint,
    stock_based_compensation bigint,
    deferred_income_tax bigint,
    change_working_capital bigint,
    change_accounts_receivable bigint,
    change_inventory bigint,
    change_accounts_payable bigint,
    operating_cash_flow bigint,
    capital_expenditures bigint,
    acquisitions bigint,
    investments bigint,
    other_investing_activities bigint,
    investing_cash_flow bigint,
    debt_issued bigint,
    debt_repayment bigint,
    stock_issued bigint,
    stock_repurchased bigint,
    dividends_paid bigint,
    other_financing_activities bigint,
    financing_cash_flow bigint,
    net_change_cash bigint,
    free_cash_flow bigint,
    unique(statement_date)
);

-- balance sheet table
create table if not exists balance_sheet (
    id serial primary key,
    statement_date date not null,
    cash_and_equivalents bigint,
    short_term_investments bigint,
    accounts_receivable bigint,
    inventory bigint,
    other_current_assets bigint,
    total_current_assets bigint,
    property_plant_equipment bigint,
    accumulated_depreciation bigint,
    intangible_assets bigint,
    goodwill bigint,
    long_term_investments bigint,
    other_long_term_assets bigint,
    total_assets bigint,
    accounts_payable bigint,
    short_term_debt bigint,
    accrued_liabilities bigint,
    deferred_revenue bigint,
    other_current_liabilities bigint,
    total_current_liabilities bigint,
    long_term_debt bigint,
    deferred_tax_liabilities bigint,
    other_long_term_liabilities bigint,
    total_liabilities bigint,
    common_stock bigint,
    retained_earnings bigint,
    treasury_stock bigint,
    accumulated_other_comprehensive_income bigint,
    total_equity bigint,
    total_liabilities_and_equity bigint,
    unique(statement_date)
);

-- create indexes for better query performance on dates
create index if not exists idx_income_statement_date on income_statement(statement_date);
create index if not exists idx_cashflow_statement_date on cashflow_statement(statement_date);
create index if not exists idx_balance_sheet_date on balance_sheet(statement_date);

-- model inputs and outputs: one row per valuation date
-- filing_date = the SEC filing whose figures the row uses (its own, or for the
-- latest-close row, the most recent one). Must exist in all three statements.
create table if not exists calc (
    statement_date date primary key,
    filing_date date not null,
    market_cap bigint,
    riskfreerate NUMERIC(10, 6),
    volatility NUMERIC(10, 9),
    share_price decimal(10, 4),
    market_val_assets BIGINT,
    asset_vol NUMERIC(10, 9),
    default_point BIGINT,
    distance_to_default decimal(10, 4),
    dtd_value decimal(10, 4),               -- Merton PD = N(-DD)
    bc_market_val_assets BIGINT,            -- Black-Cox V_A (solved)
    bc_asset_vol NUMERIC(10, 9),            -- Black-Cox sigma_A (solved)
    bc_distance_to_default decimal(10, 4),  -- DD with N(-DD) = Black-Cox PD
    bc_default_prob decimal(10, 4),         -- Black-Cox first-passage PD
    mc_default_prob_1y decimal(10, 4),      -- KMV Monte Carlo cumulative PD by year
    mc_default_prob_2y decimal(10, 4),
    mc_default_prob_3y decimal(10, 4),
    mc_default_prob_4y decimal(10, 4),
    mc_default_prob_5y decimal(10, 4),
    mc_distance_to_default decimal(10, 4),  -- DD with N(-DD) = Monte Carlo 1-year PD
    mc_barrier text,                        -- 'ladder' (10-K maturities) or 'flat'
    foreign key (filing_date) references income_statement(statement_date),
    foreign key (filing_date) references balance_sheet(statement_date),
    foreign key (filing_date) references cashflow_statement(statement_date)
);

create index if not exists idx_calc_filing_date on calc(filing_date);

-- upgrades for databases made by older versions (no-ops on a new one)
alter table calc
    add column if not exists bc_market_val_assets BIGINT,
    add column if not exists bc_asset_vol NUMERIC(10, 9),
    add column if not exists bc_distance_to_default decimal(10, 4),
    add column if not exists bc_default_prob decimal(10, 4),
    add column if not exists mc_default_prob_1y decimal(10, 4),
    add column if not exists mc_default_prob_2y decimal(10, 4),
    add column if not exists mc_default_prob_3y decimal(10, 4),
    add column if not exists mc_default_prob_4y decimal(10, 4),
    add column if not exists mc_default_prob_5y decimal(10, 4),
    add column if not exists mc_distance_to_default decimal(10, 4),
    add column if not exists mc_barrier text;

-- debt structure as of the latest 10-K, researched by Claude on the web (one row per 10-K)
-- period_end = the 10-K's balance-sheet date; lines up with statement_date.
-- All amounts in USD; NULL = not disclosed. Feeds the KMV Monte Carlo step-up
-- barrier: each calc row uses the latest 10-K with period_end <= its filing_date.
create table if not exists debt_structure (
    period_end date primary key,
    accession_number text not null,
    filing_date date,
    principal_year_1 bigint,
    principal_year_2 bigint,
    principal_year_3 bigint,
    principal_year_4 bigint,
    principal_year_5 bigint,
    principal_thereafter bigint,
    commercial_paper bigint,
    revolver_drawn bigint,
    undrawn_committed_lines bigint,
    notes text,
    model text not null,
    extracted_at timestamptz not null default now()
);
