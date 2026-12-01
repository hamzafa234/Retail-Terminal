"""End-to-end run for one ticker: fetch statements, build model inputs, solve Merton and Black-Cox, store results.

Values are always passed to the database as (statement_date, value) pairs,
never by list position, so rows that are skipped or deleted can't shift data
onto the wrong date.
"""
from datetime import date
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

from merton_dd.data.market import closes_on, get_closing_prices, get_price_history, get_treasury_yields
from merton_dd.data.debt_structure import (
    DEBT_MODEL,
    extract_debt_structure,
    find_latest_10k,
)
from merton_dd.data.sec import get_company_financials, lookup_cik
from merton_dd.data.trading_calendar import get_last_n_trading_days, get_last_nyse_close_date
from merton_dd.db import calc as calc_db
from merton_dd.db import debt as debt_db
from merton_dd.db import statements as statements_db
from merton_dd.models.merton import (
    black_cox_default_probability,
    default_probabilities,
    equivalent_distance_to_default,
    solve_black_cox,
    solve_merton,
)
from merton_dd.models import monte_carlo, spreads
from merton_dd.models.volatility import annualized_volatility

HORIZON_YEARS = 1


def load_debt_structure(ticker: str) -> Optional[debt_db.DebtStructure]:
    """
    The run's one Claude call: Claude researches the debt structure as of the
    latest 10-K on the web, and it goes into debt_structure. Any failure (no API key, network, refusal) is reported and
    the run carries on: the Monte Carlo then uses the flat barrier for every row.
    """
    try:
        cik = lookup_cik(ticker)
        tenk = find_latest_10k(cik) if cik else None
        if tenk is None:
            print(f"Debt structure skipped: no 10-K found for {ticker}.")
            return None
        print(f"Researching the debt structure as of the {tenk.period_end} 10-K on the web with {DEBT_MODEL}...")
        extracted, model = extract_debt_structure(ticker, tenk.period_end)
    except Exception as e:   # anything from requests, the Anthropic SDK or the checks above
        print(f"Debt structure skipped ({type(e).__name__}): {e}")
        return None

    row = debt_db.DebtStructure(
        period_end=tenk.period_end,
        accession_number=tenk.accession_number,
        filing_date=tenk.filing_date,
        model=model,
        **extracted.model_dump(),
    )
    debt_db.insert_debt_structure(row)
    return row


def load_statements(ticker: str, years: int) -> None:
    for statement_type in ("income", "cashflow", "balance"):
        rows = get_company_financials(ticker, statement_type, years=years)
        statements_db.insert_statements(rows, statement_type)


def equity_volatilities(ticker: str, dates: List[date]) -> List[float]:
    """Trailing one-year equity volatility as of each date.

    Fetches the full price history once, then slices each date's window locally.
    """
    if not dates:
        return []
    windows = [get_last_n_trading_days(d) for d in dates]
    history = get_price_history(ticker, min(w[0] for w in windows), max(w[-1] for w in windows))
    return [annualized_volatility(closes_on(history, window)) for window in windows]


def write_market_inputs(ticker: str, dates: List[date]) -> None:
    calc_db.write_column("volatility", zip(dates, equity_volatilities(ticker, dates)))
    calc_db.write_column("share_price", zip(dates, get_closing_prices(ticker, dates)))
    calc_db.write_column("riskfreerate", zip(dates, get_treasury_yields(dates)))


def _known(dates, values):
    """(date, value) pairs, dropping NaN/None (e.g. a solver that didn't converge).

    Skipped rows just stay NULL in calc, which is what they started as.
    """
    for d, v in zip(dates, values):
        if v is not None and np.isfinite(v):
            yield d, v


def solve_and_store_merton(inputs) -> None:
    dates, caps, vols, default_points, rates = (list(col) for col in zip(*inputs))
    asset_values, asset_vols = solve_merton(caps, vols, default_points, rates, HORIZON_YEARS)

    # The solvers return plain floats when there is a single row.
    asset_values = np.atleast_1d(asset_values)
    asset_vols = np.atleast_1d(asset_vols)

    calc_db.write_column("market_val_assets", ((d, int(v)) for d, v in _known(dates, asset_values)))
    calc_db.write_column("asset_vol", ((d, float(s)) for d, s in _known(dates, asset_vols)))


def store_merton_probabilities() -> None:
    distances = [(d, dd) for d, dd in calc_db.compute_distance_to_default() if dd is not None]
    if not distances:
        return
    dates, dds = zip(*distances)
    calc_db.write_column("dtd_value", zip(dates, default_probabilities(dds)))


def solve_and_store_black_cox(inputs) -> None:
    """
    Black-Cox first-passage model on the same inputs as Merton. The default point
    is used as both the barrier H and the debt face value (solve_black_cox's default).
    PD is risk-neutral (drift = r), matching how the Merton DD is computed.
    """
    dates, caps, vols, default_points, rates = (list(col) for col in zip(*inputs))
    asset_values, asset_vols = solve_black_cox(caps, vols, default_points, rates, HORIZON_YEARS)
    asset_values = np.atleast_1d(asset_values)
    asset_vols = np.atleast_1d(asset_vols)

    pds = np.atleast_1d(black_cox_default_probability(
        asset_values, asset_vols, default_points, HORIZON_YEARS, rates))
    dds = np.atleast_1d(equivalent_distance_to_default(pds))

    calc_db.write_column("bc_market_val_assets", ((d, int(v)) for d, v in _known(dates, asset_values)))
    calc_db.write_column("bc_asset_vol", ((d, float(s)) for d, s in _known(dates, asset_vols)))
    calc_db.write_column("bc_distance_to_default", ((d, round(float(x), 4)) for d, x in _known(dates, dds)))
    calc_db.write_column("bc_default_prob", ((d, round(float(p), 4)) for d, p in _known(dates, pds)))


def _monte_carlo_barrier(row) -> Tuple[np.ndarray, np.ndarray, bool]:
    """(barrier times, levels, has_ladder) for one load_monte_carlo_inputs() row."""
    d, filing, _V, _sigma, _r, default_point, debt_period, *ladder = row
    principal = dict(zip((2, 3, 4, 5), ladder)) if debt_period is not None else None
    has_ladder = principal is not None and any(v is not None for v in principal.values())
    times, levels = monte_carlo.step_up_barrier(
        float(default_point),
        {k: float(v) for k, v in principal.items() if v is not None} if has_ladder else None,
        years_since_10k=(d - debt_period).days / 365.25 if has_ladder else 0.0,
        balance_sheet_years_after_10k=(filing - debt_period).days / 365.25 if has_ladder else 0.0,
    )
    return times, levels, has_ladder


def solve_and_store_monte_carlo() -> None:
    """
    KMV Monte Carlo: Black-Cox's solved asset value and volatility, simulated
    against a barrier that steps up as the 10-K maturity ladder comes due
    (models.monte_carlo). Rows without a ladder use the flat KMV barrier.
    """
    columns = {h: [] for h in monte_carlo.HORIZON_YEARS}
    dds, barriers = [], []
    for row in calc_db.load_monte_carlo_inputs():
        d, _filing, V, sigma, r = row[:5]
        times, levels, has_ladder = _monte_carlo_barrier(row)
        pds = monte_carlo.default_probabilities(float(V), float(sigma), float(r), times, levels)
        for h in monte_carlo.HORIZON_YEARS:
            columns[h].append((d, round(pds[h], 4)))
        dds.append((d, round(float(equivalent_distance_to_default(pds[1])), 4)) if pds[1] > 0 else (d, None))
        barriers.append((d, "ladder" if has_ladder else "flat"))

    for h, values in columns.items():
        calc_db.write_column(f"mc_default_prob_{h}y", values)
    calc_db.write_column("mc_distance_to_default", [(d, v) for d, v in dds if v is not None])
    calc_db.write_column("mc_barrier", barriers)


def model_spreads(maturity: date, lgd: float = spreads.LGD) -> pd.DataFrame:
    """
    Each model's credit spread (bp) for a bond maturing on `maturity`, on every
    valuation date in calc that is before it. Uses each model's solved asset value
    and volatility and its cumulative risk-neutral PD to the bond's maturity
    (models.spreads). Columns: years_left, merton_bp, black_cox_bp, mc_bp (NaN
    where that model has no solution); indexed by date, oldest first.

    The Monte Carlo barrier steps up only within the 10-K ladder's 5 years; past
    that it stays at its last level.
    """
    rows: dict = {}
    for d, V, s, V_bc, s_bc, r, H in calc_db.load_spread_inputs():
        T = (maturity - d).days / 365.25
        if T < 1 / monte_carlo.STEPS_PER_YEAR:   # matured, or under a week left
            continue
        merton = (spreads.spread_bp(spreads.merton_default_probability(V, s, H, r, T), T, lgd)
                  if V and s else np.nan)
        black_cox = (spreads.spread_bp(float(black_cox_default_probability(V_bc, s_bc, H, T, r)), T, lgd)
                     if V_bc and s_bc else np.nan)
        rows[d] = {"years_left": T, "merton_bp": merton, "black_cox_bp": black_cox, "mc_bp": np.nan}

    for row in calc_db.load_monte_carlo_inputs():
        d, _filing, V, sigma, r = row[:5]
        if d not in rows:
            continue
        T = rows[d]["years_left"]
        times, levels, _ = _monte_carlo_barrier(row)
        pd_T = monte_carlo.default_probabilities(float(V), float(sigma), float(r), times, levels,
                                                 horizons=(T,))[T]
        rows[d]["mc_bp"] = spreads.spread_bp(pd_T, T, lgd)

    frame = pd.DataFrame.from_dict(rows, orient="index",
                                   columns=["years_left", "merton_bp", "black_cox_bp", "mc_bp"])
    frame.index = pd.to_datetime(frame.index)
    return frame.sort_index()


def run(ticker: str, years: int) -> List[calc_db.Result]:
    """
    Runs Merton, Black-Cox and KMV Monte Carlo. Returns one calc_db.Result per
    date, newest first; a value is None where that model had no result.
    """
    statements_db.clear_database()
    load_debt_structure(ticker)   # the one LLM call, before anything else
    load_statements(ticker, years)

    dates = statements_db.build_calc_rows(get_last_nyse_close_date())

    write_market_inputs(ticker, dates)
    calc_db.compute_default_points()
    calc_db.compute_market_caps()

    # Drop unusable rows *before* solving, so the solvers only see real data.
    calc_db.remove_rows_without_default_point()
    inputs = calc_db.load_merton_inputs()
    if not inputs:
        raise RuntimeError("No rows have complete inputs (market cap, volatility, default point, rate).")

    solve_and_store_merton(inputs)
    store_merton_probabilities()
    solve_and_store_black_cox(inputs)
    solve_and_store_monte_carlo()

    return calc_db.load_results()
