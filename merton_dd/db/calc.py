"""Reads/writes for the calc table (model inputs and outputs).

Each calc row is one valuation date (calc.statement_date, the primary key).
calc.filing_date says which SEC filing supplies its balance-sheet and share
figures: the row's own filing, or for the latest-close row, the most recent one.
It is a foreign key to all three statement tables.

Every value is written and read together with its valuation date, so deleted
rows can never shift values onto the wrong row.
"""
from datetime import date
from typing import Iterable, List, NamedTuple, Optional, Tuple

from psycopg2 import extras, sql

from merton_dd.db.connection import transaction


def write_column(column: str, values_by_date: Iterable[Tuple[date, object]]) -> None:
    """Write (statement_date, value) pairs into calc.<column>."""
    rows = [(val, d) for d, val in values_by_date]
    if not rows:
        return
    query = sql.SQL("""
        UPDATE calc AS c
        SET {col} = data.new_val
        FROM (VALUES %s) AS data (new_val, statement_date)
        WHERE c.statement_date = data.statement_date;
    """).format(col=sql.Identifier(column))
    with transaction() as cur:
        extras.execute_values(cur, query, rows)


def compute_default_points() -> None:
    """
    default_point = current liabilities + 0.5 * long-term debt, from the row's filing.

    This is the constant KMV barrier H used by Merton and Black-Cox. The KMV
    Monte Carlo model starts from it and steps it up with the 10-K maturity
    ladder (models.monte_carlo).
    """
    with transaction() as cur:
        cur.execute("""
            UPDATE calc c
            SET default_point = COALESCE(bs.total_current_liabilities, 0)
                              + 0.5 * COALESCE(bs.long_term_debt, 0)
            FROM balance_sheet bs
            WHERE bs.statement_date = c.filing_date;
        """)


def compute_market_caps() -> None:
    """market_cap = share_price (on the valuation date) * shares_outstanding (from the filing)."""
    with transaction("Error while processing") as cur:
        cur.execute("""
            UPDATE calc c
            SET market_cap = c.share_price * inc.shares_outstanding
            FROM income_statement inc
            WHERE inc.statement_date = c.filing_date;
        """)


def remove_rows_without_default_point() -> None:
    with transaction() as cur:
        cur.execute("DELETE FROM calc WHERE default_point = 0;")
        print(f"Successfully deleted {cur.rowcount} rows with default_point = 0")


def load_merton_inputs() -> List[Tuple[date, float, float, float, float]]:
    """
    (statement_date, market_cap, volatility, default_point, riskfreerate) for every
    row that has all four inputs, newest first. Rows missing an input are skipped
    rather than crashing the solver.
    """
    rows: List = []
    with transaction() as cur:
        cur.execute("""
            SELECT statement_date, market_cap, volatility, default_point, riskfreerate
            FROM calc
            WHERE market_cap IS NOT NULL
              AND volatility IS NOT NULL
              AND default_point IS NOT NULL
              AND riskfreerate IS NOT NULL
            ORDER BY statement_date DESC;
        """)
        rows = cur.fetchall()
    # Postgres NUMERIC comes back as Decimal; the solver needs floats.
    return [(r[0], float(r[1]), float(r[2]), float(r[3]), float(r[4])) for r in rows]


def compute_distance_to_default() -> List[Tuple[date, Optional[float]]]:
    """Computes DD in SQL (T = 1); returns (statement_date, dd) newest first, dd None where undefined."""
    rows: List = []
    with transaction() as cur:
        cur.execute("""
            UPDATE calc
            SET distance_to_default = CASE
                WHEN market_val_assets <= 0 OR default_point <= 0 OR asset_vol <= 0 THEN NULL
                -- ::NUMERIC: both columns are BIGINT, and BIGINT / BIGINT is integer division.
                WHEN market_val_assets::NUMERIC / default_point < 1e-300 THEN -700.0
                ELSE (LN(market_val_assets::NUMERIC / default_point)
                      + (riskfreerate - 0.5 * POWER(asset_vol, 2)) * 1.0)
                     / (asset_vol * SQRT(1.0))
            END
            RETURNING statement_date, distance_to_default;
        """)
        rows = cur.fetchall()
    # RETURNING has no guaranteed order, so sort here.
    return sorted(((r[0], None if r[1] is None else float(r[1])) for r in rows), reverse=True)


def load_monte_carlo_inputs() -> List[Tuple]:
    """
    Per solved row, newest first:
    (statement_date, filing_date, V_A, sigma_A, r, default_point, debt_period_end,
     principal_year_2, principal_year_3, principal_year_4, principal_year_5).

    Uses Black-Cox's solved asset value and volatility. Each row gets the most
    recent 10-K ladder on or before its own filing (a later 10-Q's rows, including
    the latest close, use the last 10-K); the debt columns are NULL where there
    is no such 10-K.
    """
    rows: List = []
    with transaction() as cur:
        cur.execute("""
            SELECT c.statement_date, c.filing_date, c.bc_market_val_assets, c.bc_asset_vol,
                   c.riskfreerate, c.default_point, ds.period_end,
                   ds.principal_year_2, ds.principal_year_3, ds.principal_year_4, ds.principal_year_5
            FROM calc c
            LEFT JOIN LATERAL (
                SELECT * FROM debt_structure d
                WHERE d.period_end <= c.filing_date
                ORDER BY d.period_end DESC
                LIMIT 1
            ) ds ON TRUE
            WHERE c.bc_market_val_assets IS NOT NULL
              AND c.bc_asset_vol IS NOT NULL
              AND c.riskfreerate IS NOT NULL
              AND c.default_point > 0
            ORDER BY c.statement_date DESC;
        """)
        rows = cur.fetchall()
    return rows


def load_spread_inputs() -> List[Tuple]:
    """
    Per row with a default point and rate, newest first:
    (statement_date, merton V_A, merton sigma_A, black-cox V_A, black-cox sigma_A, r, default_point)
    as floats, None where that model has no solution for the row.
    """
    rows: List = []
    with transaction() as cur:
        cur.execute("""
            SELECT statement_date, market_val_assets, asset_vol, bc_market_val_assets, bc_asset_vol,
                   riskfreerate, default_point
            FROM calc
            WHERE riskfreerate IS NOT NULL AND default_point > 0
            ORDER BY statement_date DESC;
        """)
        rows = cur.fetchall()
    return [(r[0], *(_float_or_none(v) for v in r[1:])) for r in rows]


def _float_or_none(x) -> Optional[float]:
    return None if x is None else float(x)


class Result(NamedTuple):
    date: date
    merton_dd: Optional[float]
    merton_pd: Optional[float]
    black_cox_dd: Optional[float]
    black_cox_pd: Optional[float]
    mc_dd: Optional[float]                       # equivalent DD of the 1-year Monte Carlo PD
    mc_pd: Optional[float]                       # 1-year Monte Carlo PD
    mc_term: Tuple[Optional[float], ...]         # cumulative PD, years 1-5
    mc_barrier: Optional[str]                    # 'ladder' or 'flat'


def load_results() -> List[Result]:
    """
    One Result per row where at least one model produced a probability, newest
    first. A model that failed on a row gives None for that row.
    """
    rows: List = []
    with transaction() as cur:
        cur.execute("""
            SELECT statement_date, distance_to_default, dtd_value,
                   bc_distance_to_default, bc_default_prob,
                   mc_distance_to_default, mc_default_prob_1y, mc_default_prob_2y,
                   mc_default_prob_3y, mc_default_prob_4y, mc_default_prob_5y, mc_barrier
            FROM calc
            WHERE dtd_value IS NOT NULL OR bc_default_prob IS NOT NULL OR mc_default_prob_1y IS NOT NULL
            ORDER BY statement_date DESC;
        """)
        rows = cur.fetchall()
    results = []
    for r in rows:
        f = [_float_or_none(v) for v in r[1:11]]
        results.append(Result(r[0], f[0], f[1], f[2], f[3], f[4], f[5], tuple(f[5:10]), r[11]))
    return results
