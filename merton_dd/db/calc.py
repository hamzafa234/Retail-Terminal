"""Reads/writes for the calc table (model inputs and outputs).

Each calc row is one valuation date (calc.statement_date, the primary key).
calc.filing_date says which SEC filing supplies its balance-sheet and share
figures: the row's own filing, or for the latest-close row, the most recent one.
It is a foreign key to all three statement tables.

Every value is written and read together with its valuation date, so deleted
rows can never shift values onto the wrong row.
"""
from datetime import date
from typing import Iterable, List, Optional, Tuple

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

    This is the constant KMV barrier H. The debt_structure table (maturity ladder,
    commercial paper, revolver, undrawn lines) is stored for a future Monte Carlo
    barrier and is not used here yet.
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


def _float_or_none(x) -> Optional[float]:
    return None if x is None else float(x)


def load_results() -> List[Tuple[date, Optional[float], Optional[float], Optional[float], Optional[float]]]:
    """
    (statement_date, merton_dd, merton_pd, black_cox_dd, black_cox_pd), newest first,
    for every row where at least one model produced a probability. A model that
    failed on a row gives None for that row.
    """
    rows: List = []
    with transaction() as cur:
        cur.execute("""
            SELECT statement_date, distance_to_default, dtd_value,
                   bc_distance_to_default, bc_default_prob
            FROM calc
            WHERE dtd_value IS NOT NULL OR bc_default_prob IS NOT NULL
            ORDER BY statement_date DESC;
        """)
        rows = cur.fetchall()
    return [(r[0], *(_float_or_none(v) for v in r[1:])) for r in rows]
