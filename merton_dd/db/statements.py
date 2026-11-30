"""Reads/writes for the income_statement, balance_sheet and cashflow_statement tables."""
from datetime import date
from typing import Any, Dict, List, Optional

from psycopg2 import extras, sql

from merton_dd.db.connection import transaction

STATEMENT_TABLES = {
    "income": "income_statement",
    "cashflow": "cashflow_statement",
    "balance": "balance_sheet",
}

ALL_TABLES = ["calc", "income_statement", "cashflow_statement", "balance_sheet", "debt_structure"]

_COMMON_DATES_CTE = """
    WITH common_dates AS (
        SELECT statement_date FROM income_statement
        INTERSECT
        SELECT statement_date FROM balance_sheet
        INTERSECT
        SELECT statement_date FROM cashflow_statement
    )
"""

# Keep only dates present in all three statements.
SYNC_DATES_SQL = ";\n".join(
    f"{_COMMON_DATES_CTE} DELETE FROM {table} "
    f"WHERE statement_date NOT IN (SELECT statement_date FROM common_dates)"
    for table in ("income_statement", "balance_sheet", "cashflow_statement")
) + ";"

# One calc row per filing, valued on its own period-end date.
SEED_FILING_ROWS_SQL = """
    INSERT INTO calc (statement_date, filing_date)
    SELECT statement_date, statement_date FROM income_statement;
"""

# Plus a row for today's valuation date, using the most recent filing on or
# before it. Skipped if there is no such filing or the date is already a row.
SEED_LATEST_ROW_SQL = """
    INSERT INTO calc (statement_date, filing_date)
    SELECT %(latest)s, MAX(statement_date) FROM income_statement
    WHERE statement_date <= %(latest)s
    HAVING MAX(statement_date) IS NOT NULL
    ON CONFLICT (statement_date) DO NOTHING;
"""

FETCH_CALC_DATES_SQL = "SELECT statement_date FROM calc ORDER BY statement_date DESC;"


def clear_database() -> None:
    with transaction() as cur:
        for table in ALL_TABLES:
            cur.execute(
                sql.SQL("TRUNCATE TABLE {} RESTART IDENTITY CASCADE;").format(sql.Identifier(table))
            )


def insert_statements(data_list: List[Dict[str, Any]], statement_type: str) -> None:
    """Bulk-insert rows from get_company_financials() into the matching statement table."""
    if not data_list:
        print("Input list is empty. No data to insert.")
        return
    if statement_type not in STATEMENT_TABLES:
        raise ValueError(f"Unknown statement type: {statement_type!r}")

    columns = list(data_list[0].keys())
    rows = [tuple(row[c] for c in columns) for row in data_list]
    query = sql.SQL("INSERT INTO {} ({}) VALUES %s").format(
        sql.Identifier(STATEMENT_TABLES[statement_type]),
        sql.SQL(", ").join(map(sql.Identifier, columns)),
    )

    print(f"Attempting to insert {len(rows)} records...")
    with transaction("Database Error") as cur:
        extras.execute_values(cur, query, rows, page_size=1000)


def build_calc_rows(latest: Optional[date]) -> List[date]:
    """
    Drops filings not present in all three statements, then seeds calc with one
    row per remaining filing plus one for `latest` (the last NYSE close), which
    uses the most recent filing's figures via calc.filing_date.

    The statement tables are left holding only real SEC filings.
    Returns the calc valuation dates, newest first.
    """
    dates: List[date] = []
    with transaction() as cur:
        cur.execute(SYNC_DATES_SQL)
        cur.execute(SEED_FILING_ROWS_SQL)
        if latest is not None:
            cur.execute(SEED_LATEST_ROW_SQL, {"latest": latest})
        cur.execute(FETCH_CALC_DATES_SQL)
        dates = [row[0] for row in cur.fetchall()]
    return dates
