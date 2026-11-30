"""Reads/writes for the debt_structure table.

One row per 10-K, keyed by its balance-sheet date (period_end), which lines up
with statement_date in the statement tables. Not linked by a foreign key: the
row is written right after the database is cleared, before any statements exist.
"""
from dataclasses import dataclass
from datetime import date
from typing import List, Optional, Tuple

from merton_dd.db.connection import transaction

MATURITY_COLUMNS = [
    "principal_year_1", "principal_year_2", "principal_year_3",
    "principal_year_4", "principal_year_5", "principal_thereafter",
]
FUNDING_COLUMNS = ["commercial_paper", "revolver_drawn", "undrawn_committed_lines"]
VALUE_COLUMNS = MATURITY_COLUMNS + FUNDING_COLUMNS


@dataclass
class DebtStructure:
    period_end: date
    accession_number: str
    filing_date: Optional[date]
    principal_year_1: Optional[int]
    principal_year_2: Optional[int]
    principal_year_3: Optional[int]
    principal_year_4: Optional[int]
    principal_year_5: Optional[int]
    principal_thereafter: Optional[int]
    commercial_paper: Optional[int]
    revolver_drawn: Optional[int]
    undrawn_committed_lines: Optional[int]
    notes: Optional[str]
    model: str

    def maturity_schedule(self) -> List[Tuple[float, Optional[int]]]:
        """
        (years after period_end, principal due) for each bucket. Year k's
        principal is placed at t = k (end of that fiscal year); "thereafter" has
        no date, so it is returned as t = inf. The Monte Carlo barrier does not
        call this: it reads principal_year_2..5 straight from SQL
        (calc.load_monte_carlo_inputs) and leaves "thereafter" long-term.
        """
        amounts = [getattr(self, c) for c in MATURITY_COLUMNS]
        return list(zip([1.0, 2.0, 3.0, 4.0, 5.0, float("inf")], amounts))

    @property
    def short_term_borrowings(self) -> Optional[int]:
        """Commercial paper + drawn revolver, or None if neither is known."""
        parts = [self.commercial_paper, self.revolver_drawn]
        return None if all(p is None for p in parts) else sum(p or 0 for p in parts)


def insert_debt_structure(row: DebtStructure) -> None:
    columns = ["period_end", "accession_number", "filing_date", *VALUE_COLUMNS, "notes", "model"]
    values = [getattr(row, c) for c in columns]
    with transaction("Database Error") as cur:
        cur.execute(
            f"INSERT INTO debt_structure ({', '.join(columns)}) "
            f"VALUES ({', '.join(['%s'] * len(columns))})",
            values,
        )


def load_latest_debt_structure() -> Optional[DebtStructure]:
    rows: List = []
    with transaction() as cur:
        cur.execute(
            "SELECT period_end, accession_number, filing_date, "
            f"{', '.join(VALUE_COLUMNS)}, notes, model "
            "FROM debt_structure ORDER BY period_end DESC LIMIT 1;"
        )
        rows = cur.fetchall()
    return DebtStructure(*rows[0]) if rows else None
