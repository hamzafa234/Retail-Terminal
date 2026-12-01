"""Interactive command-line entry point."""
from datetime import date
from typing import Optional, Tuple

import sys

import pandas as pd
import psycopg2
import requests

from merton_dd import config, pipeline
from merton_dd.data import bonds
from merton_dd.data.sec import lookup_company_name
from merton_dd.db.schema import ensure_schema
from merton_dd.plotting import (
    plot_default_probabilities,
    print_bond_summary,
    print_comparison_table,
    print_spread_comparison,
    print_term_structure,
)


def prompt_ticker() -> Optional[str]:
    while True:
        ticker = input("Enter ticker symbol (or 'exit' to quit): ").strip().upper()
        if ticker == "EXIT":
            print("Exiting...")
            return None
        if ticker:
            return ticker
        print("Error: Please enter a valid ticker symbol\n")


def prompt_years(low: int = 1, high: int = 10) -> int:
    while True:
        raw = input(f"Enter number of years of data ({low}-{high}): ").strip()
        try:
            years = int(raw)
        except ValueError:
            print("Error: Please enter a valid number")
            continue
        if low <= years <= high:
            return years
        print(f"Error: Please enter a number between {low} and {high}")


def prompt_bond(listed: pd.DataFrame) -> Optional[bonds.Bond]:
    """Numbered list of the company's bonds; the user types a number, or Enter to skip."""
    listed = listed.reset_index(drop=True)
    bonds.print_search(listed, "", numbered=True)
    while True:
        raw = input(f"\nPick a bond to compare with the models (1-{len(listed)}), "
                    "or press Enter to skip: ").strip()
        if not raw:
            return None
        if raw.isdigit() and 1 <= int(raw) <= len(listed):
            try:
                return bonds.bond_from_row(listed.iloc[int(raw) - 1])
            except bonds.BondDataError as e:
                print(f"  {e}")
                continue
        print("  Not a number from the list.")


def choose_bond(ticker: str) -> Tuple[Optional[bonds.Bond], Optional[bonds.FinraTrace]]:
    """
    Search FINRA for the company's outstanding bonds and let the user pick one,
    before any math is done. Returns (None, None) if the user skips or FINRA
    can't be reached; the run then shows the models alone.
    """
    try:
        query = bonds.search_name(lookup_company_name(ticker) or ticker)
        print(f"\nLooking up {query} bonds on FINRA...")
        trace = bonds.FinraTrace()
        listed = bonds.finra_search(trace, query)
        while listed.empty:
            query = input(f"No outstanding bonds found for '{query}'. Type another issuer name "
                          "to search (e.g. a finance subsidiary), or press Enter to skip: ").strip()
            if not query:
                return None, None
            listed = bonds.finra_search(trace, query)
        bond = prompt_bond(listed)
        return (bond, trace) if bond else (None, None)
    except (bonds.BondDataError, requests.RequestException) as e:
        print(f"Bond comparison skipped ({type(e).__name__}): {e}")
        return None, None


def startup_checks() -> None:
    """Settings and database, before any prompts, so a setup problem shows up straight away."""
    try:
        config.check()
    except config.ConfigError as e:
        sys.exit(f"Setup problem: {e}")
    try:
        ensure_schema()
    except psycopg2.OperationalError as e:
        sys.exit(
            f"Can't connect to Postgres at {config.DB_HOST}:{config.DB_PORT} as {config.DB_USER}.\n"
            "Start it with `docker compose up -d db`, or check the DB_* settings in .env.\n"
            f"Details: {str(e).strip()}"
        )


def main() -> None:
    startup_checks()
    ticker = prompt_ticker()
    if ticker is None:
        return
    years = prompt_years()
    bond, trace = choose_bond(ticker)

    results = pipeline.run(ticker, years)
    if not results:
        print("No results: none of the models could be solved for any date.")
        return

    spread = None
    if bond:
        start = min(r.date for r in results).isoformat()
        print(f"Downloading {bond.label} prices from FINRA and Treasury yields from FRED...")
        try:
            spread, _ = bonds.fetch_spread(bond, start, date.today().isoformat(), trace)
        except (bonds.BondDataError, requests.RequestException) as e:
            print(f"Bond chart skipped ({type(e).__name__}): {e}")

    model_spreads = None
    if spread is not None:
        print(f"Pricing the bond with each model (spread to its {bond.maturity:%Y-%m-%d} maturity)...")
        model_spreads = pipeline.model_spreads(bond.maturity.date())

    plot_default_probabilities(results, ticker, bond, spread, model_spreads=model_spreads)
    print_comparison_table(results, spread)
    print_term_structure(results)
    if spread is not None:
        print_bond_summary(bond, spread)
        if model_spreads is not None and not model_spreads.empty:
            print_spread_comparison(model_spreads, spread)


if __name__ == "__main__":
    main()
