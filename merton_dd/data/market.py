"""Market data from Yahoo Finance: prices and Treasury yields."""
from datetime import timedelta
from typing import List, Optional

import pandas as pd
import yfinance as yf


def get_price_history(ticker_symbol: str, start, end) -> pd.DataFrame:
    """One yfinance request for daily closes from start up to 8 days after end.

    Returns a DataFrame with "Date" and "Close" columns sorted by date (empty if
    Yahoo has nothing). The 8-day tail lets closes_on() roll a date that falls on
    a weekend/holiday forward to the next trading day.
    """
    history = yf.Ticker(ticker_symbol).history(
        start=start.strftime("%Y-%m-%d"),
        end=(end + timedelta(days=8)).strftime("%Y-%m-%d"),
    )
    if history.empty:
        return pd.DataFrame(columns=["Date", "Close"])

    history.index = history.index.tz_localize(None)
    history = history[["Close"]].reset_index().sort_values("Date")
    history["Date"] = history["Date"].dt.as_unit("ns")
    return history


def get_closing_prices(ticker_symbol: str, target_dates: list) -> List[Optional[float]]:
    """Close on each target date, or the next trading day if the market was shut."""
    if not target_dates:
        return []
    history = get_price_history(ticker_symbol, min(target_dates), max(target_dates))
    return closes_on(history, target_dates)


def closes_on(history: pd.DataFrame, target_dates: list) -> List[Optional[float]]:
    """Look up closes in an already-fetched history (no network), keeping input order."""
    if not target_dates:
        return []
    if history.empty:
        return [None] * len(target_dates)

    requests_df = pd.DataFrame({
        "requested_date": pd.to_datetime(target_dates),
        "original_order": range(len(target_dates)),
    })
    requests_df["requested_date"] = requests_df["requested_date"].dt.as_unit("ns")
    requests_df = requests_df.sort_values("requested_date")

    merged = pd.merge_asof(
        requests_df, history,
        left_on="requested_date", right_on="Date", direction="forward",
    )
    return merged.sort_values("original_order")["Close"].round(3).tolist()


def get_treasury_yields(target_dates: list) -> List[Optional[float]]:
    """10-year Treasury yield (^TNX) as a decimal, back-filled over non-trading days."""
    if not target_dates:
        return []

    ordered = sorted(target_dates)
    history = yf.Ticker("^TNX").history(
        start=ordered[0].strftime("%Y-%m-%d"),
        end=(ordered[-1] + pd.Timedelta(days=7)).strftime("%Y-%m-%d"),
    )
    if history.empty:
        return [None] * len(target_dates)

    history.index = history.index.tz_localize(None)
    series = history["Close"].reindex(target_dates, method="bfill")
    return [round(float(v) / 100, 5) if pd.notnull(v) else None for v in series]
