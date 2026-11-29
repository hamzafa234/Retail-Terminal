"""Market-data helpers, with yfinance replaced by fake price histories."""
from datetime import date

import pandas as pd
import pytest

from merton_dd.data import market


def fake_history(closes):
    """closes: {date: close} -> a DataFrame shaped like yfinance's Ticker.history()."""
    idx = pd.DatetimeIndex([pd.Timestamp(d) for d in closes], name="Date").tz_localize("America/New_York")
    return pd.DataFrame({"Close": list(closes.values())}, index=idx)


@pytest.fixture
def fake_ticker(monkeypatch):
    def install(closes):
        class FakeTicker:
            def __init__(self, symbol):
                pass

            def history(self, start, end):
                return fake_history(closes)
        monkeypatch.setattr(market.yf, "Ticker", FakeTicker)
    return install


def test_closing_prices_use_next_trading_day_and_keep_input_order(fake_ticker):
    # Fri 2025-10-03, Mon 2025-10-06, Tue 2025-10-07
    fake_ticker({date(2025, 10, 3): 10.0, date(2025, 10, 6): 11.0, date(2025, 10, 7): 12.0})
    requested = [date(2025, 10, 7), date(2025, 10, 4), date(2025, 10, 3)]   # Sat -> Mon
    assert market.get_closing_prices("TEST", requested) == [12.0, 11.0, 10.0]


def test_closing_prices_empty_history_gives_nones(fake_ticker):
    fake_ticker({})
    assert market.get_closing_prices("TEST", [date(2025, 10, 3)]) == [None]


def test_closing_prices_no_dates():
    assert market.get_closing_prices("TEST", []) == []


def test_treasury_yields_are_decimals_and_backfilled(fake_ticker):
    fake_ticker({date(2025, 10, 3): 4.25, date(2025, 10, 6): 4.30})
    # Pass pandas Timestamps, as the pipeline's dates are matched against the history index.
    requested = [pd.Timestamp(2025, 10, 3), pd.Timestamp(2025, 10, 5)]      # Sun -> Mon
    assert market.get_treasury_yields(requested) == [0.0425, 0.043]


def test_closes_on_slices_a_prefetched_history_without_refetching(fake_ticker):
    fake_ticker({date(2025, 10, 3): 10.0, date(2025, 10, 6): 11.0, date(2025, 10, 7): 12.0})
    history = market.get_price_history("TEST", date(2025, 10, 3), date(2025, 10, 7))
    assert market.closes_on(history, [date(2025, 10, 4), date(2025, 10, 7)]) == [11.0, 12.0]
    assert market.closes_on(history, []) == []
    assert market.closes_on(market.pd.DataFrame(columns=["Date", "Close"]), [date(2025, 10, 3)]) == [None]


def test_equity_volatilities_fetch_once_and_match_per_window_results(monkeypatch):
    """One yfinance request for all dates, same numbers as fetching each window separately."""
    import numpy as np

    from merton_dd import pipeline
    from merton_dd.data.trading_calendar import get_last_n_trading_days

    days = pd.bdate_range("2022-01-01", "2025-12-31")
    rng = np.random.default_rng(0)
    closes = dict(zip(days.date, 100 * np.exp(np.cumsum(rng.normal(0, 0.01, len(days))))))

    calls = []

    class FakeTicker:
        def __init__(self, symbol):
            pass

        def history(self, start, end):
            calls.append((start, end))
            s, e = pd.Timestamp(start).date(), pd.Timestamp(end).date()
            return fake_history({d: c for d, c in closes.items() if s <= d < e})

    monkeypatch.setattr(market.yf, "Ticker", FakeTicker)

    dates = [date(2025, 9, 30), date(2024, 12, 31), date(2025, 3, 31)]
    vols = pipeline.equity_volatilities("TEST", dates)
    assert len(calls) == 1

    expected = [pipeline.annualized_volatility(market.get_closing_prices("TEST", get_last_n_trading_days(d)))
                for d in dates]
    assert vols == expected


def test_equity_volatilities_no_dates():
    from merton_dd import pipeline
    assert pipeline.equity_volatilities("TEST", []) == []
