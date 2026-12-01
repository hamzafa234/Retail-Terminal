"""Model-implied spreads and the model-vs-market comparison (pure maths, no network, no database)."""
import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from merton_dd.models import spreads


def test_merton_pd_is_n_of_minus_d2():
    # Worked example: V=100, D=70, sigma=25%, r=4%, T=5 -> d2 = 0.7163, PD = 23.69%
    assert spreads.merton_default_probability(100, 0.25, 70, 0.04, 5) == pytest.approx(0.2369, abs=1e-4)
    d2 = (np.log(200 / 100) + (0.04 - 0.5 * 0.3 ** 2) * 2) / (0.3 * np.sqrt(2))
    assert spreads.merton_default_probability(200, 0.3, 100, 0.04, 2) == pytest.approx(norm.cdf(-d2))


def test_spread_is_the_yield_of_a_bond_that_loses_lgd_on_default():
    # 10% PD over 5 years, 60% loss: price = 1 - 0.06 = 0.94 of a Treasury -> -ln(0.94)/5
    assert spreads.spread_bp(0.10, 5, lgd=0.6) == pytest.approx(-np.log(0.94) / 5 * 1e4)
    assert spreads.spread_bp(0.0, 5) == 0.0
    assert spreads.spread_bp(1.0, 1, lgd=1.0) < np.inf            # certain total loss stays finite


def test_spread_rises_with_pd_and_lgd():
    assert spreads.spread_bp(0.05, 3) < spreads.spread_bp(0.10, 3)
    assert spreads.spread_bp(0.10, 3, lgd=0.4) < spreads.spread_bp(0.10, 3, lgd=0.8)


def test_small_pd_spread_is_about_pd_times_lgd_per_year():
    assert spreads.spread_bp(0.01, 1, lgd=0.6) == pytest.approx(60, rel=0.01)


def market(days, values):
    return pd.DataFrame({"spread_bp": values}, index=pd.to_datetime(days))


def test_align_uses_the_last_trade_on_or_before_each_date_unless_stale():
    model = pd.DataFrame({"years_left": [5.0, 4.8, 4.5], "merton_bp": [50.0, 60.0, 70.0]},
                         index=pd.to_datetime(["2025-06-30", "2025-09-30", "2026-01-15"]))
    mkt = market(["2025-06-27", "2025-10-01", "2025-12-01"], [100.0, 110.0, 120.0])
    rows = spreads.align(model, mkt, max_stale_days=10)
    assert rows.loc["2025-06-30", "market_bp"] == 100.0          # Friday's trade for a Monday
    assert np.isnan(rows.loc["2025-09-30", "market_bp"])         # next trade is after the date
    assert np.isnan(rows.loc["2026-01-15", "market_bp"])         # last trade 45 days old: stale
    assert list(rows["merton_bp"]) == [50.0, 60.0, 70.0]


def test_align_accepts_dates_of_different_precision():
    """Model dates come from datetime.date (seconds); FINRA's index is microseconds."""
    model = pd.DataFrame({"years_left": [5.0], "merton_bp": [50.0]},
                         index=pd.DatetimeIndex(["2025-06-30"]).astype("datetime64[s]"))
    mkt = market(["2025-06-27"], [100.0])
    mkt.index = mkt.index.astype("datetime64[us]")
    assert spreads.align(model, mkt)["market_bp"].tolist() == [100.0]


def test_compare_measures_gap_and_co_movement():
    idx = pd.date_range("2025-01-01", periods=5, freq="QE")
    mkt = pd.Series([100.0, 120.0, 90.0, 130.0, 110.0], index=idx)
    tracking = mkt * 0.5                                          # same moves, half the level
    m = spreads.compare(tracking, mkt)
    assert m["n"] == 5
    assert m["mean_gap"] == pytest.approx(-55.0)                  # model too low
    assert m["mae"] == pytest.approx(55.0)
    assert m["corr_levels"] == pytest.approx(1.0)
    assert m["corr_changes"] == pytest.approx(1.0)

    opposite = pd.Series([100.0, 80.0, 110.0, 70.0, 90.0], index=idx)
    assert spreads.compare(opposite, mkt)["corr_changes"] == pytest.approx(-1.0)


def test_compare_skips_missing_dates_and_needs_three_points_for_correlation():
    idx = pd.date_range("2025-01-01", periods=3, freq="QE")
    m = spreads.compare(pd.Series([10.0, np.nan, 30.0], index=idx), pd.Series([20.0, 25.0, 40.0], index=idx))
    assert m["n"] == 2 and m["mean_gap"] == pytest.approx(-10.0)
    assert np.isnan(m["corr_levels"]) and np.isnan(m["corr_changes"])
