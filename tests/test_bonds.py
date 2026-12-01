"""Bond selection, spread and the combined chart, with FINRA and FRED replaced by fakes (no network)."""
from datetime import date

import numpy as np
import pandas as pd
import plotext as plt
import pytest

from merton_dd import cli, plotting
from merton_dd.data import bonds
from merton_dd.db.calc import Result

BOND_ROWS = pd.DataFrame([
    {"cusip": "000000AA1", "issuerName": "TEST CORP", "couponRate": "3.25", "maturityDate": "2030-02-15",
     "lastSaleYield": "4.9", "lastTradeDate": "2026-11-20"},
    {"cusip": "000000PP9", "issuerName": "TEST CORP", "couponRate": "6.0", "maturityDate": None,
     "lastSaleYield": "7.1", "lastTradeDate": "2026-11-20"},
])


@pytest.mark.parametrize("title, query", [
    ("Apple Inc.", "Apple"),
    ("Ford Motor Co", "Ford Motor"),
    ("JPMorgan Chase & Co.", "JPMorgan Chase &"),
    ("Microsoft Corp", "Microsoft"),
    ("Inc.", "Inc"),                              # never returns an empty search
])
def test_search_name_drops_legal_suffixes(title, query):
    assert bonds.search_name(title) == query


def test_bond_from_row_and_label():
    bond = bonds.bond_from_row(BOND_ROWS.iloc[0])
    assert bond.cusip == "000000AA1" and bond.coupon == 3.25
    assert bond.label == "TEST CORP 3.25% 2030-02-15"


def test_perpetual_bond_is_rejected_with_a_reason():
    with pytest.raises(bonds.BondDataError, match="perpetual"):
        bonds.bond_from_row(BOND_ROWS.iloc[1])


def test_finra_errors_raise_instead_of_exiting(monkeypatch):
    class NoTokenSession:
        cookies = {}

        def get(self, *a, **k):
            return None

    monkeypatch.setattr("requests.Session", NoTokenSession)
    with pytest.raises(bonds.BondDataError, match="session token"):
        bonds.FinraTrace()


def test_fetch_spread_is_bond_yield_minus_matching_treasury(monkeypatch):
    idx = pd.to_datetime(["2026-11-02", "2026-11-03", "2026-11-04"])
    history = pd.DataFrame({"price": [99.0, 98.5, np.nan], "yield": [5.00, 5.10, 5.20]}, index=idx)
    curve = pd.DataFrame({1: [4.0, 4.0, 4.0], 10: [4.5, 4.5, 4.5]}, index=idx)   # flat-ish curve
    monkeypatch.setattr(bonds, "finra_history", lambda trace, cusip, start, end: history.copy())
    monkeypatch.setattr(bonds, "fetch_treasury_curve", lambda start, end: curve)

    bond = bonds.Bond("000000AA1", "TEST CORP", 3.25, pd.Timestamp("2036-11-03"))   # ~10 years left
    df, label = bonds.fetch_spread(bond, "2026-11-01", "2026-11-30", trace=object())

    assert "matching maturity" in label
    assert list(df.index) == list(idx)
    assert df["treasury_yield"].iloc[1] == pytest.approx(4.5, abs=0.01)
    assert df["spread_bp"].round().tolist() == [50, 60, 70]


def test_fetch_spread_without_usable_yields_raises(monkeypatch):
    idx = pd.to_datetime(["2026-11-02"])
    monkeypatch.setattr(bonds, "finra_history",
                        lambda *a: pd.DataFrame({"price": [np.nan], "yield": [np.nan]}, index=idx))
    bond = bonds.Bond("X", "TEST", 3.0, pd.Timestamp("2030-01-01"))
    with pytest.raises(bonds.BondDataError, match="no usable yields"):
        bonds.fetch_spread(bond, "2026-11-01", "2026-11-30", trace=object())


def test_day_with_no_price_and_no_yield_is_dropped_not_given_a_bogus_yield(monkeypatch):
    idx = pd.to_datetime(["2026-11-02", "2026-11-03", "2026-11-04"])
    history = pd.DataFrame({"price": [99.0, np.nan, 98.0], "yield": [5.0, np.nan, np.nan]}, index=idx)
    curve = pd.DataFrame({1: [4.0] * 3, 10: [4.5] * 3}, index=idx)
    monkeypatch.setattr(bonds, "fetch_treasury_curve", lambda start, end: curve)

    df, _ = bonds.build_spread(history, "2036-11-03", 3.25, "curve")
    assert pd.Timestamp("2026-11-03") not in df.index          # no price, no yield: dropped
    assert df["corp_yield"].min() > 0                            # was -50% before the fix
    assert pd.Timestamp("2026-11-04") in df.index                # price only: yield solved


# --- choosing a bond in the CLI ------------------------------------------------

class FakeTrace:
    pass


def install_finra(monkeypatch, searches):
    """searches: query -> DataFrame. Records every query made."""
    made = []
    monkeypatch.setattr(cli, "lookup_company_name", lambda ticker: "Test Corp Inc.")
    monkeypatch.setattr(bonds, "FinraTrace", FakeTrace)

    def search(trace, query):
        made.append(query)
        return searches.get(query, pd.DataFrame())
    monkeypatch.setattr(bonds, "finra_search", search)
    return made


def answers(monkeypatch, *typed):
    replies = list(typed)
    monkeypatch.setattr("builtins.input", lambda prompt="": replies.pop(0))


def test_choose_bond_searches_by_company_name_and_returns_the_pick(monkeypatch):
    made = install_finra(monkeypatch, {"Test": BOND_ROWS})
    answers(monkeypatch, "7", "abc", "1")          # out of range, not a number, then valid
    bond, trace = cli.choose_bond("TST")
    assert made == ["Test"]
    assert bond.cusip == "000000AA1" and isinstance(trace, FakeTrace)


def test_choose_bond_reprompts_after_a_perpetual_pick(monkeypatch):
    install_finra(monkeypatch, {"Test": BOND_ROWS})
    answers(monkeypatch, "2", "1")
    bond, _ = cli.choose_bond("TST")
    assert bond.cusip == "000000AA1"


def test_choose_bond_enter_skips(monkeypatch):
    install_finra(monkeypatch, {"Test": BOND_ROWS})
    answers(monkeypatch, "")
    assert cli.choose_bond("TST") == (None, None)


def test_choose_bond_lets_the_user_search_another_issuer(monkeypatch):
    made = install_finra(monkeypatch, {"Test Credit": BOND_ROWS})
    answers(monkeypatch, "Test Credit", "1")
    bond, _ = cli.choose_bond("TST")
    assert made == ["Test", "Test Credit"] and bond.cusip == "000000AA1"


def test_choose_bond_skips_when_finra_is_down(monkeypatch, capsys):
    install_finra(monkeypatch, {})

    def down():
        raise bonds.BondDataError("FINRA returned HTTP 503")
    monkeypatch.setattr(bonds, "FinraTrace", down)
    assert cli.choose_bond("TST") == (None, None)
    assert "Bond comparison skipped" in capsys.readouterr().out


def test_bond_is_chosen_before_the_models_run_and_charts_print_together(monkeypatch):
    order = []
    bond = bonds.bond_from_row(BOND_ROWS.iloc[0])
    spread = spread_frame()
    answers(monkeypatch, "TST", "3")
    monkeypatch.setattr(cli, "choose_bond", lambda t: (order.append("choose bond"), (bond, FakeTrace()))[1])
    monkeypatch.setattr(cli.pipeline, "run", lambda t, y: (order.append("run models"), RESULTS)[1])
    monkeypatch.setattr(bonds, "fetch_spread", lambda b, start, end, trace: (order.append("fetch spread"), (spread, ""))[1])
    model = pd.DataFrame({"years_left": [3.3], "merton_bp": [20.0], "black_cox_bp": [40.0], "mc_bp": [45.0]},
                         index=pd.to_datetime(["2026-10-19"]))
    monkeypatch.setattr(cli.pipeline, "model_spreads",
                        lambda maturity: (order.append(f"price bond to {maturity}"), model)[1])
    drawn, compared = {}, {}
    monkeypatch.setattr(cli, "plot_default_probabilities",
                        lambda results, ticker, b, s, model_spreads=None: drawn.update(
                            bond=b, spread=s, model=model_spreads))
    monkeypatch.setattr(cli, "print_spread_comparison", lambda m, s: compared.update(model=m, spread=s))
    for name in ("print_comparison_table", "print_term_structure", "print_bond_summary"):
        monkeypatch.setattr(cli, name, lambda *a: None)

    cli.main()

    assert order == ["choose bond", "run models", "fetch spread", "price bond to 2030-02-15"]
    assert drawn["bond"] is bond and drawn["spread"] is spread and drawn["model"] is model
    assert compared["model"] is model and compared["spread"] is spread


# --- the combined chart and table ------------------------------------------------

RESULTS = [
    Result(date(2026, 10, 19), 5.0, 0.001, 4.5, 0.002, 4.4, 0.003, (0.003,) * 5, "ladder"),
    Result(date(2026, 6, 30), 4.8, 0.0015, 4.3, 0.003, 4.2, 0.004, (0.004,) * 5, "ladder"),
]


def spread_frame():
    idx = pd.bdate_range("2026-07-01", "2026-10-16")
    df = pd.DataFrame({"corp_yield": 4.6, "treasury_yield": 4.0}, index=idx)
    df["spread_bp"] = (df["corp_yield"] - df["treasury_yield"]) * 100
    return df


def test_models_and_bond_are_drawn_in_one_figure(monkeypatch):
    shown = []
    monkeypatch.setattr(plt, "show", lambda: shown.append(plt.build()))
    bond = bonds.bond_from_row(BOND_ROWS.iloc[0])
    plotting.plot_default_probabilities(RESULTS, "TST", bond, spread_frame())

    assert len(shown) == 1                      # one figure, printed at once
    text = shown[0]
    assert "TST 1-year default probability" in text
    assert "Market view: TEST CORP 3.25% 2030-02-15" in text
    assert "Spread over Treasuries" in text and "Bond yield" in text


def test_without_a_bond_only_the_models_are_drawn(monkeypatch):
    shown = []
    monkeypatch.setattr(plt, "show", lambda: shown.append(plt.build()))
    plotting.plot_default_probabilities(RESULTS, "TST")
    assert len(shown) == 1 and "Market view" not in shown[0]


def test_spread_on_uses_the_last_trade_on_or_before_the_date():
    spread = spread_frame()
    spread.loc[pd.Timestamp("2026-10-16"), "spread_bp"] = 75.0
    assert plotting.spread_on(spread, date(2026, 10, 19)) == 75.0     # weekend -> Friday's trade
    assert plotting.spread_on(spread, date(2026, 6, 30)) is None       # before the first trade
    assert plotting.spread_on(None, date(2026, 10, 19)) is None


def test_comparison_table_adds_the_spread_column_only_with_a_bond(capsys):
    plotting.print_comparison_table(RESULTS, spread_frame())
    with_bond = capsys.readouterr().out
    plotting.print_comparison_table(RESULTS)
    without = capsys.readouterr().out
    assert "Spread bp" in with_bond and "Spread bp" not in without


def model_frame():
    idx = pd.to_datetime(["2026-07-15", "2026-08-14", "2026-09-15", "2026-10-15"])
    return pd.DataFrame({"years_left": [3.6, 3.5, 3.4, 3.3], "merton_bp": [20.0, 25.0, 22.0, 30.0],
                         "black_cox_bp": [40.0, 48.0, 44.0, 55.0], "mc_bp": [42.0, 50.0, 47.0, np.nan]},
                        index=idx)


def test_model_spreads_get_their_own_chart_on_the_same_dates(monkeypatch):
    shown, grids, drawn = [], [], {}
    monkeypatch.setattr(plt, "show", lambda: shown.append(plt.build()))
    subplots = plt.subplots
    monkeypatch.setattr(plt, "subplots", lambda rows, cols: (grids.append(rows), subplots(rows, cols)))
    spreads_chart = plotting._plot_spreads
    monkeypatch.setattr(plotting, "_plot_spreads",
                        lambda spread, model, lgd: (drawn.update(model=model, lgd=lgd),
                                                    spreads_chart(spread, model, lgd)))
    bond = bonds.bond_from_row(BOND_ROWS.iloc[0])
    model = model_frame()
    plotting.plot_default_probabilities(RESULTS, "TST", bond, spread_frame(), model_spreads=model)

    assert grids == [3] and len(shown) == 1        # PDs, bond, model vs market: one figure
    assert drawn["model"] is model and drawn["lgd"] == plotting.LGD


def test_spread_comparison_table_and_metrics(capsys):
    spread = spread_frame()                         # flat 60 bp market spread
    plotting.print_spread_comparison(model_frame(), spread)
    out = capsys.readouterr().out
    assert "2026-10-15" in out and "Avg gap" in out
    merton = next(line for line in out.splitlines() if line.startswith("Merton "))
    assert merton.split()[1:5] == ["4", "24", "60", "-36"]   # dates, model avg, market avg, gap
    mc = next(line for line in out.splitlines() if line.startswith("KMV Monte Carlo"))
    assert mc.split()[3] == "3"                              # the NaN date is left out
