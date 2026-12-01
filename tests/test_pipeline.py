"""
End-to-end run against a real (test) Postgres database, with every network call
replaced by fake data that has known answers.

The fake data deliberately reproduces the situations that used to put values
on the wrong rows:
  * one quarter has no balance sheet -> dropped by the date sync
  * one quarter has zero liabilities and debt -> default_point 0 -> row deleted
"""
from datetime import date

import pytest

from merton_dd import pipeline
from merton_dd.data.debt_structure import ExtractedDebtStructure, TenK
from merton_dd.db.debt import load_latest_debt_structure
from merton_dd.data.sec_tags import TAG_MAP
from merton_dd.db.connection import connect

Q1, Q2, Q3, Q4 = date(2026, 6, 30), date(2026, 3, 31), date(2025, 12, 31), date(2025, 9, 30)
LATEST = date(2026, 10, 19)

SHARES = {Q1: 1000, Q2: 1100, Q3: 1200, Q4: 1300}
LIABILITIES = {Q1: 50_000, Q2: 51_000, Q3: 0, Q4: 53_000}   # Q3 -> default point 0
DEBT = {Q1: 20_000, Q2: 21_000, Q3: 0, Q4: 23_000}
PRICE = {LATEST: 150.0, Q1: 140.0, Q2: 130.0, Q3: 120.0, Q4: 110.0}
VOL = {LATEST: 0.30, Q1: 0.31, Q2: 0.32, Q3: 0.33, Q4: 0.34}


def fake_financials(ticker, kind, years=5):
    rows = []
    for d in (Q1, Q2, Q3, Q4):
        if kind == "balance" and d == Q2:
            continue   # missing balance sheet
        row = {"statement_date": d, **{f: None for f in TAG_MAP[kind]}}
        if kind == "income":
            row["shares_outstanding"] = SHARES[d]
        if kind == "balance":
            row["total_current_liabilities"] = LIABILITIES[d]
            row["long_term_debt"] = DEBT[d]
        rows.append(row)
    return rows


FAKE_DEBT = ExtractedDebtStructure(
    principal_year_1=9_991_000_000, principal_year_2=9_300_000_000, principal_year_3=5_175_000_000,
    principal_year_4=4_956_000_000, principal_year_5=3_700_000_000, principal_thereafter=60_000_000_000,
    commercial_paper=2_000_000_000, revolver_drawn=0, undrawn_committed_lines=None,
    notes="Fake figures for tests.",
)


def install_fake_debt_extraction(monkeypatch, extract=None):
    """Replace the SEC lookup and the Claude call made by pipeline.load_debt_structure."""
    monkeypatch.setattr(pipeline, "lookup_cik", lambda t: "0000000001")
    monkeypatch.setattr(pipeline, "find_latest_10k", lambda cik: TenK(
        accession_number="0000000001-26-000001", period_end=Q1, filing_date=date(2026, 8, 1),
        url="https://example.invalid/10k.htm"))
    monkeypatch.setattr(pipeline, "extract_debt_structure",
                        extract or (lambda ticker, period_end: (FAKE_DEBT, "claude-opus-5-5")))


@pytest.fixture
def run_result(test_db, monkeypatch):
    monkeypatch.setattr(pipeline, "get_company_financials", fake_financials)
    monkeypatch.setattr(pipeline, "get_last_nyse_close_date", lambda: LATEST)
    monkeypatch.setattr(pipeline, "equity_volatilities", lambda t, ds: [VOL[d] for d in ds])
    monkeypatch.setattr(pipeline, "get_closing_prices", lambda t, ds: [PRICE[d] for d in ds])
    monkeypatch.setattr(pipeline, "get_treasury_yields", lambda ds: [0.04] * len(ds))
    install_fake_debt_extraction(monkeypatch)

    results = pipeline.run("TEST", 5)

    conn = connect()
    cur = conn.cursor()
    cur.execute("""SELECT statement_date, filing_date, share_price, volatility, market_cap,
                          default_point, market_val_assets, dtd_value,
                          bc_market_val_assets, bc_default_prob, distance_to_default, bc_distance_to_default
                   FROM calc ORDER BY statement_date DESC""")
    rows = {r[0]: r for r in cur.fetchall()}
    cur.execute("SELECT statement_date FROM income_statement ORDER BY statement_date DESC")
    income_dates = [r[0] for r in cur.fetchall()]
    conn.close()
    return results, rows, income_dates


def test_unusable_quarters_are_removed(run_result):
    _, rows, _ = run_result
    assert set(rows) == {LATEST, Q1, Q4}   # Q2: no balance sheet, Q3: default point 0


def test_statement_tables_hold_only_real_filings(run_result):
    """No synthetic 'latest' row and no copied figures in the raw SEC tables."""
    *_, income_dates = run_result
    assert income_dates == [Q1, Q3, Q4]   # Q2 dropped by the date sync; LATEST never inserted


def test_each_row_points_at_its_filing(run_result):
    _, rows, _ = run_result
    assert rows[LATEST][1] == Q1           # latest close uses the most recent filing
    for d in (Q1, Q4):
        assert rows[d][1] == d


def test_calc_rejects_a_filing_that_is_not_in_every_statement(run_result):
    import psycopg2
    conn = connect()
    try:
        with pytest.raises(psycopg2.errors.ForeignKeyViolation):
            conn.cursor().execute(
                "INSERT INTO calc (statement_date, filing_date) VALUES (%s, %s)", (date(2027, 1, 1), Q2))
    finally:
        conn.rollback()
        conn.close()


def test_every_value_lands_on_its_own_date(run_result):
    _, rows, _ = run_result
    for d, (_, _, price, vol, cap, *_rest) in rows.items():
        shares = SHARES[Q1] if d == LATEST else SHARES[d]   # latest reuses the last quarter
        assert float(price) == PRICE[d]
        assert float(vol) == VOL[d]
        assert float(cap) == PRICE[d] * shares


def test_default_points(run_result):
    _, rows, _ = run_result
    assert float(rows[Q1][5]) == LIABILITIES[Q1] + 0.5 * DEBT[Q1]
    assert float(rows[Q4][5]) == LIABILITIES[Q4] + 0.5 * DEBT[Q4]
    assert rows[LATEST][5] == rows[Q1][5]   # latest copies the last quarter


def test_every_remaining_row_is_solved(run_result):
    _, rows, _ = run_result
    for r in rows.values():
        assert r[6] is not None and float(r[6]) > 0    # market value of assets
        assert r[7] is not None                         # default probability


def test_returned_results_match_the_table(run_result):
    results, rows, _ = run_result
    assert [r[0] for r in results] == [LATEST, Q1, Q4]     # newest first
    for r in results:
        assert r.merton_pd == float(rows[r.date][7])
        assert r.black_cox_pd == float(rows[r.date][9])
        assert r.merton_dd == float(rows[r.date][10])
        assert r.black_cox_dd == float(rows[r.date][11])


def test_black_cox_is_solved_for_every_row(run_result):
    _, rows, _ = run_result
    for r in rows.values():
        assert r[8] is not None and float(r[8]) > 0    # Black-Cox market value of assets
        assert r[9] is not None                         # Black-Cox default probability


def test_black_cox_is_never_safer_than_merton(run_result):
    """First passage before T includes default at T, so Black-Cox PD >= Merton PD."""
    results, _, _ = run_result
    for r in results:
        assert r.black_cox_pd >= r.merton_pd
        assert r.black_cox_dd <= r.merton_dd + 1e-3


def test_merton_dd_matches_python_formula(run_result):
    """Regression: SQL computed ln(V/D) with BIGINT integer division, truncating V/D."""
    import math
    conn = connect()
    cur = conn.cursor()
    cur.execute("SELECT market_val_assets, default_point, riskfreerate, asset_vol, distance_to_default FROM calc")
    for V, D, r, s, dd in cur.fetchall():
        V, D, r, s = float(V), float(D), float(r), float(s)
        expected = (math.log(V / D) + (r - 0.5 * s ** 2)) / s
        assert float(dd) == pytest.approx(expected, abs=1e-3)
    conn.close()


def test_debt_structure_is_stored_and_survives_the_run(run_result):
    """Written right after the clear, so the rest of the run must not wipe it."""
    row = load_latest_debt_structure()
    assert row is not None
    assert row.period_end == Q1 and row.accession_number == "0000000001-26-000001"
    assert row.principal_year_1 == FAKE_DEBT.principal_year_1
    assert row.principal_thereafter == FAKE_DEBT.principal_thereafter
    assert row.undrawn_committed_lines is None      # "not disclosed" stays NULL, not 0
    assert row.short_term_borrowings == 2_000_000_000
    assert row.model == "claude-opus-5-5"


def test_debt_structure_failure_does_not_stop_the_run(test_db, monkeypatch):
    def broken(text, ticker):
        raise RuntimeError("no API key")
    monkeypatch.setattr(pipeline, "get_company_financials", fake_financials)
    monkeypatch.setattr(pipeline, "get_last_nyse_close_date", lambda: LATEST)
    monkeypatch.setattr(pipeline, "equity_volatilities", lambda t, ds: [VOL[d] for d in ds])
    monkeypatch.setattr(pipeline, "get_closing_prices", lambda t, ds: [PRICE[d] for d in ds])
    monkeypatch.setattr(pipeline, "get_treasury_yields", lambda ds: [0.04] * len(ds))
    install_fake_debt_extraction(monkeypatch, extract=broken)

    results = pipeline.run("TEST", 5)
    assert [r[0] for r in results] == [LATEST, Q1, Q4]
    assert load_latest_debt_structure() is None


def test_clearing_the_database_removes_old_debt_structure(run_result):
    from merton_dd.db.statements import clear_database
    clear_database()
    assert load_latest_debt_structure() is None


def test_monte_carlo_runs_for_every_row(run_result):
    results, _, _ = run_result
    for r in results:
        assert r.mc_pd is not None and len(r.mc_term) == 5
        assert all(p is not None for p in r.mc_term)
        assert list(r.mc_term) == sorted(r.mc_term)      # cumulative PD never falls


def test_monte_carlo_uses_the_latest_10k_on_or_before_each_filing(run_result):
    """The fake 10-K is Q1's: Q1 and the later latest-close row use its ladder; Q4 is older, so flat."""
    results, _, _ = run_result
    barrier = {r.date: r.mc_barrier for r in results}
    assert barrier == {LATEST: "ladder", Q1: "ladder", Q4: "flat"}


def test_ladder_raises_long_horizon_pd_for_the_latest_close(run_result, monkeypatch):
    """Same row with the ladder removed: years 2-5 must not be riskier without the steps."""
    results, _, _ = run_result
    with_ladder = next(r for r in results if r.date == LATEST)
    conn = connect()
    conn.cursor().execute("DELETE FROM debt_structure")
    conn.commit()
    conn.close()
    pipeline.solve_and_store_monte_carlo()
    flat = next(r for r in pipeline.calc_db.load_results() if r.date == LATEST)
    assert flat.mc_barrier == "flat"
    assert all(w >= f for w, f in zip(with_ladder.mc_term[1:], flat.mc_term[1:]))


def test_flat_monte_carlo_matches_black_cox(run_result):
    """Same assets, same flat barrier, so only simulation error separates them."""
    results, _, _ = run_result
    for r in results:
        if r.mc_barrier == "flat":
            assert r.mc_pd == pytest.approx(r.black_cox_pd, abs=0.01)



# --- model-implied spreads for a chosen bond -------------------------------------

def test_model_spreads_cover_every_row_before_the_bond_matures(run_result):
    maturity = date(2031, 6, 30)
    frame = pipeline.model_spreads(maturity)
    assert [d.date() for d in frame.index] == [Q4, Q1, LATEST]        # oldest first
    assert frame.loc[str(LATEST), "years_left"] == pytest.approx((maturity - LATEST).days / 365.25)
    for col in ("merton_bp", "black_cox_bp", "mc_bp"):
        assert (frame[col] >= 0).all() and frame[col].notna().all()


def test_rows_on_or_after_maturity_are_left_out(run_result):
    frame = pipeline.model_spreads(date(2026, 8, 1))                 # after Q1, before LATEST
    assert [d.date() for d in frame.index] == [Q4, Q1]
    assert pipeline.model_spreads(date(2026, 7, 3)).index.date.tolist() == [Q4]   # Q1: under a week left


def test_flat_monte_carlo_spread_matches_black_cox(run_result):
    """Same assets, same flat barrier: only simulation error separates the two spreads."""
    results, _, _ = run_result
    frame = pipeline.model_spreads(date(2031, 6, 30))
    flat = [r.date for r in results if r.mc_barrier == "flat"]
    assert flat
    for d in flat:
        row = frame.loc[str(d)]
        assert row["mc_bp"] == pytest.approx(row["black_cox_bp"], rel=0.05, abs=2)


def test_higher_lgd_gives_wider_spreads(run_result):
    low, high = (pipeline.model_spreads(date(2031, 6, 30), lgd=x) for x in (0.4, 0.8))
    assert (high["black_cox_bp"] >= low["black_cox_bp"]).all()
