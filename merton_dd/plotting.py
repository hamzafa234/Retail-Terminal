"""Terminal output: the models' default probabilities, the chosen bond's yield
and spread (what the market thinks) on the same dates, and comparison tables."""
from typing import TYPE_CHECKING, List, Optional, Sequence, Tuple

import pandas as pd
import plotext as plt

from merton_dd.db.calc import Result

if TYPE_CHECKING:
    from merton_dd.data.bonds import Bond

DATE_FORM = "Y-m-d"

MERTON = "Merton (default only at horizon)"
BLACK_COX = "Black-Cox (default at any time)"
MONTE_CARLO = "KMV Monte Carlo (step-up barrier)"

SERIES = (("merton_pd", MERTON, "blue", "hd"),
          ("black_cox_pd", BLACK_COX, "red", "dot"),
          ("mc_pd", MONTE_CARLO, "green", "sd"))


def _series(results: Sequence[Result], field: str) -> Tuple[List[str], List[float]]:
    """Oldest-first (x, y) for one model, skipping rows where it had no result."""
    points = [(r.date.strftime("%Y-%m-%d"), getattr(r, field)) for r in reversed(results)
              if getattr(r, field) is not None]
    return [p[0] for p in points], [p[1] for p in points]


def _plot_models(results: Sequence[Result], ticker: str) -> None:
    for field, label, color, marker in SERIES:
        x, y = _series(results, field)
        if x:
            plt.plot(x, y, label=label, color=color, marker=marker)
    plt.title(f"{ticker} 1-year default probability: Merton vs Black-Cox vs KMV Monte Carlo".strip())
    plt.ylabel("Probability of default")


def _plot_bond(bond: "Bond", spread: pd.DataFrame) -> None:
    x = [d.strftime("%Y-%m-%d") for d in spread.index]
    plt.plot(x, spread["spread_bp"].tolist(), label="Spread over Treasuries (bp, left)",
             color="red", marker="hd")
    plt.plot(x, spread["corp_yield"].tolist(), label="Bond yield (%, right)",
             color="blue", marker="dot", yside="right")
    plt.plot(x, spread["treasury_yield"].tolist(), label="Treasury at same maturity (%, right)",
             color="orange", marker="braille", yside="right")
    plt.title(f"Market view: {bond.label} (CUSIP {bond.cusip})")
    plt.ylabel("Spread (bp)")
    plt.ylabel("Yield (%)", yside="right")


def plot_default_probabilities(results: Sequence[Result], ticker: str = "",
                               bond: Optional["Bond"] = None,
                               spread: Optional[pd.DataFrame] = None) -> None:
    """
    The three models' 1-year default probabilities. With a bond, its spread and
    yields are drawn underneath in the same figure, on the same date axis, so
    the models and the market can be read off together.
    """
    plt.clear_figure()
    if bond is None or spread is None or spread.empty:
        plt.date_form(DATE_FORM)
        _plot_models(results, ticker)
        plt.xlabel("Valuation date")
        plt.show()
        return

    dates = [r.date for r in results] + [d.date() for d in spread.index]
    lo, hi = (plt.string_to_time(f"{d:%Y-%m-%d}", DATE_FORM) for d in (min(dates), max(dates)))
    plt.subplots(2, 1)
    plt.plotsize(plt.terminal_width(), max(plt.terminal_height() - 2, 46))
    for row, draw in ((1, lambda: _plot_models(results, ticker)), (2, lambda: _plot_bond(bond, spread))):
        plt.subplot(row, 1)
        plt.date_form(DATE_FORM)
        draw()
        plt.xlim(lo, hi)    # same dates on both charts
    plt.xlabel("Date")
    plt.show()


def _fmt(x: Optional[float], spec: str = ".4f") -> str:
    return "n/a" if x is None else format(x, spec)


def spread_on(spread: Optional[pd.DataFrame], day) -> Optional[float]:
    """The bond's spread (bp) on `day`, or on the last trading day before it; None if no trade yet."""
    if spread is None or spread.empty:
        return None
    past = spread.loc[spread.index <= pd.Timestamp(day), "spread_bp"]
    return None if past.empty else float(past.iloc[-1])


def print_comparison_table(results: Sequence[Result], spread: Optional[pd.DataFrame] = None) -> None:
    """
    Side-by-side 1-year numbers. PDs are stored to 4 dp, so for very safe firms
    they all show 0.0000; distance to default still shows the difference
    (higher = safer). Monte Carlo DD is n/a when no simulated path came near
    the barrier (PD indistinguishable from zero).
    """
    with_bond = spread is not None and not spread.empty
    header = (f"{'Date':<12}{'Merton DD':>10}{'Merton PD':>10}{'B-C DD':>9}{'B-C PD':>9}"
              f"{'MC DD':>9}{'MC PD':>9}  {'Barrier':<7}" + (f"{'Spread bp':>10}" if with_bond else ""))
    print()
    print(header)
    print("-" * len(header))
    for r in results:
        print(f"{r.date.strftime('%Y-%m-%d'):<12}{_fmt(r.merton_dd):>10}{_fmt(r.merton_pd):>10}"
              f"{_fmt(r.black_cox_dd):>9}{_fmt(r.black_cox_pd):>9}"
              f"{_fmt(r.mc_dd):>9}{_fmt(r.mc_pd):>9}  {r.mc_barrier or 'n/a':<7}"
              + (f"{_fmt(spread_on(spread, r.date), '.0f'):>10}" if with_bond else ""))
    print()
    print("Merton:      defaults only if assets are below the default point at the 1-year horizon.")
    print("Black-Cox:   defaults the first time assets touch the default point, at any time,")
    print("             so its PD is never below Merton's for the same firm.")
    print("Monte Carlo: Black-Cox, but the barrier steps up as long-term debt comes due (from")
    print("             the 10-K maturity table). 'flat' rows have no ladder and use the constant")
    print("             default point, so they match Black-Cox up to simulation error.")
    print("DD = distance to default (higher = safer). PD = risk-neutral probability of default.")
    if with_bond:
        print("Spread bp = the chosen bond's yield over the matching-maturity Treasury on that date")
        print("            (last trade on or before it): the market's price of the same credit risk.")


def print_term_structure(results: Sequence[Result]) -> None:
    """Monte Carlo cumulative PD for years 1-5 at the newest date that has one."""
    latest = next((r for r in results if r.mc_pd is not None), None)
    if latest is None:
        return
    print()
    print(f"KMV Monte Carlo cumulative PD, {latest.date:%Y-%m-%d} ({latest.mc_barrier} barrier):")
    print("  " + "  ".join(f"{y}y {_fmt(p)}" for y, p in enumerate(latest.mc_term, start=1)))


def print_bond_summary(bond: "Bond", spread: pd.DataFrame) -> None:
    """Latest market numbers for the chosen bond, and how its spread has moved."""
    s = spread["spread_bp"]
    last = spread.iloc[-1]
    print()
    print(f"Market view: {bond.label}, CUSIP {bond.cusip}")
    print(f"  {spread.index[-1]:%Y-%m-%d}: bond yield {last['corp_yield']:.2f}%, "
          f"Treasury {last['treasury_yield']:.2f}%, spread {last['spread_bp']:.0f} bp")
    print(f"  {spread.index[0]:%Y-%m-%d} to {spread.index[-1]:%Y-%m-%d}: mean {s.mean():.0f} bp, "
          f"min {s.min():.0f} ({s.idxmin():%Y-%m-%d}), max {s.max():.0f} ({s.idxmax():%Y-%m-%d})")
    for label, days in (("1 month", 30), ("3 months", 91), ("1 year", 365)):
        past = s[s.index <= s.index[-1] - pd.Timedelta(days=days)]
        if not past.empty:
            print(f"  change over {label:<8} {s.iloc[-1] - past.iloc[-1]:+.0f} bp")
