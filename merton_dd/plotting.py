"""Terminal output: a labelled chart and tables comparing the three models."""
from typing import List, Optional, Sequence, Tuple

import plotext as plt

from merton_dd.db.calc import Result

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


def plot_default_probabilities(results: Sequence[Result], ticker: str = "") -> None:
    """All three models' 1-year default probabilities on one chart, with a legend."""
    plt.clear_figure()
    plt.date_form("Y-m-d")
    for field, label, color, marker in SERIES:
        x, y = _series(results, field)
        if x:
            plt.plot(x, y, label=label, color=color, marker=marker)
    plt.title(f"{ticker} 1-year default probability: Merton vs Black-Cox vs KMV Monte Carlo".strip())
    plt.xlabel("Valuation date")
    plt.ylabel("Probability of default")
    plt.show()


def _fmt(x: Optional[float], spec: str = ".4f") -> str:
    return "n/a" if x is None else format(x, spec)


def print_comparison_table(results: Sequence[Result]) -> None:
    """
    Side-by-side 1-year numbers. PDs are stored to 4 dp, so for very safe firms
    they all show 0.0000; distance to default still shows the difference
    (higher = safer). Monte Carlo DD is n/a when no simulated path came near
    the barrier (PD indistinguishable from zero).
    """
    header = (f"{'Date':<12}{'Merton DD':>10}{'Merton PD':>10}{'B-C DD':>9}{'B-C PD':>9}"
              f"{'MC DD':>9}{'MC PD':>9}  {'Barrier':<7}")
    print()
    print(header)
    print("-" * len(header))
    for r in results:
        print(f"{r.date.strftime('%Y-%m-%d'):<12}{_fmt(r.merton_dd):>10}{_fmt(r.merton_pd):>10}"
              f"{_fmt(r.black_cox_dd):>9}{_fmt(r.black_cox_pd):>9}"
              f"{_fmt(r.mc_dd):>9}{_fmt(r.mc_pd):>9}  {r.mc_barrier or 'n/a':<7}")
    print()
    print("Merton:      defaults only if assets are below the default point at the 1-year horizon.")
    print("Black-Cox:   defaults the first time assets touch the default point, at any time,")
    print("             so its PD is never below Merton's for the same firm.")
    print("Monte Carlo: Black-Cox, but the barrier steps up as long-term debt comes due (from")
    print("             the 10-K maturity table). 'flat' rows have no ladder and use the constant")
    print("             default point, so they match Black-Cox up to simulation error.")
    print("DD = distance to default (higher = safer). PD = risk-neutral probability of default.")


def print_term_structure(results: Sequence[Result]) -> None:
    """Monte Carlo cumulative PD for years 1-5 at the newest date that has one."""
    latest = next((r for r in results if r.mc_pd is not None), None)
    if latest is None:
        return
    print()
    print(f"KMV Monte Carlo cumulative PD, {latest.date:%Y-%m-%d} ({latest.mc_barrier} barrier):")
    print("  " + "  ".join(f"{y}y {_fmt(p)}" for y, p in enumerate(latest.mc_term, start=1)))
