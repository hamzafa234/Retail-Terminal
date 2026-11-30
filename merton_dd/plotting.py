"""Terminal output: a labelled chart and a table comparing Merton and Black-Cox."""
from typing import List, Optional, Sequence, Tuple

import plotext as plt

MERTON = "Merton (default only at horizon)"
BLACK_COX = "Black-Cox (default at any time)"

# (date, merton_dd, merton_pd, black_cox_dd, black_cox_pd)
Result = Tuple[object, Optional[float], Optional[float], Optional[float], Optional[float]]


def _series(results: Sequence[Result], col: int) -> Tuple[List[str], List[float]]:
    """Oldest-first (x, y) for one column, skipping rows where that model had no result."""
    points = [(r[0].strftime("%Y-%m-%d"), r[col]) for r in reversed(results) if r[col] is not None]
    return [p[0] for p in points], [p[1] for p in points]


def plot_default_probabilities(results: Sequence[Result], ticker: str = "") -> None:
    """Both models' 1-year default probabilities on one chart, with a legend."""
    plt.clear_figure()
    plt.date_form("Y-m-d")

    for col, label, color, marker in ((2, MERTON, "blue", "hd"), (4, BLACK_COX, "red", "dot")):
        x, y = _series(results, col)
        if x:
            plt.plot(x, y, label=label, color=color, marker=marker)

    plt.title(f"{ticker} 1-year default probability: Merton vs Black-Cox".strip())
    plt.xlabel("Valuation date")
    plt.ylabel("Probability of default")
    plt.show()


def _fmt(x: Optional[float], spec: str) -> str:
    return "n/a" if x is None else format(x, spec)


def print_comparison_table(results: Sequence[Result]) -> None:
    """
    Side-by-side numbers. Default probabilities are stored to 4 dp, so for very
    safe firms both show 0.0000; distance to default still shows the difference
    (higher = safer).
    """
    header = f"{'Date':<12}{'Merton DD':>11}{'Merton PD':>11}{'Black-Cox DD':>14}{'Black-Cox PD':>14}"
    print()
    print(header)
    print("-" * len(header))
    for d, m_dd, m_pd, bc_dd, bc_pd in results:
        print(f"{d.strftime('%Y-%m-%d'):<12}{_fmt(m_dd, '.4f'):>11}{_fmt(m_pd, '.4f'):>11}"
              f"{_fmt(bc_dd, '.4f'):>14}{_fmt(bc_pd, '.4f'):>14}")
    print()
    print("Merton:    defaults only if assets are below the default point at the 1-year horizon.")
    print("Black-Cox: defaults the first time assets touch the default point, at any time,")
    print("           so its PD is never below Merton's for the same firm.")
    print("DD = distance to default (higher = safer). PD = 1-year risk-neutral probability of default.")
