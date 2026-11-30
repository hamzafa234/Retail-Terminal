"""KMV Monte Carlo: first-passage default against a time-varying barrier.

The constant KMV default point H = current liabilities + 0.5 * long-term debt
treats all long-term debt the same however far away it matures. Here the barrier
steps up as the debt maturity ladder (from the 10-K, table debt_structure) comes
due:

    H(t) = H0 + 0.5 * (principal of every tranche that has become current by t)

Tranche k (due in fiscal year k) becomes current, i.e. moves from the 0.5 weight
to full weight, at t = k - 1. Year 1 is already current at t = 0 (it is inside
current liabilities), so it never steps the barrier. "Thereafter" stays
long-term within a 5-year horizon.

A barrier with steps has no closed-form first-passage probability, hence Monte
Carlo. Asset value follows risk-neutral GBM (drift r, the same measure as the
Merton and Black-Cox PDs). Paths are simulated on a weekly grid, and a Brownian
bridge gives the exact probability of touching the barrier between grid points,
so default inside a week is not missed and the estimate is smooth.

With a flat barrier this reproduces the Black-Cox closed form
(models.merton.black_cox_default_probability), which is how it is tested.
"""
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

HORIZON_YEARS = (1, 2, 3, 4, 5)
N_PATHS = 20_000
STEPS_PER_YEAR = 52
SEED = 20261129   # fixed: reproducible results, and every date uses the same random draws


def step_up_barrier(default_point: float,
                    principal_by_year: Optional[Dict[int, Optional[float]]] = None,
                    years_since_10k: float = 0.0,
                    balance_sheet_years_after_10k: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
    """
    (times, levels) of a right-continuous step barrier: levels[i] applies from
    times[i] until times[i + 1], with t = 0 at the valuation date. With no ladder
    (None, or nothing for years 2-5) it is flat at default_point. Missing years
    count as zero.

    The ladder is measured from the 10-K's balance-sheet date; tranche k becomes
    current k - 1 years after it. For a valuation date after the 10-K (e.g. the
    latest close, valued on a later 10-Q's figures):
      years_since_10k               : valuation date - 10-K date, in years
      balance_sheet_years_after_10k : the row's own balance sheet - 10-K date

    A tranche that became current on or before the row's balance sheet is already
    in its current liabilities (so in default_point) and is skipped. One that
    became current after the balance sheet but before the valuation date raises
    the starting level. Later ones step up in the future.
    """
    times, levels = [0.0], [float(default_point)]
    for k in (2, 3, 4, 5):
        amount = (principal_by_year or {}).get(k) or 0.0
        if amount > 0 and (k - 1) > balance_sheet_years_after_10k:
            times.append(max(0.0, k - 1 - years_since_10k))
            levels.append(levels[-1] + 0.5 * float(amount))
    times, levels = np.array(times), np.array(levels)
    # A step already reached at t = 0 just raises the starting level.
    keep = np.r_[times[1:] > times[:-1], True]
    return times[keep], levels[keep]


def _barrier_at(t: float, times: np.ndarray, levels: np.ndarray) -> float:
    return float(levels[np.searchsorted(times, t + 1e-12, side="right") - 1])


def default_probabilities(V0: float, sigma: float, r: float,
                          barrier_times: Sequence[float], barrier_levels: Sequence[float],
                          horizons: Sequence[int] = HORIZON_YEARS,
                          n_paths: int = N_PATHS, steps_per_year: int = STEPS_PER_YEAR,
                          seed: int = SEED) -> Dict[int, float]:
    """
    Cumulative risk-neutral probability of first touching the barrier by each
    horizon (years), as {horizon: PD}. A barrier step between grid points takes
    effect at the next grid point (at most one week late).
    """
    times, levels = np.asarray(barrier_times, float), np.asarray(barrier_levels, float)
    if V0 <= levels[0]:
        return {h: 1.0 for h in horizons}   # already at/below the barrier

    dt = 1.0 / steps_per_year
    n_steps = int(round(max(horizons) * steps_per_year))
    drift, vol = (r - 0.5 * sigma ** 2) * dt, sigma * np.sqrt(dt)
    rng = np.random.default_rng(seed)

    x = np.full(n_paths, np.log(V0))     # log asset value
    log_survival = np.zeros(n_paths)     # log P(no touch so far | path), from the bridge
    alive = np.ones(n_paths, dtype=bool)  # not yet below the barrier at a grid point
    out: Dict[int, float] = {}
    horizon_steps = {int(round(h * steps_per_year)): h for h in horizons}

    for i in range(n_steps):
        # Barrier for [t0, t1). A step at t0 applies from t0 on: a path that is
        # below the new level at t0 defaults now, in the year that starts at t0,
        # not in the year that just ended.
        h = np.log(_barrier_at(i * dt, times, levels))
        alive &= x > h

        x_next = x + drift + vol * rng.standard_normal(n_paths)

        # Brownian bridge: P(touch inside the step | both ends above) = exp(-2 a b / (sigma^2 dt))
        a, b = x - h, x_next - h
        both_above = (a > 0) & (b > 0)
        with np.errstate(over="ignore", invalid="ignore"):
            p_touch = np.where(both_above, np.exp(-2.0 * a * b / (sigma ** 2 * dt)), 1.0)
        with np.errstate(divide="ignore"):   # log(0) = -inf for paths that touched: survival 0
            log_survival += np.log1p(-np.clip(p_touch, 0.0, 1.0))

        alive &= x_next > h
        x = x_next

        if (i + 1) in horizon_steps:
            survival = np.where(alive, np.exp(log_survival), 0.0)
            out[horizon_steps[i + 1]] = float(1.0 - survival.mean())

    return out
