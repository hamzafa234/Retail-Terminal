"""Structural credit models.

Black–Cox (1976) first-passage model is the primary model: the firm defaults the
first time asset value touches a barrier H at ANY time before the horizon T, not
only at T. Equity is therefore a down-and-out call on the firm's assets.

The original Merton functions are kept for side-by-side comparison and so that
existing callers keep working.
"""
import warnings
from typing import Callable, List, Optional, Tuple

import numpy as np
from scipy.optimize import fsolve
from scipy.stats import norm


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _broadcast_apply(func: Callable, *args) -> Tuple:
    """Broadcast scalar/array args together, call func per element, return results."""
    arrays = [np.atleast_1d(np.asarray(a, dtype=float)) for a in args]
    shape = np.broadcast_shapes(*(a.shape for a in arrays))
    flat = [np.broadcast_to(a, shape).flatten() for a in arrays]

    # Always float: an integer input array would otherwise truncate the results.
    out1 = np.zeros(flat[0].shape, dtype=float)
    out2 = np.zeros(flat[0].shape, dtype=float)
    for i, row in enumerate(zip(*flat)):
        out1[i], out2[i] = func(*(float(a) for a in row))

    out1, out2 = out1.reshape(shape), out2.reshape(shape)
    if out1.size == 1:
        # .item() works for any one-element array; float() fails on 1-D arrays in NumPy 2.
        return out1.item(), out2.item()
    return out1, out2


def _bs_call(V, K, r, sigma, T):
    sqT = sigma * np.sqrt(T)
    d1 = (np.log(V / K) + (r + 0.5 * sigma ** 2) * T) / sqT
    d2 = d1 - sqT
    return V * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)


# ---------------------------------------------------------------------------
# Black–Cox first-passage model
# ---------------------------------------------------------------------------

def black_cox_equity(V, K, H, r, sigma, T):
    """
    Equity value = down-and-out call on assets (no rebate: equity gets nothing at default).

    V     : asset value
    K     : face value of debt due at T (the call strike)
    H     : default barrier (e.g. KMV default point STD + 0.5 * LTD)
    """
    if V <= H:
        return 0.0  # already at/below the barrier -> defaulted
    sqT = sigma * np.sqrt(T)
    lam = (r + 0.5 * sigma ** 2) / sigma ** 2
    disc = np.exp(-r * T)

    if H <= K:
        # Barrier at or below strike: C_do = C - C_di
        y = np.log(H ** 2 / (V * K)) / sqT + lam * sqT
        c_di = (V * (H / V) ** (2 * lam) * norm.cdf(y)
                - K * disc * (H / V) ** (2 * lam - 2) * norm.cdf(y - sqT))
        return _bs_call(V, K, r, sigma, T) - c_di

    # Barrier above strike
    x1 = np.log(V / H) / sqT + lam * sqT
    y1 = np.log(H / V) / sqT + lam * sqT
    return (V * norm.cdf(x1)
            - K * disc * norm.cdf(x1 - sqT)
            - V * (H / V) ** (2 * lam) * norm.cdf(y1)
            + K * disc * (H / V) ** (2 * lam - 2) * norm.cdf(y1 - sqT))


def _equity_delta(V, K, H, r, sigma, T):
    """dE/dV by finite difference (the closed form is long and error-prone)."""
    h = 1e-5 * V
    up = black_cox_equity(V + h, K, H, r, sigma, T)
    if V - h > H:
        down = black_cox_equity(V - h, K, H, r, sigma, T)
        return (up - down) / (2 * h)
    return (up - black_cox_equity(V, K, H, r, sigma, T)) / h


def _solve_black_cox_one(E, sigma_E, D, H, r, T):
    def equations(x):
        V_A, sigma_A = x
        if V_A <= H or sigma_A <= 0:
            return [1e10, 1e10]
        eq_equity = black_cox_equity(V_A, D, H, r, sigma_A, T) - E
        delta = _equity_delta(V_A, D, H, r, sigma_A, T)
        eq_vol = (V_A / E) * delta * sigma_A - sigma_E          # volatility linkage (Ito)
        return [eq_equity / E, eq_vol / sigma_E]                # scaled for conditioning

    # Merton's solution is a good starting point (Black–Cox -> Merton as H -> 0).
    guess = _solve_merton_one(E, sigma_E, D, r, T)
    if not (np.isfinite(guess).all() and guess[0] > H and guess[1] > 0):
        guess = [max(E + D, 1.01 * H + E), sigma_E * E / (E + D)]

    sol, info, ier, _ = fsolve(equations, guess, full_output=True)
    if ier != 1 or np.max(np.abs(info["fvec"])) > 1e-6:
        warnings.warn(f"Black–Cox solver did not converge (E={E}, sigma_E={sigma_E}, D={D}, H={H})")
        return np.nan, np.nan
    return sol[0], sol[1]


def solve_black_cox(E, sigma_E, D, r, T, H: Optional[float] = None):
    """
    Solve for asset value V_A and asset volatility sigma_A under Black–Cox.

    E       : market value of equity (market cap)
    sigma_E : annualized equity volatility
    D       : face value of debt due at T (strike of the down-and-out call)
    r       : risk-free rate
    T       : horizon in years
    H       : default barrier; defaults to D. With KMV-style inputs use
              H = short-term debt + 0.5 * long-term debt and D = total debt face value.
    All accept scalars or array-likes (broadcast together).
    Returns (V_A, sigma_A); NaN where the solver fails to converge.
    """
    if H is None:
        H = D
    if np.any(np.asarray(H) <= 0):
        raise ValueError("Barrier H must be positive.")
    return _broadcast_apply(
        lambda E_, sE, D_, H_, r_, T_: _solve_black_cox_one(E_, sE, D_, H_, r_, T_),
        E, sigma_E, D, H, r, T,
    )


def black_cox_default_probability(V_A, sigma_A, H, T, mu):
    """
    Probability that asset value hits barrier H at any time before T.

    For GBM with drift mu, m = mu - sigma^2/2:
      PD = N[(ln(H/V) - mT)/(sigma sqrt T)] + (H/V)^(2m/sigma^2) * N[(ln(H/V) + mT)/(sigma sqrt T)]

    mu = r gives a risk-neutral PD; pass an estimated real-world asset drift for a
    physical PD. Accepts scalars or arrays; returns PD with the broadcast shape.
    """
    V, s, H, T, mu = (np.asarray(x, dtype=float) for x in (V_A, sigma_A, H, T, mu))
    m = mu - 0.5 * s ** 2
    sqT = s * np.sqrt(T)
    with np.errstate(divide="ignore", invalid="ignore"):
        log_hv = np.log(H / V)
        pd = (norm.cdf((log_hv - m * T) / sqT)
              + (H / V) ** (2 * m / s ** 2) * norm.cdf((log_hv + m * T) / sqT))
    pd = np.where(V <= H, 1.0, np.clip(pd, 0.0, 1.0))  # at/below barrier = defaulted
    return pd.item() if pd.size == 1 else pd


def equivalent_distance_to_default(pd):
    """DD such that N(-DD) = PD, so Black–Cox results fit columns/reports built for Merton DD."""
    pd = np.clip(np.asarray(pd, dtype=float), 1e-300, 1 - 1e-16)
    dd = -norm.ppf(pd)
    return dd.item() if dd.size == 1 else dd


# ---------------------------------------------------------------------------
# Merton (kept for comparison and backward compatibility)
# ---------------------------------------------------------------------------

def _solve_merton_one(E, sigma_E, D, r, T):
    def equations(x):
        V_A, sigma_A = x
        if V_A <= 0 or sigma_A <= 0:
            return [1e10, 1e10]
        d1 = (np.log(V_A / D) + (r + 0.5 * sigma_A ** 2) * T) / (sigma_A * np.sqrt(T))
        d2 = d1 - sigma_A * np.sqrt(T)
        eq_equity = V_A * norm.cdf(d1) - D * np.exp(-r * T) * norm.cdf(d2) - E   # equity = call on assets
        eq_vol = (V_A / E) * norm.cdf(d1) * sigma_A - sigma_E                     # volatility linkage
        return [eq_equity, eq_vol]

    guess = [E + D, sigma_E * E / (E + D)]
    return fsolve(equations, guess)


def solve_merton(E, sigma_E, D, r, T):
    """
    Solve for asset value V_A and asset volatility sigma_A under Merton.
    Same inputs as solve_black_cox (no barrier). Kept for comparison.
    """
    return _broadcast_apply(_solve_merton_one, E, sigma_E, D, r, T)


def default_probabilities(distances_to_default) -> List[float]:
    """Merton PD = N(-DD), rounded to 4 dp."""
    return [round(x, 4) for x in norm.cdf([-d for d in distances_to_default]).tolist()]
