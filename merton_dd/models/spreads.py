"""Model-implied credit spreads, and how they compare with a bond's market spread.

The models give a default probability; the bond market gives a spread. To compare
them, each model's probability is turned into a spread with the same formula:

    spread = -ln(1 - LGD * Q(T)) / T

Q(T) is the model's cumulative risk-neutral probability of default by the bond's
maturity T (years), and LGD is the share of the bond lost in a default. This is
the price of a zero-coupon bond that loses LGD of its value if the company
defaults before T ("recovery of Treasury"), written as a yield over the risk-free
rate. Using one formula for all three models keeps the comparison fair: they
differ only in Q(T). Risk-neutral probabilities are the right ones here, because
bond prices are set with investors' compensation for risk built in.

The model spread is continuously compounded and the market G-spread is quoted on
semiannual yields; the difference is a few bp at most and is ignored.
"""
from typing import Dict

import numpy as np
import pandas as pd
from scipy.stats import norm

LGD = 0.60          # loss given default: senior unsecured bonds recover about 40% on average
MAX_STALE_DAYS = 10  # a market spread older than this is not matched to a valuation date


def merton_default_probability(V, sigma, D, r, T):
    """Risk-neutral probability that assets end below D at time T: N(-d2)."""
    d2 = (np.log(V / D) + (r - 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    return float(norm.cdf(-d2))


def spread_bp(default_probability: float, T: float, lgd: float = LGD) -> float:
    """Spread (bp) of a zero-coupon bond maturing at T that loses `lgd` if default comes first."""
    expected_loss = min(max(lgd * default_probability, 0.0), 1.0 - 1e-12)
    return -np.log1p(-expected_loss) / T * 1e4


def align(model: pd.DataFrame, market: pd.DataFrame, max_stale_days: int = MAX_STALE_DAYS) -> pd.DataFrame:
    """
    The model spreads (one row per valuation date) next to the market spread on
    each date: the last trade on or before it, if that trade is at most
    `max_stale_days` old. Oldest first; market_bp is NaN where there is no such trade.
    """
    left = model.sort_index().rename_axis("date").reset_index()
    right = (market[["spread_bp"]].rename(columns={"spread_bp": "market_bp"})
             .sort_index().rename_axis("date").reset_index())
    for frame in (left, right):   # merge_asof needs the same timestamp precision on both sides
        frame["date"] = pd.to_datetime(frame["date"]).astype("datetime64[ns]")
    out = pd.merge_asof(left, right, on="date", direction="backward",
                        tolerance=pd.Timedelta(days=max_stale_days))
    return out.set_index("date")


def compare(model_bp: pd.Series, market_bp: pd.Series) -> Dict[str, float]:
    """
    How one model's spreads line up with the market's, over the dates both have:
      n             number of dates
      mean_model    average model spread (bp)
      mean_market   average market spread (bp)
      mean_gap      average of model - market (bp): negative = model too low
      mae           average size of the gap (bp)
      corr_levels   correlation of the two spreads
      corr_changes  correlation of their changes from one date to the next:
                    does the model move when the market moves?
    Correlations are NaN with fewer than 3 values, or when either series never moves.
    """
    both = pd.concat({"model": model_bp, "market": market_bp}, axis=1).dropna().sort_index()
    gap = both["model"] - both["market"]
    changes = both.diff().dropna()
    nan = float("nan")

    def corr(frame):   # NaN, not a warning, when there are too few points or a series never moves
        if len(frame) < 3 or (frame.std() == 0).any():
            return nan
        return frame["model"].corr(frame["market"])

    return {
        "n": len(both),
        "mean_model": both["model"].mean() if len(both) else nan,
        "mean_market": both["market"].mean() if len(both) else nan,
        "mean_gap": gap.mean() if len(both) else nan,
        "mae": gap.abs().mean() if len(both) else nan,
        "corr_levels": corr(both),
        "corr_changes": corr(changes),
    }
