"""KMV Monte Carlo: checked against the Black-Cox closed form and basic properties."""
import numpy as np
import pytest

from merton_dd.models.merton import black_cox_default_probability
from merton_dd.models.monte_carlo import default_probabilities, step_up_barrier


@pytest.mark.parametrize("V, sigma, H, r", [
    (215.3, 0.278, 120.0, 0.04),
    (146.4, 0.302, 100.0, 0.04),
    (130.0, 0.45, 100.0, 0.03),
])
def test_flat_barrier_reproduces_black_cox(V, sigma, H, r):
    times, levels = step_up_barrier(H)
    mc = default_probabilities(V, sigma, r, times, levels)
    for T, pd in mc.items():
        exact = black_cox_default_probability(V, sigma, H, T, r)
        se = np.sqrt(exact * (1 - exact) / 20_000)
        assert pd == pytest.approx(exact, abs=4 * se + 0.003)   # sampling error + weekly grid


def test_step_up_barrier_levels_and_times():
    times, levels = step_up_barrier(100.0, {1: 30.0, 2: 20.0, 3: None, 4: 10.0, 5: 10.0})
    assert list(times) == [0.0, 1.0, 3.0, 4.0]          # year 1 never steps; year 3 missing
    assert list(levels) == [100.0, 110.0, 115.0, 120.0]


def test_steps_move_earlier_after_the_filing_date():
    times, levels = step_up_barrier(100.0, {2: 20.0, 3: 20.0}, years_since_10k=0.25)
    assert list(times) == [0.0, 0.75, 1.75]
    assert list(levels) == [100.0, 110.0, 120.0]


def test_step_already_reached_raises_the_starting_level():
    times, levels = step_up_barrier(100.0, {2: 20.0}, years_since_10k=1.0)
    assert list(times) == [0.0] and list(levels) == [110.0]


def test_no_ladder_is_flat():
    for ladder in (None, {}, {2: None, 3: 0}):
        times, levels = step_up_barrier(100.0, ladder)
        assert list(times) == [0.0] and list(levels) == [100.0]


def test_ladder_raises_pd_and_term_structure_is_cumulative():
    flat = default_probabilities(146.4, 0.302, 0.04, *step_up_barrier(100.0))
    ladder = default_probabilities(146.4, 0.302, 0.04, *step_up_barrier(100.0, {2: 20, 3: 20, 4: 10, 5: 10}))
    assert ladder[1] == pytest.approx(flat[1], abs=1e-9)   # nothing steps before year 1
    for T in (2, 3, 4, 5):
        assert ladder[T] > flat[T]
    assert [ladder[T] for T in (1, 2, 3, 4, 5)] == sorted(ladder.values())


def test_at_or_below_the_barrier_is_default():
    assert default_probabilities(90.0, 0.3, 0.04, *step_up_barrier(100.0)) == {1: 1.0, 2: 1.0, 3: 1.0, 4: 1.0, 5: 1.0}


def test_results_are_reproducible():
    args = (146.4, 0.302, 0.04, *step_up_barrier(100.0, {2: 20}))
    assert default_probabilities(*args) == default_probabilities(*args)


def test_tranche_already_in_a_later_balance_sheet_is_not_counted_twice():
    """Valued on a 10-Q 1.1 years after the 10-K: tranche 2 (current at 1.0) is in its CL already."""
    times, levels = step_up_barrier(100.0, {2: 20.0, 3: 20.0},
                                    years_since_10k=1.25, balance_sheet_years_after_10k=1.1)
    assert list(times) == [0.0, 0.75] and list(levels) == [100.0, 110.0]


def test_tranche_current_after_the_balance_sheet_raises_the_start():
    """Balance sheet 0.9 years after the 10-K, valued at 1.25: tranche 2 turned current in between."""
    times, levels = step_up_barrier(100.0, {2: 20.0, 3: 20.0},
                                    years_since_10k=1.25, balance_sheet_years_after_10k=0.9)
    assert list(times) == [0.0, 0.75] and list(levels) == [110.0, 120.0]

