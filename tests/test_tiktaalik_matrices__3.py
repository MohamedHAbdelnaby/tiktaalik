# tests/test_get_nfl.py
"""Tests for tiktaalik.matrices.get_nfl.

The function returns the effective number of flavors (3, 4 or 5) depending on
whether the scale Q2 is above the charm (mc2) and bottom (mb2) mass thresholds.
The tests check the expected discrete values, monotonicity, and inclusive
behaviour at the thresholds.  Numerical tolerances are not needed because the
return type is integral.
"""

import numpy as np
import pytest
from hypothesis import given, strategies as st, settings, HealthCheck

from tiktaalik import matrices, pars


def _expected_nfl(q2: float) -> int:
    """Reference implementation matching the specification."""
    count = 0
    for m2 in (pars.mc2, pars.mb2):
        if q2 >= m2:
            count += 1
    return 3 + count


def test_get_nfl_known_regions():
    """Check the three possible return values in the three Q2 regions."""
    low_thr = min(pars.mc2, pars.mb2)
    high_thr = max(pars.mc2, pars.mb2)

    # Region below the lowest threshold → 3 flavors
    q2_below = low_thr - 1.0e-6
    assert matrices.get_nfl(q2_below) == 3

    # Region between thresholds → 4 flavors
    if low_thr != high_thr:
        q2_between = (low_thr + high_thr) / 2.0
        assert matrices.get_nfl(q2_between) == 4

    # Region above the highest threshold → 5 flavors
    q2_above = high_thr + 1.0e-6
    assert matrices.get_nfl(q2_above) == 5


def test_get_nfl_inclusive_at_thresholds():
    """Thresholds are inclusive (>=) so the flavor count increases at the exact value."""
    for thr in (pars.mc2, pars.mb2):
        # The expected count is at least 4 (if the other threshold is lower) or 5
        expected = _expected_nfl(thr)
        assert matrices.get_nfl(thr) == expected
        # Verify that a value infinitesimally below does not include this threshold
        below = np.nextafter(thr, -np.inf)
        assert matrices.get_nfl(below) == expected - 1


@given(
    a=st.floats(min_value=0.0, max_value=1e6, allow_nan=False, allow_infinity=False),
    b=st.floats(min_value=0.0, max_value=1e6, allow_nan=False, allow_infinity=False),
)
@settings(suppress_health_check=[HealthCheck.too_slow])
def test_get_nfl_monotonicity(a, b):
    """If a ≤ b then get_nfl(a) ≤ get_nfl(b)."""
    lo, hi = (a, b) if a <= b else (b, a)
    nfl_lo = matrices.get_nfl(lo)
    nfl_hi = matrices.get_nfl(hi)
    assert nfl_lo <= nfl_hi


def test_get_nfl_returns_int():
    """The function should return a Python int, not a NumPy scalar."""
    q2 = (pars.mc2 + pars.mb2) / 2.0
    result = matrices.get_nfl(q2)
    assert isinstance(result, int)
