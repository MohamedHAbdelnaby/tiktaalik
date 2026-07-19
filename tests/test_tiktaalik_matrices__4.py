import numpy as np
import pytest
from hypothesis import given, strategies as st, settings, HealthCheck

from tiktaalik import matrices, pars


def _expected_nfl(q2: float) -> int:
    """Reference implementation matching the documented logic."""
    nfl = 3
    if q2 >= pars.mc2:
        nfl += 1
    if q2 >= pars.mb2:
        nfl += 1
    return nfl


def _near(val: float, eps: float = 1e-6) -> float:
    """Return a value slightly below the given one, staying on the same side."""
    return np.nextafter(val, -np.inf) if eps == 0 else val - eps * max(1.0, abs(val))


def _far(val: float, eps: float = 1e-6) -> float:
    """Return a value slightly above the given one."""
    return np.nextafter(val, np.inf) if eps == 0 else val + eps * max(1.0, abs(val))


def test_get_nfl_at_known_regions():
    """Check the three expected regimes: below, between, and above thresholds."""
    eps = 1e-8

    # below both thresholds
    q2_low = _near(min(pars.mc2, pars.mb2), eps)
    assert matrices.get_nfl(q2_low) == 3

    # between charm and bottom thresholds
    if pars.mc2 < pars.mb2:
        q2_mid = _far(pars.mc2, eps)
        q2_mid = min(q2_mid, _near(pars.mb2, eps))
        assert matrices.get_nfl(q2_mid) == 4
    else:
        # charm threshold is higher; the region between thresholds is empty.
        # In this case the function should jump from 3 to 5 directly.
        q2_mid = _far(pars.mb2, eps)
        assert matrices.get_nfl(q2_mid) == 5

    # above both thresholds
    q2_high = _far(max(pars.mc2, pars.mb2), eps)
    assert matrices.get_nfl(q2_high) == 5


def test_get_nfl_monotonicity():
    """Increasing Q2 must never decrease the effective number of flavors."""
    q2_vals = np.linspace(0.0, pars.mb2 * 2, num=50)
    nfl_prev = matrices.get_nfl(q2_vals[0])
    for q2 in q2_vals[1:]:
        nfl = matrices.get_nfl(q2)
        assert nfl >= nfl_prev
        nfl_prev = nfl


@settings(
    max_examples=200,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)
@given(
    q2=st.floats(
        min_value=0.0,
        max_value=2.0 * max(pars.mc2, pars.mb2),
        allow_nan=False,
        allow_infinity=False,
    )
)
def test_get_nfl_matches_reference_implementation(q2):
    """Property‑based check that the function agrees with the reference logic."""
    assert matrices.get_nfl(q2) == _expected_nfl(q2)
