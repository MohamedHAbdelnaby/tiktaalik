import numpy as np
import pytest
from hypothesis import given, strategies as st, settings, HealthCheck

from tiktaalik import pars
from tiktaalik.matrices import get_nfl


def test_get_nfl_boundary_values():
    """Check the three possible flavor counts at the known thresholds."""
    mc2 = pars.mc2
    mb2 = pars.mb2

    # Below both thresholds → 3 flavors
    assert get_nfl(0.0) == 3
    assert get_nfl(mc2 - 1e-12) == 3

    # At or above charm threshold, below bottom → 4 flavors
    assert get_nfl(mc2) == 4
    assert get_nfl((mc2 + mb2) / 2) == 4

    # At or above bottom threshold → 5 flavors
    assert get_nfl(mb2) == 5
    assert get_nfl(mb2 + 1.0) == 5

    # Return type should be an int (or bool‑compatible int)
    assert isinstance(get_nfl(mc2), (int, np.integer))


@settings(
    max_examples=50,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
    # deterministic seed
    database=None,
)
@given(
    low=st.floats(min_value=0.0, max_value=pars.mb2 * 2, allow_nan=False, allow_infinity=False),
    delta=st.floats(min_value=0.0, max_value=pars.mb2 * 2, allow_nan=False, allow_infinity=False),
)
def test_get_nfl_monotonicity(low, delta):
    """The effective number of flavors must be non‑decreasing with Q²."""
    high = low + delta
    nfl_low = get_nfl(low)
    nfl_high = get_nfl(high)
    assert nfl_low <= nfl_high
    # The result must be one of the allowed values
    assert nfl_low in (3, 4, 5)
    assert nfl_high in (3, 4, 5)


def test_get_nfl_consistency_with_manual_count():
    """Directly compare the implementation with the explicit sum logic."""
    mc2 = pars.mc2
    mb2 = pars.mb2

    @given(Q2=st.floats(min_value=0.0, max_value=pars.mb2 * 2, allow_nan=False, allow_infinity=False))
    def inner(Q2):
        manual = 3 + sum(1 for m2 in (mc2, mb2) if Q2 >= m2)
        assert get_nfl(Q2) == manual

    inner()
