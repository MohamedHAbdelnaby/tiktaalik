import pytest
import numpy as np
from hypothesis import given, strategies as st, settings, HealthCheck

from tiktaalik import matrices, pars


def test_get_nfl_known_regions():
    """Check the stepwise behaviour at the charm and bottom thresholds."""
    mc2 = pars.mc2
    mb2 = pars.mb2

    # Below both thresholds → 3 flavours
    assert matrices.get_nfl(0.0) == 3
    assert matrices.get_nfl(mc2 - 1e-12) == 3

    # At charm threshold → 4 flavours
    assert matrices.get_nfl(mc2) == 4

    # Between charm and bottom → 4 flavours
    mid = (mc2 + mb2) / 2.0
    assert matrices.get_nfl(mid) == 4

    # At bottom threshold → 5 flavours
    assert matrices.get_nfl(mb2) == 5

    # Above both thresholds → 5 flavours
    assert matrices.get_nfl(mb2 + 1.0) == 5


@settings(
    max_examples=200,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.filter_too_much],
)
@given(
    st.tuples(
        st.floats(min_value=0.0, max_value=pars.mb2 * 2.0, allow_nan=False, allow_infinity=False),
        st.floats(min_value=0.0, max_value=pars.mb2 * 2.0, allow_nan=False, allow_infinity=False),
    )
)
def test_get_nfl_monotonic(pair):
    """For any two scales the effective flavour number is monotonic non‑decreasing."""
    a, b = pair
    nfl_a = matrices.get_nfl(a)
    nfl_b = matrices.get_nfl(b)

    if a <= b:
        assert nfl_a <= nfl_b
    else:
        assert nfl_b <= nfl_a
