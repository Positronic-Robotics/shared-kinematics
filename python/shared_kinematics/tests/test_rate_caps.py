"""The caps of RateLimits and TrackParams are one RateCaps in C++. Python keeps the flat keywords and attributes."""

import numpy as np
import pytest
import shared_kinematics as sk
from test_rate_limiter import CASES, read_case

SPEED = np.array([2.0, 1.5, 3.0, 0.5, 4.0, 2.5, 1.0])
ACCEL = np.array([10.0, 5.0, 20.0, 2.0, np.inf, 8.0, 12.0])


def _check_caps(owner, max_dt: float) -> None:
    np.testing.assert_array_equal(owner.max_speed, SPEED)
    np.testing.assert_array_equal(owner.max_accel, ACCEL)
    assert owner.max_dt == max_dt
    for name in ('max_speed', 'max_accel'):
        assert not getattr(owner, name).flags.writeable, name
    with pytest.raises(AttributeError):
        owner.max_dt = 1.0


def test_rate_limits_keep_their_flat_keywords_and_attributes():
    lower, upper = -np.arange(1.0, 8.0), np.arange(1.0, 8.0)
    limits = sk.RateLimits(max_speed=SPEED, max_accel=ACCEL, lower=lower, upper=upper, max_dt=0.002)
    _check_caps(limits, 0.002)
    np.testing.assert_array_equal(limits.lower, lower)
    np.testing.assert_array_equal(limits.upper, upper)
    _check_caps(sk.RateLimiter(limits).limits, 0.002)
    _check_caps(sk.JointStream(limits, 1.0).limits, 0.002)


def test_track_params_keep_their_flat_keywords_and_attributes(fr3):
    params = sk.TrackParams(max_speed=SPEED, max_accel=ACCEL, max_dt=0.01, standoff=0.3)
    _check_caps(params, 0.01)
    assert params.standoff == 0.3
    tracker = sk.Tracker(sk.guard(fr3), fr3.chain.find('link8'), params=params)
    _check_caps(tracker.params, 0.01)


def test_the_binding_gives_the_recorded_bits_of_each_case():
    """The module builds with no fused multiply-add, so each step has the bits of tests/rate_cases.txt."""
    cases = [read_case(line) for line in CASES.read_text().splitlines()]
    assert len(cases) >= 80
    for c in cases:
        out = sk.RateLimiter(c.limits).step(c.q, c.dq, c.goal, c.dt)
        np.testing.assert_array_equal(out.q, c.out_q, err_msg=c.label)
        np.testing.assert_array_equal(out.dq, c.out_dq, err_msg=c.label)
        assert (out.accel_bound, out.joint_limit) == (c.accel_bound, c.joint_limit), c.label
