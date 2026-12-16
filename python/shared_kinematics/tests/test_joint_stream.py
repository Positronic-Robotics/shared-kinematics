import numpy as np
import pytest
import shared_kinematics as sk

TICK = 0.01


def stream() -> sk.JointStream:
    one = np.ones(6)
    limits = sk.RateLimits(max_speed=2 * one, max_accel=12 * one, lower=-3 * one, upper=3 * one, max_dt=TICK)
    return sk.JointStream(limits, rest_after=0.04)


def test_commit_takes_the_joints_sent():
    s = stream()
    s.reset(np.full(6, 0.5), now=0.0)
    goal = np.full(6, 1.0)
    for i in range(1, 6):
        s.step(goal, now=i * TICK)
    before = s.sent
    out = s.step(goal, now=6 * TICK)
    assert out.dt == pytest.approx(TICK)
    cut = before + 0.5 * (out.q - before)
    s.commit(cut)
    np.testing.assert_array_equal(s.sent, cut)
    np.testing.assert_allclose(s.speeds, (cut - before) / TICK, rtol=0, atol=1e-12)


def test_a_reset_with_speeds_starts_the_next_step_from_them():
    s = stream()
    q, speeds, goal = np.full(6, 0.5), np.array([1.0, -0.5, 0.8, 0.0, 2.0, -1.5]), np.full(6, 1.0)
    s.reset(q, now=0.0, speeds=speeds)
    np.testing.assert_array_equal(s.speeds, speeds)
    want = sk.RateLimiter(s.limits).step(q, speeds, goal, TICK)
    out = s.step(goal, now=TICK)
    np.testing.assert_array_equal(out.q, want.q)
    np.testing.assert_array_equal(out.dq, want.dq)
    with pytest.raises(ValueError, match='speeds'):
        s.reset(q, now=1.0, speeds=np.full(6, np.nan))
    np.testing.assert_array_equal(s.sent, out.q)


def test_step_bounds_are_the_limiter_bounds_from_the_speeds_that_the_step_starts_from():
    s = stream()
    s.reset(np.full(6, 0.5), now=0.0)
    for i in range(1, 4):
        s.step(np.full(6, 1.0), now=i * TICK)
    limiter = sk.RateLimiter(s.limits)
    for now, speeds in ((4 * TICK, s.speeds), (3 * TICK + 0.1, np.zeros(6))):  # after a hold, from rest
        bounds = s.step_bounds(now)
        want = limiter.step_bounds(s.sent, speeds, now - 3 * TICK)
        np.testing.assert_array_equal(bounds.least, want.least)
        np.testing.assert_array_equal(bounds.most, want.most)


def test_travel_time_is_the_time_to_rest_on_the_goal():
    s = stream()
    s.reset(np.zeros(6), now=0.0)
    goal = np.full(6, 0.4)
    planned = s.travel_time(goal, dt=TICK)
    steps = 0
    while not (np.array_equal(s.sent, goal) and not s.speeds.any()):
        steps += 1
        s.step(goal, now=steps * TICK)
    assert planned == pytest.approx((steps - 1) * TICK)
    assert s.travel_time(goal, dt=TICK, most=1.0) == 0.0


def test_set_limits_keeps_the_state():
    s = stream()
    s.reset(np.zeros(6), now=0.0)
    for i in range(1, 4):
        s.step(np.full(6, 0.4), now=i * TICK)
    sent, speeds = s.sent, s.speeds
    one = np.ones(6)
    s.set_limits(sk.RateLimits(max_speed=one, max_accel=3 * one, lower=-3 * one, upper=3 * one, max_dt=TICK))
    np.testing.assert_array_equal(s.sent, sent)
    np.testing.assert_array_equal(s.speeds, speeds)
    np.testing.assert_array_equal(s.limits.max_accel, 3 * one)


def test_the_stream_refuses_a_step_before_a_reset_and_a_step_back_in_time():
    s = stream()
    with pytest.raises(RuntimeError, match='reset'):
        s.step(np.zeros(6), now=1.0)
    s.reset(np.full(6, 0.5), now=1.0)
    with pytest.raises(ValueError, match='now'):
        s.step(np.zeros(6), now=0.5)
