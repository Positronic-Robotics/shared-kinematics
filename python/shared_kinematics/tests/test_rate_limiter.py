from pathlib import Path
from typing import NamedTuple

import numpy as np
import pytest
import shared_kinematics as sk

CASES = Path(__file__).resolve().parents[3] / 'tests' / 'rate_cases.txt'


class RateCase(NamedTuple):
    label: str
    limits: sk.RateLimits
    q: np.ndarray
    dq: np.ndarray
    goal: np.ndarray
    dt: float
    out_q: np.ndarray
    out_dq: np.ndarray
    accel_bound: bool
    joint_limit: list[int]


def read_case(line: str) -> RateCase:
    """One line of tests/rate_cases.txt, in the format of tests/rate_cases.hpp."""
    label, *tokens = line.split()
    dt, max_dt, n = float(tokens[0]), float(tokens[1]), int(tokens[2])
    vectors = [np.array([float(t) for t in tokens[3 + i * n : 3 + (i + 1) * n]]) for i in range(9)]
    rest = [int(t) for t in tokens[3 + 9 * n :]]
    speed, accel, lower, upper, q, dq, goal, out_q, out_dq = vectors
    limits = sk.RateLimits(max_speed=speed, max_accel=accel, lower=lower, upper=upper, max_dt=max_dt)
    return RateCase(label, limits, q, dq, goal, dt, out_q, out_dq, bool(rest[0]), rest[2 : 2 + rest[1]])


def yam_like(**change) -> sk.RateLimits:
    limits = {
        'max_speed': np.full(6, np.pi),
        'max_accel': np.full(6, 12.0),
        'lower': np.array([-2.6, 0.0, 0.0, -1.6, -1.6, -2.1]),
        'upper': np.array([3.1, 3.6, 3.6, 1.6, 1.6, 2.1]),
        'max_dt': 0.01,
    }
    return sk.RateLimits(**(limits | change))


def with_brake(limits: sk.RateLimits, accel, offset) -> sk.RateLimits:
    """`limits` with a range brake of `accel` and `offset` on each joint."""
    n = len(limits.max_speed)
    brake = sk.RangeBrake(accel=np.broadcast_to(accel, n), offset=np.broadcast_to(offset, n))
    caps = {'max_speed': limits.max_speed, 'max_accel': limits.max_accel, 'max_dt': limits.max_dt}
    return sk.RateLimits(**caps, lower=limits.lower, upper=limits.upper, brake=brake)


def test_the_binding_gives_the_bits_of_the_cpp_core_on_each_recorded_case():
    """The module builds with no fused multiply-add, so each step has the bits of tests/rate_cases.txt. The brake at
    max_accel with offset 0 is the brake with none set."""
    cases = [read_case(line) for line in CASES.read_text().splitlines()]
    assert len(cases) >= 80
    for c in cases:
        for limits in (c.limits, with_brake(c.limits, c.limits.max_accel, 0.0)):
            out = sk.RateLimiter(limits).step(c.q, c.dq, c.goal, c.dt)
            np.testing.assert_array_equal(out.q, c.out_q, err_msg=c.label)
            np.testing.assert_array_equal(out.dq, c.out_dq, err_msg=c.label)
            assert (out.accel_bound, out.joint_limit) == (c.accel_bound, c.joint_limit), c.label


def test_a_far_goal_from_rest_ramps_and_lands_on_the_goal():
    limiter = sk.RateLimiter(yam_like())
    q, dq = np.full(6, 0.5), np.zeros(6)
    goal = q + np.array([0.8, 0.0, 0.1, 0.0, 0.0, 0.0])
    speeds = [dq]
    for _ in range(200):
        out = limiter.step(q, dq, goal, 0.01)
        q, dq = out.q, out.dq
        speeds.append(dq)
    accel = np.abs(np.diff(np.array(speeds), axis=0)) / 0.01
    assert accel.max() <= 12.0 + 1e-6
    assert np.array_equal(q, goal) and not dq.any()


def test_a_joint_stops_on_its_limit_when_the_goal_is_past_it():
    limiter = sk.RateLimiter(yam_like())
    q, dq = np.full(6, 0.5), np.zeros(6)
    goal = q.copy()
    goal[3] = 2.5
    out = limiter.step(q, dq, goal, 0.01)
    assert out.joint_limit == [3]
    for _ in range(200):
        out = limiter.step(q, dq, goal, 0.01)
        q, dq = out.q, out.dq
        assert q[3] <= 1.6
    assert q[3] == 1.6 and not dq.any()


def test_a_shorter_tick_after_a_landing_does_not_pass_the_goal():
    one = np.ones(1)
    limiter = sk.RateLimiter(sk.RateLimits(max_speed=one, max_accel=one, lower=-one, upper=one, max_dt=0.01))
    q, dq, goal = np.zeros(1), np.zeros(1), np.full(1, 1e-4)
    for i in range(400):
        out = limiter.step(q, dq, goal, 0.01 if i % 2 == 0 else 0.005)
        assert out.q[0] <= goal[0], f'step {i} passes the goal'
        q, dq = out.q, out.dq
    assert np.array_equal(q, goal) and not dq.any()


def test_with_random_tick_lengths_a_run_keeps_the_caps_and_rests_on_the_goal():
    rng = np.random.default_rng(31)
    limiter = sk.RateLimiter(yam_like())
    q, dq = np.full(6, 0.5), np.zeros(6)
    goal = q + np.array([0.8, 0.0, 0.1, -0.3, 0.0, 0.2])
    for _ in range(3000):
        dt = 0.01 * 10.0 ** rng.uniform(-4.0, 0.0)
        out = limiter.step(q, dq, goal, dt)
        assert np.all((out.q - goal) * (0.5 - goal) >= 0)
        assert np.all(np.abs(out.dq - dq) <= 12.0 * dt + 1e-9 + 1e-14 / dt)
        q, dq = out.q, out.dq
    assert np.array_equal(q, goal) and not dq.any()


REST_CASES = [
    (0.8, 0.0, -1.0, 0.0),
    (-0.8, 0.0, -1.0, 0.0),
    (1e-30, 0.0, -1.0, 0.0),
    (0.8, 0.5, -1.0, 0.5),
    (0.8, -0.5, 0.0, 0.0),
]


@pytest.mark.parametrize(('start', 'goal', 'lower', 'rest'), REST_CASES)
def test_a_joint_rests_exactly_on_a_goal_or_a_limit_at_zero(start, goal, lower, rest):
    limits = sk.RateLimits(
        max_speed=np.full(1, np.pi), max_accel=np.full(1, 12.0), lower=np.full(1, lower), upper=np.ones(1), max_dt=0.01
    )
    limiter = sk.RateLimiter(limits)
    q, dq = np.full(1, start), np.zeros(1)
    for _ in range(200):
        out = limiter.step(q, dq, np.full(1, goal), 0.01)
        assert (out.q[0] - rest) * (start - rest) >= 0
        q, dq = out.q, out.dq
    assert q[0] == rest and dq[0] == 0.0


def test_the_step_bounds_hold_every_step_and_a_far_goal_reaches_them():
    rng = np.random.default_rng(5)
    limiter = sk.RateLimiter(yam_like())
    for _ in range(500):
        q, dq = rng.uniform(-0.5, 1.5, 6), rng.uniform(-4.0, 4.0, 6)
        dt = 0.01 * rng.uniform(0.2, 3.0)
        bounds = limiter.step_bounds(q, dq, dt)
        turn = limiter.step(q, dq, q + rng.uniform(-2.0, 2.0, 6), dt).q - q
        assert np.all(turn >= bounds.least - 1e-12) and np.all(turn <= bounds.most + 1e-12)
    q, dq = np.full(6, 0.5), np.zeros(6)
    bounds = limiter.step_bounds(q, dq, 0.01)
    np.testing.assert_allclose(bounds.most, np.full(6, 12.0 * 0.01**2), rtol=0, atol=1e-15)
    far = limiter.step(q, dq, q + np.array([2.0, 0.0, 0.0, 0.0, 0.0, 0.0]), 0.01).q - q
    assert far[0] == pytest.approx(bounds.most[0], abs=1e-12)


def test_a_late_tick_moves_as_far_as_one_tick():
    limiter = sk.RateLimiter(yam_like())
    q, dq, goal = np.full(6, 0.2), np.full(6, 0.8), np.full(6, 1.4)
    on_time, late = limiter.step(q, dq, goal, 0.01), limiter.step(q, dq, goal, 0.2)
    assert np.array_equal(on_time.q, late.q) and np.array_equal(on_time.dq, late.dq)


def test_with_no_acceleration_cap_a_step_takes_the_speed_cap_at_once_and_lands_on_a_goal_in_reach():
    limiter = sk.RateLimiter(yam_like(max_accel=np.full(6, np.inf)))
    q = np.full(6, 0.5)
    far = limiter.step(q, np.zeros(6), np.full(6, 1.5), 0.01)
    np.testing.assert_allclose(far.dq, np.full(6, np.pi), rtol=1e-12)
    assert not far.accel_bound
    near = q + np.array([0.02, -0.03, 0.01, 0.0, 0.031, -0.005])
    assert np.array_equal(limiter.step(q, np.full(6, np.pi), near, 0.01).q, near)


def test_the_stop_speed_leaves_a_rest_that_the_joint_can_stop_in():
    rng = np.random.default_rng(9)
    distance, dt, accel = rng.uniform(1e-6, 5.0, 1000), rng.uniform(1e-4, 0.1, 1000), rng.uniform(0.5, 200.0, 1000)
    v = sk.RateLimiter.stop_speed(distance, dt, accel)
    assert v.shape == distance.shape and np.all(v > 0) and np.all(v * dt <= distance)
    np.testing.assert_allclose(v**2 + 2 * accel * dt * v, 2 * accel * distance, rtol=1e-12, atol=0)
    assert sk.RateLimiter.stop_speed(float(distance[3]), float(dt[3]), float(accel[3])) == v[3]


def test_the_stop_speed_is_zero_at_or_past_the_limit_and_infinite_with_no_limit():
    stop = sk.RateLimiter.stop_speed(np.array([0.0, -0.3, -np.inf, np.inf]), 0.01, 12.0)
    assert np.array_equal(stop, np.array([0.0, 0.0, 0.0, np.inf]))
    assert sk.RateLimiter.stop_speed(0.2, 0.01, np.inf) == 0.2 * (1.0 / 0.01)


def test_the_step_bounds_brake_at_the_stop_speed():
    q = np.full(6, 0.5)
    q[3] = 1.6 - 0.2
    most = sk.RateLimiter(yam_like()).step_bounds(q, np.full(6, np.pi), 0.01).most
    assert most[3] == sk.RateLimiter.stop_speed(1.6 - q[3], 0.01, 12.0) * 0.01


def test_the_stop_speed_with_an_offset_is_the_closed_form_of_its_law():
    rng = np.random.default_rng(13)
    distance, dt = rng.uniform(-0.2, 2.0, 1000), rng.uniform(0.0, 0.1, 1000)
    accel, offset = rng.uniform(0.5, 30.0, 1000), rng.uniform(0.0, 0.5, 1000)
    v = sk.RateLimiter.stop_speed(distance, dt, accel, offset)
    b = accel * dt + offset
    root = np.sqrt(np.maximum(0.0, b**2 + 2 * accel * distance - offset**2))
    np.testing.assert_allclose(v, np.maximum(0.0, root - b), rtol=0, atol=1e-14 * (root + b).max())
    assert np.all(v[distance <= offset**2 / (2 * accel)] == 0.0)
    assert 0 < np.count_nonzero(v) < v.size
    assert sk.RateLimiter.stop_speed(0.3, 0.01, 12.0, offset=0.0) == sk.RateLimiter.stop_speed(0.3, 0.01, 12.0)


def test_a_tick_of_no_time_is_a_hold():
    limiter = sk.RateLimiter(with_brake(yam_like(), 6.0, 0.3))
    q, dq = np.array([0.0, 1.0, 3.7, 0.0, -0.4, 1.0]), np.array([0.5, -1.0, 2.0, 0.0, 4.0, -0.1])
    out = limiter.step(q, dq, q + 0.5, 0.0)
    assert np.array_equal(out.q, q) and np.array_equal(out.dq, dq) and out.dt == 0.0
    assert not out.accel_bound and out.joint_limit == []
    bounds = limiter.step_bounds(q, dq, 0.0)
    assert not bounds.least.any() and not bounds.most.any()
    distance = np.array([0.5, 2.0])
    np.testing.assert_allclose(
        sk.RateLimiter.stop_speed(distance, 0.0, 6.0, 0.3), np.sqrt(12.0 * distance) - 0.3, rtol=1e-14
    )


def test_each_step_and_its_bounds_keep_the_range_brake():
    rng = np.random.default_rng(17)
    limits = with_brake(yam_like(), 6.0, 0.3)
    limiter = sk.RateLimiter(limits)
    braked = 0
    for _ in range(500):
        # Some joints start past their range or in the rest band, and some faster than the brake.
        q, dq = rng.uniform(-3.5, 3.5, 6), rng.uniform(-4.0, 4.0, 6)
        dt = 0.01 * rng.uniform(0.2, 3.0)
        h = min(dt, 0.01)
        out = limiter.step(q, dq, q + rng.uniform(-4.0, 4.0, 6), dt)
        bounds = limiter.step_bounds(q, dq, dt)
        up = sk.RateLimiter.stop_speed(limits.upper - q, h, 6.0, 0.3)
        down = -sk.RateLimiter.stop_speed(q - limits.lower, h, 6.0, 0.3)
        assert np.all(np.isfinite(out.q)) and np.all(np.isfinite(out.dq))
        assert np.all(out.dq <= up + 1e-12 + 1e-14 / h) and np.all(out.dq >= down - 1e-12 - 1e-14 / h)
        assert np.all(bounds.most <= up * h) and np.all(bounds.least >= down * h)
        braked += bool(out.joint_limit)
    assert braked > 100


def test_with_a_brake_a_goal_in_the_band_ends_at_its_edge_and_the_line_slows():
    """FR3-like caps: no acceleration cap, a brake at 6 rad/s^2 with an offset of 0.3 rad/s."""
    limits = with_brake(yam_like(max_accel=np.full(6, np.inf)), 6.0, 0.3)
    limiter = sk.RateLimiter(limits)
    band = 0.3 * 0.3 / (2.0 * 6.0) + 0.3 * 0.01
    q, goal = np.full(6, 0.5), np.full(6, 0.5)
    goal[0], goal[3] = 1.0, limits.upper[3] - 0.5 * band
    first = limiter.step(q, np.zeros(6), goal, 0.01)
    assert first.joint_limit == [3] and not first.accel_bound
    at, dq = q, np.zeros(6)
    for _ in range(1000):
        out = limiter.step(at, dq, goal, 0.01)
        if np.array_equal(out.q, at):
            break
        line = (out.q - at) / np.linalg.norm(out.q - at)
        aim = np.where(np.arange(6) == 3, limits.upper - band, goal)
        np.testing.assert_allclose(line, (aim - at) / np.linalg.norm(aim - at), rtol=0, atol=1e-12)
        at, dq = out.q, out.dq
    assert np.array_equal(out.q, at) and not out.dq.any()
    assert at[3] == limits.upper[3] - band and at[0] == 1.0


def test_goal_within_range_clamps_into_the_goal_range_and_a_joint_in_the_band_keeps_its_place():
    limiter = sk.RateLimiter(with_brake(yam_like(), 6.0, 0.3))
    band = 0.3 * 0.3 / (2.0 * 6.0) + 0.3 * 0.01
    lower, upper = limiter.limits.lower, limiter.limits.upper
    q = np.full(6, 0.5)
    q[4] = upper[4] - 0.5 * band
    goal = np.array([9.0, -9.0, 0.6, 1.6, 9.0, 0.5])
    want = [upper[0] - band, lower[1] + band, 0.6, upper[3] - band, q[4], 0.5]
    np.testing.assert_array_equal(limiter.goal_within_range(q, goal), want)
    with pytest.raises(ValueError, match='goal'):
        limiter.goal_within_range(q, np.zeros(7))


@pytest.mark.parametrize(
    ('distance', 'dt', 'accel', 'offset', 'name'),
    [
        (np.nan, 0.01, 12.0, 0.0, 'distance'),
        (0.2, -0.01, 12.0, 0.0, 'dt'),
        (0.2, np.inf, 12.0, 0.0, 'dt'),
        (0.2, 0.01, 0.0, 0.0, 'accel'),
        (0.2, 0.01, 12.0, -0.1, 'offset'),
        (0.2, 0.01, 12.0, np.nan, 'offset'),
        (0.2, 0.01, np.inf, 0.1, 'offset'),
    ],
)
def test_a_stop_speed_with_no_meaning_is_refused(distance, dt, accel, offset, name):
    with pytest.raises(ValueError, match=name):
        sk.RateLimiter.stop_speed(distance, dt, accel, offset)


@pytest.mark.parametrize(
    'change',
    [
        {'max_speed': np.zeros(6)},
        {'max_accel': np.full(6, -1.0)},
        {'max_accel': np.full(6, np.nan)},
        {'max_dt': 0.0},
        {'upper': np.zeros(5)},
        {'lower': np.full(6, 4.0)},
    ],
)
def test_limits_with_no_meaning_are_refused(change):
    with pytest.raises(ValueError):
        sk.RateLimiter(yam_like(**change))


@pytest.mark.parametrize(
    ('accel', 'offset', 'message'),
    [
        (np.full(6, 12.5), 0.0, 'brake.accel of joint 0 is above max_accel'),
        (np.full(6, np.inf), 0.0, 'brake.accel of joint 0 is above max_accel'),
        (np.zeros(6), 0.0, 'brake.accel of joint 0 is not above 0'),
        (np.full(6, 6.0), -0.1, 'brake.offset of joint 0 is not finite and 0 or more'),
        (np.full(5, 6.0), 0.0, 'brake.accel does not have 6 joints'),
    ],
)
def test_a_range_brake_with_no_meaning_is_refused(accel, offset, message):
    with pytest.raises(ValueError, match=message):
        sk.RateLimiter(yam_like(brake=sk.RangeBrake(accel=accel, offset=np.full(6, offset))))


def test_an_offset_with_an_infinite_brake_accel_is_refused():
    limits = with_brake(yam_like(max_accel=np.full(6, np.inf)), np.inf, 0.0)
    sk.RateLimiter(limits)
    with pytest.raises(ValueError, match='brake.offset of joint 0 is not 0 with an infinite brake.accel'):
        sk.RateLimiter(with_brake(limits, np.inf, 0.1))


def test_a_step_with_no_meaning_is_refused():
    limiter = sk.RateLimiter(yam_like())
    q = np.zeros(6)
    with pytest.raises(ValueError, match='dt'):
        limiter.step(q, q, q, -0.01)
    with pytest.raises(ValueError, match='goal'):
        limiter.step(q, q, np.zeros(7), 0.01)
    with pytest.raises(ValueError, match='dq'):
        limiter.step(q, np.full(6, np.nan), q, 0.01)
    with pytest.raises(ValueError, match='dt'):
        limiter.step_bounds(q, q, -0.01)
