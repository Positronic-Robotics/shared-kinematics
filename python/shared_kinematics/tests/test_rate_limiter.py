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


def test_the_binding_gives_the_result_of_the_cpp_core_on_each_recorded_case():
    cases = [read_case(line) for line in CASES.read_text().splitlines()]
    assert len(cases) >= 80
    for c in cases:
        out = sk.RateLimiter(c.limits).step(c.q, c.dq, c.goal, c.dt)
        np.testing.assert_allclose(out.q, c.out_q, rtol=0, atol=1e-12, err_msg=c.label)
        np.testing.assert_allclose(out.dq, c.out_dq, rtol=0, atol=1e-9, err_msg=c.label)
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


def test_a_late_tick_moves_as_far_as_one_tick():
    limiter = sk.RateLimiter(yam_like())
    q, dq, goal = np.full(6, 0.2), np.full(6, 0.8), np.full(6, 1.4)
    on_time, late = limiter.step(q, dq, goal, 0.01), limiter.step(q, dq, goal, 0.2)
    assert np.array_equal(on_time.q, late.q) and np.array_equal(on_time.dq, late.dq)


@pytest.mark.parametrize(
    'change',
    [
        {'max_speed': np.zeros(6)},
        {'max_accel': np.full(6, np.inf)},
        {'max_dt': 0.0},
        {'upper': np.zeros(5)},
        {'lower': np.full(6, 4.0)},
    ],
)
def test_limits_with_no_meaning_are_refused(change):
    with pytest.raises(ValueError):
        sk.RateLimiter(yam_like(**change))


def test_a_step_with_no_meaning_is_refused():
    limiter = sk.RateLimiter(yam_like())
    q = np.zeros(6)
    with pytest.raises(ValueError, match='dt'):
        limiter.step(q, q, q, 0.0)
    with pytest.raises(ValueError, match='goal'):
        limiter.step(q, q, np.zeros(7), 0.01)
    with pytest.raises(ValueError, match='dq'):
        limiter.step(q, np.full(6, np.nan), q, 0.01)
