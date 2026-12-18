import math

import numpy as np
import pytest
import shared_kinematics as sk


class FakeArm:
    """Reads the top speeds in turn, then the last; its clock moves only by the sleeps and the reads."""

    def __init__(self, tops: list[float], read_time: float = 0.0):
        self.tops = tops
        self.read_time = read_time
        self.t = 0.0
        self.reads = 0
        self.sleeps: list[float] = []

    def read(self) -> list[float]:
        top = self.tops[min(self.reads, len(self.tops) - 1)]
        self.reads += 1
        self.t += self.read_time
        return [0.0, -top, 0.5 * top if math.isfinite(top) else 0.0]

    def sleep(self, s: float) -> None:
        self.sleeps.append(s)
        self.t += s

    def wait(self, rule: sk.RestRule) -> sk.RestWait:
        return sk.wait_for_rest(rule, read=self.read, now=lambda: self.t, sleep=self.sleep)


def test_a_run_of_slow_readings_ends_the_wait_at_rest():
    arm = FakeArm([0.01, 0.03, 0.01, 0.01, 0.01, 0.01])
    out = arm.wait(sk.RestRule(max_speed=0.02, readings=3, period=0.01, timeout=2.0))
    assert out.at_rest
    assert (out.readings, out.slow, out.longest_run) == (5, 4, 3)
    assert (out.last, out.lowest, out.highest) == (0.01, 0.01, 0.03)
    assert arm.sleeps == [0.01] * 4


def test_an_arm_that_moves_until_the_timeout_is_not_at_rest():
    arm = FakeArm([0.03], read_time=0.05)
    out = arm.wait(sk.RestRule(max_speed=0.02, readings=3, period=0.01, timeout=2.0))
    assert not out.at_rest
    assert (out.readings, out.slow, out.longest_run) == (34, 0, 0)
    assert out.last == pytest.approx(0.03)


def test_the_wait_reads_numpy_speeds_and_judges_a_nan_as_moving():
    speeds = iter([np.array([0.001, np.nan]), np.array([0.001, 0.002])])
    out = sk.wait_for_rest(
        sk.RestRule(max_speed=0.005, readings=1, period=0.0, timeout=1.0),
        read=lambda: next(speeds),
        now=lambda: 0.0,
        sleep=lambda s: None,
    )
    assert out.at_rest and out.readings == 2 and out.slow == 1


def test_an_exception_of_a_read_leaves_the_wait():
    def read():
        raise TimeoutError('lost read')

    with pytest.raises(TimeoutError, match='lost read'):
        sk.wait_for_rest(
            sk.RestRule(max_speed=0.005, readings=20, period=0.001, timeout=1.0),
            read=read,
            now=lambda: 0.0,
            sleep=lambda s: None,
        )


@pytest.mark.parametrize(
    'field, rule',
    [
        ('max_speed', {'max_speed': 0.0, 'readings': 20, 'period': 0.001, 'timeout': 1.0}),
        ('readings', {'max_speed': 0.005, 'readings': 0, 'period': 0.001, 'timeout': 1.0}),
        ('period', {'max_speed': 0.005, 'readings': 20, 'period': -0.001, 'timeout': 1.0}),
        ('timeout', {'max_speed': 0.005, 'readings': 20, 'period': 0.001, 'timeout': math.inf}),
    ],
)
def test_a_rule_with_no_meaning_is_refused(field, rule):
    with pytest.raises(ValueError, match=f'RestRule.{field}'):
        sk.RestRule(**rule)


def test_a_reading_with_no_joint_speeds_is_refused():
    with pytest.raises(ValueError, match='no joint speeds'):
        sk.wait_for_rest(
            sk.RestRule(max_speed=0.005, readings=1, period=0.0, timeout=1.0),
            read=lambda: [],
            now=lambda: 0.0,
            sleep=lambda s: None,
        )
