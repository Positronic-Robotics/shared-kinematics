import math

import pytest
import shared_kinematics as sk

AT = 100.0
OLD = AT + sk.GripperReport.FRESH_S


def _ends(opening: sk.Opening) -> tuple[float, float]:
    return opening.start, opening.end


def test_a_fresh_report_gives_the_measured_opening_and_the_move_to_the_commanded_one():
    report = sk.GripperReport(measured=0.8, commanded=0.1, at=AT)
    assert _ends(report.measured(now=OLD - 1e-6)) == (0.8, 0.8)
    assert _ends(report.to_commanded(now=OLD - 1e-6)) == (0.8, 0.1)


@pytest.mark.parametrize(('report', 'now'), [(sk.GripperReport(), AT), (sk.GripperReport(0.8, 0.1, AT), OLD)])
def test_no_report_and_an_old_report_give_every_opening(report: sk.GripperReport, now: float):
    assert _ends(report.measured(now)) == _ends(report.to_commanded(now)) == (0.0, 1.0)


@pytest.mark.parametrize('bad', [(-0.01, 0.5, AT), (0.5, 1.01, AT), (math.nan, 0.5, AT), (0.5, 0.5, math.inf)])
def test_an_opening_outside_0_to_1_and_a_time_that_is_not_finite_are_refused(bad: tuple[float, float, float]):
    with pytest.raises(ValueError, match='opening|time'):
        sk.GripperReport(*bad)
