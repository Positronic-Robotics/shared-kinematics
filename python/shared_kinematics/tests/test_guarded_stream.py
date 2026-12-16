import numpy as np
import pytest
import shared_kinematics as sk

TICK = 0.01


def limits(fr3: sk.ArmModel) -> sk.RateLimits:
    joints = sorted((link for link in fr3.chain.links if link.joint >= 0), key=lambda link: link.joint)
    caps = np.ones(len(joints))
    lower, upper = np.array([j.lower for j in joints]), np.array([j.upper for j in joints])
    return sk.RateLimits(max_speed=np.pi * caps, max_accel=12 * caps, lower=lower, upper=upper, max_dt=TICK)


def boxed(fr3: sk.ArmModel) -> sk.GuardedStream:
    """The grip point at ``low`` is 5 cm above the desk."""
    desk = sk.Box(sides=[sk.Side(name='desk', kind='surface', n=(0, 0, 1), d=-0.09)])
    return sk.GuardedStream(sk.JointStream(limits(fr3), rest_after=0.04), sk.guard(fr3, desk))


def below_the_desk(low: np.ndarray) -> np.ndarray:
    return low + np.array([0.0, 0.35, 0.0, 0.25, 0.0, 0.0, 0.0])


def test_report_sends_the_stream_steps_and_enforce_stops_short(fr3, low):
    report, enforce, plain = boxed(fr3), boxed(fr3), sk.JointStream(limits(fr3), rest_after=0.04)
    for s in (report, enforce, plain):
        s.reset(low, now=0.0)
    goal = below_the_desk(low)
    ticks = []
    for i in range(1, 301):
        reported = report.tick(goal, report.sent, now=i * TICK, use=sk.GuardUse.REPORT)
        np.testing.assert_array_equal(reported.step.q, plain.step(goal, now=i * TICK).q)
        ticks.append(enforce.tick(goal, enforce.sent, now=i * TICK))
    np.testing.assert_array_equal(plain.sent, goal)
    assert ticks[-1].goal_cut and any(t.step_cut for t in ticks)
    assert np.linalg.norm(enforce.sent - goal) > 0.05


def test_a_tick_names_its_goal_and_the_side_that_cuts_its_step(fr3, low):
    stream = boxed(fr3)
    stream.reset(low, now=0.0)
    goal = below_the_desk(low)
    cuts = 0
    for i in range(1, 201):
        tick = stream.tick(goal, stream.sent, now=i * TICK)
        np.testing.assert_array_equal(tick.goal, tick.goal_clip.q if tick.goal_cut else goal)
        if tick.step_cut:
            cuts += 1
            assert tick.step_scale.slowest == 'desk' or 'desk' in tick.step_clip.bound_sides
    assert cuts > 0


def test_a_tick_before_a_reset_is_refused(fr3, low):
    with pytest.raises(RuntimeError, match='reset'):
        boxed(fr3).tick(low, low, now=1.0)
