import numpy as np
import pytest
import shared_kinematics as sk

TICK = 0.01


def limits(fr3: sk.ArmModel) -> sk.RateLimits:
    joints = sorted((link for link in fr3.chain.links if link.joint >= 0), key=lambda link: link.joint)
    caps = np.ones(len(joints))
    lower, upper = np.array([j.lower for j in joints]), np.array([j.upper for j in joints])
    return sk.RateLimits(max_speed=np.pi * caps, max_accel=12 * caps, lower=lower, upper=upper, max_dt=TICK)


def boxed(fr3: sk.ArmModel, obstacles: sk.StreamObstacles | None = None) -> sk.GuardedStream:
    """The grip point at ``low`` is 5 cm above the desk."""
    desk = sk.Box(sides=[sk.Side(name='desk', kind='surface', n=(0, 0, 1), d=-0.09)])
    return sk.GuardedStream(sk.JointStream(limits(fr3), rest_after=0.04), sk.guard(fr3, desk), obstacles)


def below_the_desk(low: np.ndarray) -> np.ndarray:
    return low + np.array([0.0, 0.35, 0.0, 0.25, 0.0, 0.0, 0.0])


def past_the_wall(low: np.ndarray) -> np.ndarray:
    """Joint 1 turned 0.5 rad to the left: the flange 7.5 cm into the clearance of the wall."""
    return low + np.array([0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])


def wall_check(fr3: sk.ArmModel) -> sk.ObstacleCheck:
    """Three points of the flange, out to the pad point, and a wall 8 cm to the left of the flange at ``low``."""
    flange = next(i for i, link in enumerate(fr3.chain.links) if link.name == 'link8')
    points = sk.LinkPoints(
        flange, np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.08], [0.0, 0.0, 0.155]]), np.full(3, 0.03), 0.01
    )
    wall = sk.Obstacle(np.array([0.3, 0.12, 0.0]), np.array([0.9, 0.3, 0.6]))
    return sk.ObstacleCheck(fr3.chain, [points], [wall], params=sk.ObstacleCheckParams(reach=1.3))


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


def test_the_obstacle_stage_keeps_the_flange_out_of_a_wall(fr3, low):
    wall = wall_check(fr3)
    plain, kept = boxed(fr3), boxed(fr3, sk.StreamObstacles(wall_check(fr3), approach_rate=2.0))
    for s in (plain, kept):
        s.reset(low, now=0.0)
    goal = past_the_wall(low)
    plain_least = wall.least_gap(low)
    cuts = 0
    for i in range(1, 201):
        plain_least = min(plain_least, wall.least_gap(plain.tick(goal, plain.sent, now=i * TICK).step.q))
        sent = kept.sent
        tick = kept.tick(goal, sent, now=i * TICK)
        assert wall.least_gap(tick.step.q) >= min(wall.least_gap(sent), 0.0) - 1e-9, f'tick {i} goes into the wall'
        assert np.max(np.abs(tick.step.q - sent)) <= np.pi * tick.step.dt + 1e-12, f'tick {i} passes the speed cap'
        cuts += tick.obstacle_cut
    assert plain_least < -0.05
    assert cuts > 0


def test_a_stream_refuses_an_approach_rate_of_0(fr3):
    with pytest.raises(ValueError, match='approach_rate'):
        boxed(fr3, sk.StreamObstacles(wall_check(fr3), approach_rate=0.0))


def test_commit_moves_the_state_that_the_next_step_bounds_start_from(fr3, low):
    stream = boxed(fr3)
    stream.reset(low, now=0.0)
    before = stream.sent
    tick = stream.tick(past_the_wall(low), before, now=TICK)
    cut = before + 0.5 * (tick.step.q - before)
    stream.commit(cut)
    np.testing.assert_array_equal(stream.sent, cut)
    np.testing.assert_allclose(stream.speeds, (cut - before) / TICK, rtol=0, atol=1e-12)
    bounds = stream.step_bounds(now=2 * TICK)
    want = sk.RateLimiter(limits(fr3)).step_bounds(cut, stream.speeds, 2 * TICK - TICK)
    np.testing.assert_array_equal(bounds.least, want.least)
    np.testing.assert_array_equal(bounds.most, want.most)


def test_a_reset_with_speeds_sets_the_speeds_that_the_next_step_bounds_start_from(fr3, low):
    stream = boxed(fr3)
    speeds = np.full(low.size, 0.3)
    stream.reset(low, now=0.0, speeds=speeds)
    np.testing.assert_array_equal(stream.speeds, speeds)
    bounds = stream.step_bounds(now=TICK)
    want = sk.RateLimiter(limits(fr3)).step_bounds(low, speeds, TICK)
    np.testing.assert_array_equal(bounds.least, want.least)
    np.testing.assert_array_equal(bounds.most, want.most)


def test_with_no_guard_a_tick_is_the_stream_step(fr3, low):
    bare = sk.GuardedStream(sk.JointStream(limits(fr3), rest_after=0.04), None)
    plain = sk.JointStream(limits(fr3), rest_after=0.04)
    assert bare.guard is None
    bare.reset(low, now=0.0)
    plain.reset(low, now=0.0)
    goal = below_the_desk(low)
    for i in range(1, 30):
        tick = bare.tick(goal, bare.sent, now=i * TICK)
        np.testing.assert_array_equal(tick.step.q, plain.step(goal, now=i * TICK).q)
        assert not (tick.goal_cut or tick.step_cut or tick.obstacle_cut)
    pole = [sk.WorldCapsule(np.array([1.0, 0.0, 0.0]), np.array([1.0, 0.0, 1.0]), 0.05)]
    with pytest.raises(ValueError, match='guard'):
        bare.tick(goal, bare.sent, now=1.0, others=[pole])


def test_a_stream_needs_its_guard_argument(fr3):
    with pytest.raises(TypeError):
        sk.GuardedStream(sk.JointStream(limits(fr3), rest_after=0.04))
