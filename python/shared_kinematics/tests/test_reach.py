import math

import numpy as np
import pytest
import shared_kinematics as sk
from conftest import REPO

YAM_URDF = (REPO / 'data' / 'yam.urdf').read_text()
YAM_HOME = np.array([0.0, 1.0, 1.0, 0.0, 0.0, 0.0])
DESK = sk.Box(sides=[sk.Side(name='desk', kind='surface', n=(0, 0, 1), d=0.0)])


def _link(model: sk.ArmModel, name: str) -> int:
    return next(i for i, link in enumerate(model.chain.links) if link.name == name)


@pytest.fixture(scope='module')
def yam() -> sk.ArmModel:
    return sk.load_arm(YAM_URDF, sk.arm_table('yam'), sk.gripper_table('linear_4310'))


@pytest.fixture(scope='module')
def yam_solver(yam) -> sk.ReachSolver:
    return sk.ReachSolver(sk.guard(yam, DESK), _link(yam, 'link6'))


def _joint_box(solver: sk.ReachSolver, q_ref: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The window of q_ref inside the joint range; the window point nearest the range when they do not meet."""
    links = sorted((link for link in solver.guard.model.chain.links if link.joint >= 0), key=lambda link: link.joint)
    window = solver.params.window
    range_lower, range_upper = np.array([link.lower for link in links]), np.array([link.upper for link in links])
    lower = np.maximum(q_ref - window, range_lower)
    upper = np.minimum(q_ref + window, range_upper)
    apart = lower > upper
    nearest = np.where(q_ref > range_upper, q_ref - window, q_ref + window)
    return np.where(apart, nearest, lower), np.where(apart, nearest, upper)


def test_a_nearby_pose_is_reached_and_the_tool_pose_shows_it(fr3, low):
    solver = sk.ReachSolver(sk.guard(fr3), _link(fr3, 'link8'), params=sk.ReachParams(posture=low))
    target = solver.tool_pose(low + np.array([0.05, -0.05, 0.05, 0.05, -0.05, 0.05, 0.05]))
    result = solver.solve(target, low)
    assert result.miss_m < 1e-4
    assert result.miss_rad < math.radians(0.1)
    assert np.linalg.norm(solver.tool_pose(result.q)[:3, 3] - target[:3, 3]) == pytest.approx(result.miss_m, abs=1e-12)


def test_the_six_joint_yam_never_refuses_and_keeps_the_joint_box(yam_solver):
    rng = np.random.default_rng(5)
    for _ in range(200):
        q_ref = YAM_HOME + rng.normal(0, 0.5, 6)
        target = yam_solver.tool_pose(YAM_HOME)
        target[:3, 3] += rng.normal(0, 0.5, 3)
        result = yam_solver.solve(target, q_ref)
        lower, upper = _joint_box(yam_solver, q_ref)
        assert np.all((lower <= result.q) & (result.q <= upper))
        assert np.array_equal(result.start, np.clip(q_ref, lower, upper))
        assert result.miss_m >= 0 and result.miss_rad >= 0


def test_a_target_out_of_reach_reports_its_miss(yam_solver):
    target = yam_solver.tool_pose(YAM_HOME)
    target[:3, 3] += [2.0, 0.0, 0.0]
    result = yam_solver.solve(target, YAM_HOME)
    assert np.linalg.norm(yam_solver.tool_pose(result.q)[:3, 3] - target[:3, 3]) == pytest.approx(result.miss_m)
    assert 1.0 < result.miss_m < 2.0


def test_one_command_that_the_desk_holds_counts_once_and_a_free_one_counts_0(yam_solver):
    count = sk.HoldCount(['desk'])

    def command(down: float) -> sk.ReachResult:
        target = yam_solver.tool_pose(YAM_HOME)
        target[2, 3] -= down
        q = YAM_HOME
        for _ in range(20):
            q = yam_solver.solve(target, q).q
        result = yam_solver.solve(target, q)
        count.start_command()
        count.hold(result)
        count.hold(yam_solver.guard.clip(YAM_HOME, result.q))
        return result

    height = yam_solver.tool_pose(YAM_HOME)[2, 3]
    assert command(0.0).bound_sides == []
    assert (count.sides, count.self_pairs) == ({'desk': 0}, 0)
    held = command(height + 0.1)
    assert held.bound_sides == ['desk'] and not held.self_bound and held.miss_m > 0.05
    assert (count.sides, count.self_pairs) == ({'desk': 1}, 0)


def test_an_open_2f85_reaches_a_target_at_the_desk_that_holds_it_at_every_opening(fr3, low):
    solver = sk.ReachSolver(sk.guard(fr3, DESK), _link(fr3, 'link8'))
    target = solver.tool_pose(low)

    def settled(**opening) -> sk.ReachResult:
        q = low
        for _ in range(40):
            q = solver.solve(target, q, **opening).q
        return solver.solve(target, q, **opening)

    fingers = [row for row in solver.guard.distances(low, opening=1.0).planes if row.body.endswith('_finger')]
    # At the target, the fingertips of the open gripper are at the edge of the push band
    target[2, 3] -= min(row.distance - row.floor for row in fingers) - solver.params.plane_push_band
    free = settled(opening=1.0)
    assert free.miss_m < 1e-4 and free.bound_sides == []
    for longer in ({}, {'opening': sk.Opening()}, {'opening': 0.0}):
        held = settled(**longer)
        assert held.miss_m > 0.01 and held.bound_sides == ['desk']


def test_a_driver_holds_a_command_at_a_side_that_it_names():
    count = sk.HoldCount(['desk', 'front'])
    for _ in range(2):
        count.start_command()
        count.hold_at('desk')
        count.hold_at('desk')
    assert count.sides == {'desk': 2, 'front': 0}
    with pytest.raises(ValueError, match="no side 'left'"):
        count.hold_at('left')


def test_the_params_keep_their_values(yam):
    params = sk.ReachParams(window=0.3, max_iterations=8, rotation_weight=0.5)
    solver = sk.ReachSolver(sk.guard(yam), _link(yam, 'link6'), params=params)
    assert (solver.params.window, solver.params.max_iterations, solver.params.rotation_weight) == (0.3, 8, 0.5)
    assert sk.ReachParams().window == 0.5 and sk.ReachParams().max_iterations == 60
    assert np.array_equal(solver.tool, np.eye(4))


@pytest.mark.parametrize(
    'bad',
    [
        lambda s, t, q: s.solve(t, q[:5]),
        lambda s, t, q: s.solve(t, np.full(6, np.nan)),
        lambda s, t, q: s.solve(np.full((4, 4), np.nan), q),
        lambda s, t, q: s.solve(2 * t, q),
        lambda s, t, q: s.solve(t, q, opening=-0.1),
    ],
)
def test_a_solve_input_with_no_meaning_is_refused(yam_solver, bad):
    with pytest.raises(ValueError):
        bad(yam_solver, yam_solver.tool_pose(YAM_HOME), YAM_HOME)


def test_a_posture_of_the_wrong_size_is_refused(yam):
    with pytest.raises(ValueError):
        sk.ReachSolver(sk.guard(yam), _link(yam, 'link6'), params=sk.ReachParams(posture=np.zeros(7)))
