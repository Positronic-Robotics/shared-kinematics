import threading

import numpy as np
import pytest
import shared_kinematics as sk
from conftest import REPO

YAM_URDF = (REPO / 'data' / 'yam.urdf').read_text()
DT = 0.01
SPEED_RAD_S = np.pi
ACCEL_RAD_S2 = 12.57
ROUNDING = 1e-9
# The joints that put the grip down at (0.35, -0.15, 0.12) m, and at (0.35, 0.15, 0.12) m in the same posture
HELD = np.array([
    -0.49911233084826034,
    2.074396708728286,
    1.9238342837160192,
    -1.4202371268248104,
    3.8514372721443659e-07,
    1.0716899932988386,
])
BACK = np.array([
    0.30242085159346305,
    1.9368984112437477,
    1.7256422584215485,
    -1.3595436804734147,
    -2.7976685190779484e-06,
    1.8732233293215024,
])


def _params(**kwargs) -> sk.TrackParams:
    return sk.TrackParams(max_speed=np.full(6, SPEED_RAD_S), max_accel=np.full(6, ACCEL_RAD_S2), max_dt=DT, **kwargs)


def _run(tracker: sk.Tracker, start: np.ndarray, stream, lag: float = 1.0) -> list[sk.TrackStep]:
    """Each target for its count of ticks. The arm closes `lag` of the gap to the joints sent in each tick."""
    q = start.copy()
    tracker.reset(q)
    steps = []
    for target, ticks in stream:
        for _ in range(ticks):
            step = tracker.step(target, q, DT)
            steps.append(step)
            q = q + lag * (step.q - q)
    return steps


def _check_caps(steps: list[sk.TrackStep]) -> None:
    speeds = np.array([s.dq for s in steps])
    assert np.abs(speeds).max() <= SPEED_RAD_S * (1 + ROUNDING)
    assert np.abs(np.diff(speeds, axis=0)).max() <= ACCEL_RAD_S2 * DT * (1 + ROUNDING)


@pytest.fixture(scope='module')
def yam() -> sk.ArmModel:
    return sk.load_arm(YAM_URDF, sk.arm_table('yam'), sk.gripper_table('linear_4310'))


@pytest.fixture(scope='module')
def right_arm() -> sk.Guard:
    """The right arm of a two-arm desk: the mid plane at its left is a virtual side, the desk top a surface. The mid
    plane is 3 mm right of the middle, where the left finger hull meets it at TOUCHING."""
    mount = np.eye(4)
    mount[:3, 3] = (0.30, -0.305, 0.3125)
    model = sk.load_arm(
        YAM_URDF, sk.arm_table('yam'), sk.gripper_table('linear_4310'), base_pose=mount, gripper_self_pairs=True
    )
    box = sk.Box(
        sides=[
            sk.Side(name='left', kind='virtual', n=(0, -1, 0), d=-0.003),
            sk.Side(name='desk', kind='surface', n=(0, 0, 1), d=-0.30),
        ],
        pad_margin=0.005,
        margin=0.010,
    )
    return sk.guard(model, box)


def _tracker(guard: sk.Guard, params: sk.TrackParams) -> sk.Tracker:
    return sk.Tracker(guard, guard.model.chain.find('link6'), params=params)


@pytest.mark.parametrize('lag', [1.0, 0.3])
def test_on_follow_a_joint_target_past_the_range_is_a_miss_and_the_move_to_it_ramps(yam, lag):
    joints = sorted((link for link in yam.chain.links if link.joint >= 0), key=lambda link: link.joint)
    lower = np.array([link.lower for link in joints])
    far = HELD.copy()
    far[0] = lower[0] - 0.3
    tracker = _tracker(sk.guard(yam), _params(on_miss=sk.OnMiss.FOLLOW))
    steps = _run(
        tracker, HELD, [(sk.JointTarget(HELD), 50), (sk.JointTarget(far), 300), (sk.JointTarget(BACK), 300)], lag
    )
    _check_caps(steps)
    at_far = steps[349]
    assert {sk.Hold.JOINT_LIMIT, sk.Hold.REACH} <= set(at_far.held)
    assert at_far.miss_m > 0.05
    assert at_far.q[0] == pytest.approx(lower[0], abs=ROUNDING)
    assert min(s.q[0] for s in steps) >= lower[0] - ROUNDING
    np.testing.assert_allclose(steps[-1].q, BACK, atol=ROUNDING)
    assert steps[-1].held == []


def test_on_follow_a_pose_target_out_of_reach_is_followed_to_the_edge_and_back_in_the_same_posture(yam):
    tracker = _tracker(sk.guard(yam), _params(on_miss=sk.OnMiss.FOLLOW))
    held, back = (sk.PoseTarget(tracker.solver.tool_pose(q)) for q in (HELD, BACK))
    far_pose = held.pose.copy()
    far_pose[:3, 3] += (0.6, 0.15, 0.03)
    steps = _run(tracker, HELD, [(held, 50), (sk.PoseTarget(far_pose), 300), (back, 300)])
    _check_caps(steps)
    assert sk.Hold.REACH in steps[349].held and steps[349].miss_m > 0.1
    assert steps[-1].miss_m < 1e-6
    np.testing.assert_allclose(steps[-1].q, BACK, atol=1e-6)


@pytest.mark.parametrize('lag', [1.0, 0.3])
def test_on_hold_a_pose_target_out_of_reach_holds_the_arm_and_the_return_ramps(yam, lag):
    tracker = _tracker(sk.guard(yam), _params())
    held, back = (sk.PoseTarget(tracker.solver.tool_pose(q)) for q in (HELD, BACK))
    far_pose = held.pose.copy()
    far_pose[:3, 3] += (0.6, 0.15, 0.03)
    steps = _run(tracker, HELD, [(held, 50), (sk.PoseTarget(far_pose), 300), (back, 300)], lag)
    _check_caps(steps)
    for step in steps[50:350]:
        np.testing.assert_allclose(step.q, HELD, atol=ROUNDING)
        assert sk.Hold.REACH in step.held and step.miss_m == pytest.approx(np.linalg.norm((0.6, 0.15, 0.03)))
    np.testing.assert_allclose(steps[-1].q, BACK, atol=1e-6)
    assert steps[-1].held == []


# Positronic-Robotics/internal#4194: the right arm, pushed by joint 1 against the side toward the other arm, returns
# to a free target whose straight joint path dips into that side. With no slide, each tick stops at the side.
TOUCHING = np.array([
    1.0946644101881327,
    1.3385502266979687,
    2.2986310103127208,
    -1.0466815685984145,
    -0.30458032984798095,
    0.4746266874340911,
])
FREE = np.array([
    0.27354461511435896,
    1.2257362555598483,
    1.578056399758048,
    -1.64297,
    -0.1071811030958641,
    1.012683221243111,
])


def _least_room(guard: sk.Guard, q: np.ndarray, side: str) -> float:
    return min(row.distance - row.floor for row in guard.distances(q).planes if row.side == side)


@pytest.mark.parametrize('slide', [False, True], ids=['no_slide', 'slide'])
def test_an_arm_at_the_side_toward_the_other_arm_returns_and_does_not_crawl(right_arm, slide):
    assert _least_room(right_arm, TOUCHING, 'left') < 0.002
    assert 'left' in right_arm.clip(TOUCHING, FREE).bound_sides
    tracker = _tracker(right_arm, _params() if slide else _params(slide_band=0.0))
    steps = _run(tracker, TOUCHING, [(sk.JointTarget(FREE), 300)], lag=0.3)
    tolerance = right_arm.params.path_tolerance
    assert all(_least_room(right_arm, s.q, side) > -tolerance for s in steps for side in ('left', 'desk'))
    left = np.abs(steps[-1].q - FREE).max()
    if slide:
        assert left < ROUNDING
    else:
        assert left > 0.5, 'with no slide the arm does not crawl: the test does not hold the case'


def test_another_body_holds_the_arm_and_is_named(yam):
    tracker = _tracker(sk.guard(yam), _params())
    start = tracker.solver.tool_pose(HELD)
    target = start.copy()
    target[1, 3] += 0.3
    tip = start[:3, 3]
    pole = [sk.WorldCapsule(tip + (0.0, 0.15, -1.0), tip + (0.0, 0.15, 1.0), 0.02)]
    tracker.reset(HELD)
    q = HELD.copy()
    named = []
    for _ in range(100):
        step = tracker.step(sk.PoseTarget(target), q, DT, [pole])
        q = step.q
        named.extend(step.others)
        assert sk.guard(yam).distances(q, [pole]).others[0].clearance > 0
    assert named and set(named) == {0}


def test_the_tracker_keeps_its_params_and_the_joints_sent(yam):
    params = _params(standoff=0.3)
    assert (params.standoff, params.slide_band, params.reach_tolerance) == (0.3, 0.02, 0.001)
    assert (params.reach.max_iterations, params.reach.rotation_weight) == (8, 0.1)
    assert params.on_miss == sk.OnMiss.HOLD
    tracker = _tracker(sk.guard(yam), params)
    assert tracker.sent is None and tracker.params.standoff == 0.3
    tracker.reset(HELD)
    np.testing.assert_array_equal(tracker.sent, HELD)
    np.testing.assert_array_equal(sk.PoseTarget(np.eye(4)).pose, np.eye(4))


def test_two_threads_step_one_tracker_in_turn(yam):
    tracker = _tracker(sk.guard(yam), _params())
    tracker.reset(HELD)
    target = sk.JointTarget(BACK)
    results = []

    def stream():
        for _ in range(200):
            results.append(tracker.step(target, HELD, DT).q)

    threads = [threading.Thread(target=stream) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(results) == 800 and np.isfinite(np.array(results)).all()
    assert np.abs(tracker.sent - HELD).max() <= tracker.params.standoff + ROUNDING


@pytest.mark.parametrize(
    'bad',
    [
        lambda t: t.step(sk.JointTarget(HELD[:5]), HELD, DT),
        lambda t: t.step(sk.JointTarget(HELD), HELD[:5], DT),
        lambda t: t.step(sk.JointTarget(HELD), HELD, 0.0),
        lambda t: t.step(sk.JointTarget(HELD), np.full(6, np.nan), DT),
        lambda t: t.reset(np.full(6, np.inf)),
        lambda t: sk.PoseTarget(2 * np.eye(4)),
        lambda t: sk.Tracker(t.guard, 99, params=t.params),
        lambda t: sk.Tracker(t.guard, 1, params=sk.TrackParams(max_speed=np.ones(7), max_accel=np.ones(6), max_dt=DT)),
    ],
)
def test_an_input_with_no_meaning_is_refused(yam, bad):
    with pytest.raises(ValueError):
        bad(_tracker(sk.guard(yam), _params()))
