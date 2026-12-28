import os
from pathlib import Path

import numpy as np
import pytest
import shared_kinematics as sk
from conftest import FR3_URDF

LOWER = np.array([-2.7437, -1.7837, -2.9007, -3.0421, -2.8065, 0.5445, -3.0159])
UPPER = np.array([2.7437, 1.7837, 2.9007, -0.1518, 2.8065, 4.5169, 3.0159])


def desk_and_walls(z: float = 0.05, **kwargs) -> sk.Box:
    return sk.Box(
        sides=[
            sk.Side(name='desk', kind='surface', n=(0, 0, 1), d=-z),
            sk.Side(name='front', kind='surface', n=(-1, 0, 0), d=0.9),
            sk.Side(name='back', kind='virtual', n=(1, 0, 0), d=0.35),
        ],
        **kwargs,
    )


def test_with_no_box_the_guard_changes_nothing_but_the_self_pairs(fr3):
    rng = np.random.default_rng(1)
    for box in (None, sk.Box(sides=[])):
        guard = sk.guard(fr3, box)
        assert guard.planes == []
        for _ in range(50):
            q = rng.uniform(LOWER, UPPER)
            dq = rng.normal(0, 0.001, 7)
            scale = guard.speed_scale(q, dq, 0.001)
            assert scale.s == 1.0 and scale.slowest is None
            assert guard.distances(q).planes == []
            result = guard.clip(q, q + 10 * dq)
            assert result.bound_sides == [] and result.others_bound == [] and not result.slid
            assert result.bound == (result.self_bound or bool(result.joint_limit))


def test_the_desk_rule_lets_pads_below_a_surface_desk_and_keeps_rigid_parts_at_the_margin():
    planes = {p.name: p for p in desk_and_walls(finger_bend_travel=0.008, margin=0.004).planes()}
    assert planes['desk'].pad_allowance == 0.008
    assert planes['front'].pad_allowance == 0.0 and planes['back'].pad_allowance == 0.0
    assert {p.rigid_allowance for p in planes.values()} == {-0.004}
    assert planes['back'].kind == sk.SideKind.VIRTUAL
    virtual_desk = sk.Box(sides=[sk.Side(name='desk', kind='virtual', n=(0, 0, 1), d=0.0)], finger_bend_travel=0.01)
    assert virtual_desk.planes()[0].pad_allowance == 0.0


def test_a_pad_margin_keeps_the_pads_off_each_side_and_less_far_below_a_surface_desk():
    planes = {p.name: p for p in desk_and_walls(finger_bend_travel=0.008, margin=0.004, pad_margin=0.003).planes()}
    assert planes['desk'].pad_allowance == pytest.approx(0.005)
    assert planes['front'].pad_allowance == -0.003 and planes['back'].pad_allowance == -0.003
    assert {p.rigid_allowance for p in planes.values()} == {-0.004}


def test_a_target_through_the_desk_stops_the_pads_at_the_pad_margin(fr3, low):
    pad_bodies = {b.capsule.name for b in fr3.bodies if b.role == sk.Role.PAD}
    target = low.copy()
    target[1] += 0.35  # the shoulder forward: the hand goes down and out
    for pad_margin in (0.0, 0.02):
        guard = sk.guard(fr3, desk_and_walls(z=0.05, pad_margin=pad_margin))
        result = guard.clip(low, target)
        assert result.bound_sides == ['desk']
        pads = [r.distance for r in guard.distances(result.q).planes if r.side == 'desk' and r.body in pad_bodies]
        assert min(pads) == pytest.approx(pad_margin, abs=0.001)


def test_the_guard_takes_the_touch_speed_of_the_box_and_keeps_the_other_params(fr3):
    params = sk.GuardParams(approach_gain=3.0, other_clearance=0.07, joint_limit_margin=0.01)
    guard = sk.guard(fr3, desk_and_walls(touch_speed=0.02), params)
    names = [name for name in dir(params) if not name.startswith('_')]
    assert guard.params.touch_speed == 0.02
    assert {n: getattr(guard.params, n) for n in names if n != 'touch_speed'} == {
        n: getattr(params, n) for n in names if n != 'touch_speed'
    }
    assert sk.guard(fr3, desk_and_walls()).params.touch_speed == sk.GuardParams().touch_speed


def test_a_pad_meets_the_desk_at_the_touch_speed_of_the_box(fr3, low):
    pads = {b.capsule.name for b in fr3.bodies if b.role == sk.Role.PAD}
    at_zero = sk.guard(fr3, desk_and_walls(z=0.0)).distances(low).planes
    top = min(r.distance for r in at_zero if r.side == 'desk' and r.body in pads)  # a pad meets this desk top
    down = np.zeros(7)
    down[3] = -0.03  # the hand goes down
    scales = {
        v: sk.guard(fr3, desk_and_walls(z=top, finger_bend_travel=0.03, touch_speed=v)).speed_scale(low, down, 0.01)
        for v in (0.01, 0.02)
    }
    assert all(scale.slowest == 'desk' for scale in scales.values())
    assert scales[0.01].s < 1.0
    assert scales[0.01].s == pytest.approx(0.5 * scales[0.02].s, rel=1e-6)


def test_the_2f85_fingers_bend_the_whole_travel_into_a_surface_desk_and_the_housing_keeps_the_margin(fr3, low):
    pads = {b.capsule.name for b in fr3.bodies if b.role == sk.Role.PAD}
    box = desk_and_walls(z=0.05, finger_bend_travel=0.03)
    guard = sk.guard(fr3, box)
    target = low.copy()
    target[1] += 0.35  # the shoulder forward: the hand goes down and out
    result = guard.clip(low, target)
    desk = [r for r in guard.distances(result.q).planes if r.side == 'desk']
    assert min(r.distance for r in desk if r.body in pads) == pytest.approx(-0.03, abs=0.001)
    rigid = [r for r in desk if r.body not in pads]
    assert rigid and all(r.floor == pytest.approx(box.margin) for r in rigid)
    assert min(r.distance for r in rigid) >= box.margin - sk.GuardParams().path_tolerance


def test_a_box_refuses_a_negative_travel_or_margin():
    with pytest.raises(ValueError):
        sk.Box(sides=[], finger_bend_travel=-0.001)
    with pytest.raises(ValueError):
        sk.Box(sides=[], margin=-0.001)
    with pytest.raises(ValueError):
        sk.Box(sides=[], pad_margin=-0.001)
    for field in ('touch_speed', 'press_cap'):
        with pytest.raises(ValueError):
            sk.Box(sides=[], **{field: 0.0})


def test_the_planes_stay_in_the_rig_frame_and_each_arm_reads_them_through_its_base_pose(fr3, low):
    raised = np.eye(4)
    raised[2, 3] = 0.1
    lifted = sk.load_arm(FR3_URDF, sk.arm_table('fr3'), sk.gripper_table('robotiq_2f85', hulls=True), base_pose=raised)
    box = desk_and_walls(z=0.0)
    at_origin = {r.body: r.distance for r in sk.guard(fr3, box).distances(low).planes if r.side == 'desk'}
    at_lift = {r.body: r.distance for r in sk.guard(lifted, box).distances(low).planes if r.side == 'desk'}
    for body, distance in at_origin.items():
        assert at_lift[body] == pytest.approx(distance + 0.1, abs=1e-12)


def test_the_deepest_part_per_side_is_the_one_nearest_its_floor(fr3, low):
    distances = sk.guard(fr3, desk_and_walls()).distances(low)
    deepest = sk.deepest_per_side(distances)
    assert set(deepest) == {'desk', 'front', 'back'}
    for side, row in deepest.items():
        assert row.distance - row.floor == min(r.distance - r.floor for r in distances.planes if r.side == side)


def test_a_target_through_the_desk_stops_at_the_desk_and_ends_bounded(fr3, low):
    guard = sk.guard(fr3, desk_and_walls(z=0.05, finger_bend_travel=0.005))
    target = low.copy()
    target[1] += 0.35  # the shoulder forward: the hand goes down and out
    result = guard.clip(low, target)
    assert result.bound and 'desk' in result.bound_sides
    for s in np.linspace(0, 1, 400):
        q = low + s * (result.q - low)
        for row in guard.distances(q).planes:
            assert row.distance >= row.floor - 0.001


def test_two_arms_keep_their_clearance_across_the_other_arms_committed_move(fr3, low):
    facing = np.eye(4)
    facing[:3, :3] = np.diag([-1.0, -1.0, 1.0])
    facing[0, 3] = 1.4
    a, b = (
        sk.guard(fr3),
        sk.guard(
            sk.load_arm(FR3_URDF, sk.arm_table('fr3'), sk.gripper_table('robotiq_2f85', hulls=True), base_pose=facing)
        ),
    )
    reach = low.copy()
    reach[1] += 0.5
    reach[3] += 0.6
    b_move = b.swept_capsules(low, low + 0.3 * (reach - low))
    result = a.clip(low, reach, [b_move])
    assert result.others_bound == [0]
    for s in np.linspace(0, 1, 100):
        for k in np.linspace(0, 0.3, 16):
            other = b.capsules_at(low + k * (reach - low))
            least = min(r.clearance for r in a.distances(low + s * (result.q - low), [other]).others)
            assert least >= a.params.other_clearance - 0.001


def fields(result) -> dict[str, object]:
    return {name: getattr(result, name) for name in dir(result) if not name.startswith('_')}


def test_another_body_as_rows_gives_the_bits_of_its_capsules(fr3, low):
    guard = sk.guard(fr3)
    base = np.eye(4)
    base[0, 3] = 0.5
    other = sk.guard(sk.load_arm(FR3_URDF, sk.arm_table('fr3'), base_pose=base))
    rng = np.random.default_rng(5)
    bound = 0
    for _ in range(200):
        q, q_other = rng.uniform(low - 0.8, low + 0.8), rng.uniform(low - 0.8, low + 0.8)
        q_to = q + rng.uniform(-0.2, 0.2, 7)
        capsules, rows = other.capsules_at(q_other), other.capsule_rows_at(q_other)
        assert rows.tobytes() == np.array([[*c.a, *c.b, c.radius] for c in capsules]).tobytes()
        as_capsules, as_rows = (
            (
                fields(guard.clip(q, q_to, others)),
                fields(guard.speed_scale(q, q_to - q, 0.01, others)),
                fields(guard.slide_step(q, q, q_to, 0.01, others)),
                {'others': [fields(row) for row in guard.distances(q, others).others]},
            )
            for others in ([capsules, capsules[:3]], [rows, rows[:3]])
        )
        np.testing.assert_equal(as_rows, as_capsules)
        bound += bool(as_rows[0]['others_bound'])
    assert 50 < bound < 150  # the cases hold moves that the other body stops, and others


def test_the_rows_of_another_body_are_checked_as_its_capsules_are(fr3, low):
    guard = sk.guard(fr3)
    far = np.array([[5.0, 0.0, 0.0, 5.0, 0.0, 1.0, 0.05]])
    assert not guard.clip(low, low, [far, np.zeros((0, 7))]).others_bound
    with pytest.raises(ValueError, match=r'must have shape \(N, 7\)'):
        guard.clip(low, low, [far[:, :6]])
    for column, value in ((0, np.nan), (5, np.inf), (6, -0.01)):
        bad = far.copy()
        bad[0, column] = value
        with pytest.raises(ValueError, match='of another body'):
            guard.clip(low, low, [bad])
    with pytest.raises(TypeError):
        guard.clip(low, low, [far[0]])


TRIPLES = os.environ.get('SK_PARITY_TRIPLES')


@pytest.mark.skipif(not TRIPLES, reason='SK_PARITY_TRIPLES names no file of recorded walks')
def test_with_no_box_clip_equals_the_recorded_walks_of_32(fr3):
    guard = sk.guard(fr3)
    rows = np.loadtxt(Path(TRIPLES), usecols=range(1, 22))
    worst, equal = 0.0, 0
    for row in rows:
        q = guard.clip(row[:7], row[7:14]).q
        worst = max(worst, np.abs(q - row[14:]).max())
        equal += bool(np.array_equal(q, row[14:]))
    print(f'{len(rows)} recorded walks, {equal} bit-equal, worst {worst} rad')
    assert worst < 1e-9


def test_a_wall_near_the_base_stops_link1_as_joint1_turns():
    bare = sk.guard(
        sk.load_arm(FR3_URDF, sk.arm_table('fr3')),
        sk.Box(sides=[sk.Side(name='front', kind='surface', n=(-1, 0, 0), d=0.12)]),
    )
    start = np.array([0.0, -1.7, 0.0, -0.2, 0.0, 0.55, 0.0])
    result = bare.clip(start, start + np.array([np.pi / 2, 0, 0, 0, 0, 0, 0]))
    assert result.bound_sides == ['front'] and result.fraction < 1.0


def test_a_slide_keeps_the_joint_limits(fr3):
    side = sk.Side(name='s', kind='virtual', n=(-0.4402254532, 0.1760901813, 0.8804509063), d=0.1521257743)
    guard = sk.guard(fr3, sk.Box(sides=[side], margin=0.0))
    start = np.array([0, 0.2, 0, -2.2, 0, 2.4, 3.0149])
    target = np.array([0, 0.25, 0, -2.2, 0, 2.4, 3.0159])
    result = guard.clip(start, target)
    assert result.slid
    assert np.all(result.q >= LOWER) and np.all(result.q <= UPPER)


def test_a_target_past_a_joint_limit_is_bound_and_names_the_joint(fr3, low):
    target = low.copy()
    target[3] = UPPER[3] + 0.1
    for margin in (0.0, 0.05):
        guard = sk.guard(fr3, params=sk.GuardParams(joint_limit_margin=margin))
        result = guard.clip(low, target)
        assert result.q[3] == pytest.approx(UPPER[3] - margin, abs=1e-12)
        assert result.joint_limit == [3] and result.bound
        inside = low.copy()
        inside[3] = UPPER[3] - margin
        result = guard.clip(low, inside)
        assert np.array_equal(result.q, inside) and result.joint_limit == [] and not result.bound


HOME = np.array([0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785])
# The elbow and the wrist near their limits. On the straight move from HOME, the fingers reach link1.
FOLD_INTO_LINK1 = np.array([0.1066, 1.5678, -0.2401, -3.0123, 0.1487, 0.811, 1.0041])
# The elbow near its limit and the wrist folded, with the fingers 1 cm outside the gripper clearance.
FOLD_CLEAR = np.array([0.153, -0.442, 0.096, -3.028, -0.076, 1.885, 0.897])


def gripper_clearance(guard: sk.Guard, q: np.ndarray) -> float:
    pairs = [p.clearance for p in guard.distances(q).pairs if p.pair.endswith('-gripper')]
    assert pairs, 'the guard checks no pair of the gripper and an arm link'
    return min(pairs)


@pytest.fixture(scope='module')
def gripper_guard() -> sk.Guard:
    model = sk.load_arm(
        FR3_URDF, sk.arm_table('fr3'), sk.gripper_table('robotiq_2f85', hulls=True), gripper_self_pairs=True
    )
    return sk.guard(model)


def test_a_fold_of_the_elbow_and_wrist_stops_before_the_fingers_reach_the_arm(gripper_guard):
    result = gripper_guard.clip(HOME, FOLD_INTO_LINK1)
    assert result.self_bound and result.fraction < 1.0
    clearance, tolerance = gripper_guard.params.gripper_clearance, gripper_guard.params.path_tolerance
    path = [HOME + s * (result.q - HOME) for s in np.linspace(0.0, 1.0, 101)]
    assert min(gripper_clearance(gripper_guard, q) for q in path) >= clearance - tolerance
    assert gripper_clearance(gripper_guard, result.q) <= clearance + tolerance


def test_a_fold_that_keeps_the_fingers_clear_is_not_bound(gripper_guard):
    assert gripper_clearance(gripper_guard, FOLD_CLEAR) < gripper_guard.params.gripper_clearance + 0.02
    result = gripper_guard.clip(HOME, FOLD_CLEAR)
    assert np.array_equal(result.q, FOLD_CLEAR) and not result.self_bound


def test_self_pair_limit_gives_gripper_clearance_to_each_gripper_pair_and_refuses_a_missing_pair(gripper_guard):
    pairs = gripper_guard.model.self_collision.pairs
    assert any(p.gripper for p in pairs) and not all(p.gripper for p in pairs)
    params, clearance = gripper_guard.params, gripper_guard.model.self_collision.clearance
    expected = [params.gripper_clearance if p.gripper else clearance for p in pairs]
    assert [gripper_guard.self_pair_limit(k) for k in range(len(pairs))] == expected
    for k in (-1, len(pairs)):
        with pytest.raises(ValueError):
            gripper_guard.self_pair_limit(k)


# The ZED Mini of the DROID rig on link7, and a recorded pose that brings it 10 mm from the arm capsule of link5.
ZED_MINI = {'name': 'wrist_camera', 'mount_type': 'zed_mini', 'link': 'link7', 'radius': 0.023}
ZED_MINI_AXIS = {'a': (0.05, -0.065, 0.107), 'b': (0.05, 0.065, 0.107)}
CAMERA_NEAR_LINK5 = np.array([2.2875, 1.2877, -2.8456, -1.8552, 1.2507, 1.046, 2.5841])
CAMERA_IN_LINK5 = np.array([0.2101, 0.5662, 0.0375, -2.315, 2.5826, 0.5833, -2.3501])


def camera_guard(self_clearance: float | None) -> sk.Guard:
    camera = sk.Attachment(**ZED_MINI, **ZED_MINI_AXIS, self_clearance=self_clearance)
    tables = sk.arm_table('fr3'), sk.gripper_table('robotiq_2f85', hulls=True)
    return sk.guard(sk.load_arm(FR3_URDF, *tables, [camera], gripper_self_pairs=True))


@pytest.mark.parametrize(('self_clearance', 'bound'), [(0.005, False), (0.02, True), (None, True)])
def test_a_camera_10_mm_from_the_link5_capsule_stops_a_move_only_below_its_own_self_clearance(self_clearance, bound):
    guard = camera_guard(self_clearance)
    rows = {row.pair: row.clearance for row in guard.distances(CAMERA_NEAR_LINK5).pairs}
    assert 0.009 < rows['link5-wrist_camera'] < 0.011
    result = guard.clip(HOME, CAMERA_NEAR_LINK5)
    assert result.self_bound == bound
    assert np.array_equal(result.q, CAMERA_NEAR_LINK5) != bound


def test_a_camera_in_the_link5_mesh_stops_a_move_at_a_self_clearance_of_20_mm():
    guard = camera_guard(0.02)
    rows = {row.pair: row.clearance for row in guard.distances(CAMERA_IN_LINK5).pairs}
    assert rows['link5-wrist_camera'] < 0.0
    result = guard.clip(HOME, CAMERA_IN_LINK5)
    assert result.self_bound
    assert not np.array_equal(result.q, CAMERA_IN_LINK5)


YAM_URDF = (Path(__file__).resolve().parents[3] / 'data' / 'yam.urdf').read_text()


def corner_at(model: sk.ArmModel, body: sk.Body, corner: np.ndarray, q: np.ndarray) -> np.ndarray:
    """The rig-frame point of a hull corner of `body` at q."""
    return (model.base_pose @ model.chain.frames(q)[body.capsule.link])[:3] @ np.append(corner, 1.0)


def check_hull_row(model: sk.ArmModel, body: sk.Body, side: sk.Plane, q: np.ndarray, row: sk.PlaneDistance) -> None:
    """With no opening, the corners at each row of hull_offsets."""
    offsets = [at.offset for at in body.hull_offsets] or [np.zeros(3)]
    corners = np.vstack([body.hull + offset for offset in offsets])
    values = np.array([corner_at(model, body, corner, q) for corner in corners]) @ side.n + side.d
    assert row.distance == pytest.approx(values.min(), abs=1e-12)
    lowest = corners[np.argmin(values)]
    step = 1e-6 * np.eye(6)
    numeric = [(corner_at(model, body, lowest, q + s) - corner_at(model, body, lowest, q - s)) @ side.n for s in step]
    np.testing.assert_allclose(row.gradient, np.array(numeric) / 2e-6, atol=1e-6)


def test_the_core_puts_a_part_with_a_hull_at_its_lowest_hull_corner_and_moves_that_corner_in_the_gradient():
    model = sk.load_arm(YAM_URDF, sk.arm_table('yam'), sk.gripper_table('linear_4310'))
    hulls = {b.capsule.name: b for b in model.bodies if len(b.hull)}
    assert set(hulls) == {'body', 'left_finger', 'right_finger'}
    guard = sk.guard(model, desk_and_walls(z=-0.2))
    sides = {p.name: p for p in guard.planes}
    rng = np.random.default_rng(3)
    for q in rng.uniform(-1.0, 1.0, (20, 6)) + np.array([0.0, 1.5, 1.5, 0.0, 0.0, 0.0]):
        for row in (r for r in guard.distances(q).planes if r.body in hulls):
            check_hull_row(model, hulls[row.body], sides[row.side], q, row)


def test_a_body_with_a_hull_corner_outside_its_capsule_is_refused():
    model = sk.load_arm(YAM_URDF, sk.arm_table('yam'), sk.gripper_table('linear_4310'))
    bodies = list(model.bodies)
    finger = next(i for i, b in enumerate(bodies) if b.capsule.name == 'left_finger')
    capsule = bodies[finger].capsule
    far = np.array(capsule.b) + np.array([0.0, 0.0, -capsule.radius - 0.001])
    bodies[finger] = sk.Body(capsule, sk.Role.PAD, True, np.vstack([bodies[finger].hull, far]))
    with pytest.raises(ValueError, match='hull'):
        sk.Guard(sk.ArmModel(model.chain, bodies, model.self_collision, model.base_pose))


def test_the_opening_of_a_call_is_one_opening_or_a_gripper_move_in_0_to_1():
    model = sk.load_arm(YAM_URDF, sk.arm_table('yam'), sk.gripper_table('linear_4310'))
    guard = sk.guard(model, desk_and_walls(z=-0.2))
    q = np.array([0.0, 1.2, 0.9, -0.3, 0.5, 0.0])

    def values(opening) -> list[float]:
        return [row.distance for row in guard.distances(q, opening=opening).planes]

    assert values(0.3) == values(sk.Opening(0.3, 0.3))
    assert values(sk.Opening(0.2, 0.9)) == values(sk.Opening(0.9, 0.2))
    assert values(sk.Opening()) == values(sk.Opening(0.0, 1.0)) == [row.distance for row in guard.distances(q).planes]
    assert values(0.0) != values(1.0)
    for bad in (1.5, -0.1, sk.Opening(0.5, float('nan'))):
        with pytest.raises(ValueError, match='opening'):
            guard.clip(q, q, opening=bad)
