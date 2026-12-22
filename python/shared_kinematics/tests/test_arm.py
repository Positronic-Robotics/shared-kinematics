import numpy as np
import pytest
import shared_kinematics as sk
from conftest import FR3_URDF
from shared_kinematics.tables import SelfCollisionTable

FR3 = sk.arm_table('fr3')
GRIPPER = sk.gripper_table('robotiq_2f85', hulls=True)


def test_the_fr3_model_holds_the_arm_and_gripper_capsules_and_the_32_self_pairs(fr3):
    names = [b.capsule.name for b in fr3.bodies]
    assert names[:8] == [f'link{k}' for k in range(8)]
    assert {'left_finger', 'right_finger'} <= set(names)
    pads = {b.capsule.name for b in fr3.bodies if b.role == sk.Role.PAD}
    assert pads == {f'{side}_{part}' for side in ('left', 'right') for part in ('linkage', 'knuckle', 'finger')}
    assert [p.name for p in fr3.self_collision.pairs] == [
        'link0-link5',
        'link0-link6',
        'link0-link7',
        'link1-link5',
        'link1-link6',
        'link1-link7',
        'link2-link5',
        'link2-link7',
    ]
    assert fr3.self_collision.clearance == 0.09


def test_an_arm_table_with_no_pairs_checks_each_link_pair_two_or_more_joints_apart():
    own = FR3.self_collision
    table = sk.ArmTable(
        arm=FR3.arm,
        joints=FR3.joints,
        flange=FR3.flange,
        capsules=FR3.capsules,
        self_collision=SelfCollisionTable(source=own.source, clearance=own.clearance),
    )
    model = sk.load_arm(FR3_URDF, table)
    pairs = {p.name for p in model.self_collision.pairs}
    assert 'link0-link2' in pairs and 'link5-link7' in pairs
    assert 'link0-link1' not in pairs and 'link6-link7' not in pairs
    assert len(model.self_collision.capsules) == len(FR3.capsules)


def wrist_camera(pairs_with: list[str] | None = None) -> sk.Attachment:
    return sk.Attachment(
        name='wrist_camera',
        mount_type='zed_mini_bracket',
        link='link8',
        a=(0.06, 0, 0.02),
        b=(0.06, 0, 0.06),
        radius=0.02,
        pairs_with=pairs_with,
    )


def test_a_wrist_camera_joins_the_box_and_the_self_pairs_with_links_two_or_more_joints_away():
    model = sk.load_arm(FR3_URDF, FR3, GRIPPER, [wrist_camera()])
    assert model.bodies[-1].capsule.name == 'wrist_camera' and model.bodies[-1].role == sk.Role.RIGID
    camera_pairs = [p.name for p in model.self_collision.pairs if p.name.endswith('-wrist_camera')]
    assert camera_pairs == [f'link{k}-wrist_camera' for k in range(6)]
    model = sk.load_arm(FR3_URDF, FR3, None, [wrist_camera(pairs_with=['link2'])])
    assert [p.name for p in model.self_collision.pairs if 'camera' in p.name] == ['link2-wrist_camera']


def test_a_base_camera_and_a_wrist_camera_two_or_more_joints_apart_form_a_self_pair():
    base_camera = sk.Attachment(
        name='base_camera', mount_type='m', link='link0', a=(0.1, 0, 0.1), b=(0.1, 0, 0.2), radius=0.02
    )
    model = sk.load_arm(FR3_URDF, FR3, GRIPPER, [base_camera, wrist_camera()])
    assert 'base_camera-wrist_camera' in [p.name for p in model.self_collision.pairs]
    same_link = sk.Attachment(
        name='cable', mount_type='m', link='link8', a=(0, 0.06, 0), b=(0, 0.06, 0.04), radius=0.01
    )
    model = sk.load_arm(FR3_URDF, FR3, GRIPPER, [wrist_camera(), same_link])
    assert 'wrist_camera-cable' not in [p.name for p in model.self_collision.pairs]
    with pytest.raises(ValueError, match='name of a group'):
        sk.load_arm(FR3_URDF, FR3, GRIPPER, [wrist_camera(), wrist_camera()])


def test_an_unknown_link_or_a_bad_base_pose_is_refused():
    with pytest.raises(ValueError, match='no link'):
        sk.load_arm(
            FR3_URDF,
            FR3,
            None,
            [sk.Attachment(name='c', mount_type='m', link='nowhere', a=(0, 0, 0), b=(0, 0, 0), radius=0.01)],
        )
    with pytest.raises(ValueError):
        sk.load_arm(FR3_URDF, FR3, base_pose=np.full((4, 4), np.nan))


@pytest.mark.parametrize(
    'rotation',
    [np.diag([2.0, 1.0, 1.0]), np.array([[1.0, 0.5, 0], [0, 1.0, 0], [0, 0, 1.0]]), np.diag([1.0, 1.0, -1.0])],
    ids=['scaled', 'sheared', 'reflected'],
)
def test_a_pose_that_is_not_a_rigid_transform_is_refused(rotation):
    pose = np.eye(4)
    pose[:3, :3] = rotation
    with pytest.raises(ValueError, match='rotation'):
        sk.load_arm(FR3_URDF, FR3, base_pose=pose)
    with pytest.raises(ValueError, match='rotation'):
        sk.Link('l', -1, pose)


def test_the_fr3_pairs_keep_the_parallel_test_of_32_and_an_attachment_pair_tests_by_angle():
    model = sk.load_arm(FR3_URDF, FR3, GRIPPER, [wrist_camera()])
    tests = {p.name: p.parallel for p in model.self_collision.pairs}
    assert tests['link0-link5'] == sk.ParallelTest.FRANKA_32
    assert tests['link0-wrist_camera'] == sk.ParallelTest.ANGLE


def test_a_self_collision_table_refuses_a_negative_clearance():
    with pytest.raises(ValueError):
        SelfCollisionTable(source=FR3.self_collision.source, clearance=-0.01)


def test_the_gripper_joins_the_self_pairs_only_when_the_config_asks_for_it():
    default = sk.load_arm(FR3_URDF, FR3, GRIPPER, [wrist_camera()])
    assert not any('gripper' in p.name for p in default.self_collision.pairs)
    model = sk.load_arm(FR3_URDF, FR3, GRIPPER, [wrist_camera()], gripper_self_pairs=True)
    names = [p.name for p in model.self_collision.pairs]
    assert [n for n in names if n.endswith('-gripper')] == [f'link{k}-gripper' for k in range(6)]
    assert 'gripper-wrist_camera' not in names
    assert all(p.gripper == p.name.endswith('-gripper') for p in model.self_collision.pairs)
    gripper = [c for c in model.self_collision.capsules if c.name == 'gripper']
    joined = [(c.a, c.b, c.radius) for c in GRIPPER.capsules if c.in_self_pairs]
    assert [(tuple(c.a), tuple(c.b), c.radius) for c in gripper] == joined
    with pytest.raises(ValueError, match='gripper table'):
        sk.load_arm(FR3_URDF, FR3, None, gripper_self_pairs=True)


def camera(name: str, link: str, self_clearance: float | None) -> sk.Attachment:
    return sk.Attachment(
        name=name,
        mount_type='m',
        link=link,
        a=(0.05, 0, 0.1),
        b=(0.05, 0, 0.12),
        radius=0.02,
        self_clearance=self_clearance,
    )


def limits(model: sk.ArmModel) -> dict[str, float]:
    guard = sk.guard(model)
    return {p.name: guard.self_pair_limit(k) for k, p in enumerate(model.self_collision.pairs)}


def test_an_attachment_pair_keeps_the_self_clearance_of_the_attachment_and_an_arm_pair_the_arm_clearance():
    model = sk.load_arm(FR3_URDF, FR3, GRIPPER, [camera('wrist_camera', 'link7', 0.02)], gripper_self_pairs=True)
    found = limits(model)
    assert {found[f'link{k}-wrist_camera'] for k in range(6)} == {0.02}
    assert found['link0-link5'] == 0.09 and found['link2-link7'] == 0.09
    assert found['link1-gripper'] == sk.GuardParams().gripper_clearance


def test_an_attachment_pair_checks_the_arm_capsules_of_the_link_and_the_other_pairs_its_self_capsules():
    model = sk.load_arm(FR3_URDF, FR3, GRIPPER, [camera('wrist_camera', 'link7', 0.02)], gripper_self_pairs=True)
    pairs = {p.name: p for p in model.self_collision.pairs}
    shapes = [(tuple(c.a), tuple(c.b), c.radius) for c in model.self_collision.capsules]
    arm_link5 = [(c.a, c.b, c.radius) for c in FR3.capsules if c.link == 'link5']
    self_link5 = [(c.a, c.b, c.radius) for c in FR3.self_collision.capsules if c.link == 'link5']
    assert [shapes[i] for i in pairs['link5-wrist_camera'].a] == arm_link5
    assert [shapes[i] for i in pairs['link2-link5'].b] == self_link5
    assert [shapes[i] for i in pairs['link5-gripper'].a] == self_link5


def test_an_attachment_with_no_self_clearance_keeps_the_arm_clearance():
    found = limits(sk.load_arm(FR3_URDF, FR3, GRIPPER, [camera('wrist_camera', 'link7', None)]))
    assert {found[f'link{k}-wrist_camera'] for k in range(6)} == {0.09}


@pytest.mark.parametrize(('base', 'wrist', 'expected'), [(None, 0.02, 0.09), (0.03, 0.02, 0.03), (0.02, 0.1, 0.1)])
def test_a_pair_of_two_attachments_keeps_the_larger_self_clearance(base, wrist, expected):
    attachments = [camera('base_camera', 'link0', base), camera('wrist_camera', 'link7', wrist)]
    found = limits(sk.load_arm(FR3_URDF, FR3, GRIPPER, attachments))
    assert found['base_camera-wrist_camera'] == expected
