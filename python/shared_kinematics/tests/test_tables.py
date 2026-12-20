import importlib.util
import itertools
import xml.etree.ElementTree as ET

import numpy as np
import pytest
import shared_kinematics as sk
from conftest import REPO
from shared_kinematics.urdf import origin_matrix

trimesh = pytest.importorskip('trimesh')
pytest.importorskip('scipy')

MESHES = REPO / 'data' / 'meshes'
FRANKA = REPO / 'data' / 'franka_description'


def fit_tool():
    spec = importlib.util.spec_from_file_location('fit_capsules', REPO / 'tools' / 'fit_capsules.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def outside(points: np.ndarray, capsules) -> np.ndarray:
    """How far each point is outside the union of `capsules`, m; 0 or less is inside."""
    gap = np.full(len(points), np.inf)
    for c in capsules:
        a, b = np.array(c.a), np.array(c.b)
        ab = b - a
        t = np.clip((points - a) @ ab / max(ab @ ab, 1e-18), 0.0, 1.0)
        gap = np.minimum(gap, np.linalg.norm(points - (a + t[:, None] * ab), axis=1) - c.radius)
    return gap


def surface(mesh, seed: int) -> np.ndarray:
    points, _ = trimesh.sample.sample_surface(mesh, 20000, seed=seed)
    return np.vstack([mesh.vertices, points])


def tilted_down(most_tilt_deg: float) -> np.ndarray:
    """Unit directions from straight down the flange axis (-z) to a tilt of `most_tilt_deg`, all around it."""
    tilt, turn = np.meshgrid(
        np.radians(np.linspace(0, most_tilt_deg, 10)), np.linspace(0, 2 * np.pi, 36, endpoint=False)
    )
    return np.stack([np.sin(tilt) * np.cos(turn), np.sin(tilt) * np.sin(turn), -np.cos(tilt)], axis=-1).reshape(-1, 3)


def reach_past(points: np.ndarray, capsules, directions: np.ndarray) -> np.ndarray:
    """How far `capsules` reach past `points` toward a plane that faces each of `directions`, m."""
    reach = np.max([np.maximum(directions @ c.a, directions @ c.b) + c.radius for c in capsules], axis=0)
    return reach - (points @ directions.T).max(axis=0)


@pytest.mark.parametrize('link', [f'link{k}' for k in range(8)])
def test_the_fr3_capsules_of_each_link_cover_its_collision_mesh(link):
    capsules = [c for c in sk.arm_table('fr3').capsules if c.link == link]
    assert capsules
    assert outside(surface(trimesh.load(MESHES / 'fr3' / f'{link}.stl'), seed=7), capsules).max() <= 0.0


@pytest.mark.parametrize('grip', [0.0, 0.25, 0.5, 0.75, 1.0])
def test_the_robotiq_2f85_capsules_cover_its_meshes_over_the_grip_range(grip):
    table = sk.gripper_table('robotiq_2f85')
    tool = fit_tool()
    parts = tool.robotiq_2f85_parts(grip)
    housing = [c for c in table.capsules if c.role == 'rigid']
    for side in ('left', 'right'):
        for name, held in (('linkage', tool.ROBOTIQ_2F85_LINKAGE), ('finger', tool.ROBOTIQ_2F85_FINGER)):
            capsule = [c for c in table.capsules if c.name == f'{side}_{name}']
            assert [c.role for c in capsule] == ['pad']
            for part in held:
                assert outside(parts[f'{side}_{part}'], capsule).max() <= 0.0, f'{side}_{part}'
    for part in tool.ROBOTIQ_2F85_HOUSING:
        assert outside(parts[part], housing).max() <= 0.0, part


def test_the_robotiq_2f85_housing_is_the_one_rigid_part_and_ends_before_the_fingers():
    rigid = [c for c in sk.gripper_table('robotiq_2f85').capsules if c.role == 'rigid']
    assert [c.name for c in rigid] == ['body']
    # the housing mesh ends 101.8 mm from the flange; the pads reach 179.6 mm
    assert max(max(c.a[2], c.b[2]) + c.radius for c in rigid) < 0.111


def test_the_fr3_self_collision_table_is_the_srdf_pairs_at_0_09_m():
    own = sk.arm_table('fr3').self_collision
    assert own.clearance == 0.09
    assert own.pairs == [
        ('link0', 'link5'),
        ('link0', 'link6'),
        ('link0', 'link7'),
        ('link1', 'link5'),
        ('link1', 'link6'),
        ('link1', 'link7'),
        ('link2', 'link5'),
        ('link2', 'link7'),
    ]
    assert len(own.capsules) == 10


def floats(text: str | None) -> list[float]:
    return [float(x) for x in (text or '0 0 0').split()]


def sc_capsules_in_link_axes() -> list[tuple[str, np.ndarray, np.ndarray, float]]:
    """Each capsule of a <link>_sc link of franka_description, from its two end spheres, in the axes of <link>."""
    robot = ET.parse(FRANKA / 'fr3_sc.urdf').getroot()
    to_link = {}
    for joint in robot.findall('joint'):
        origin = joint.find('origin')
        to_link[joint.find('child').get('link')] = origin_matrix(floats(origin.get('xyz')), floats(origin.get('rpy')))
    out = []
    for link in robot.findall('link'):
        name = link.get('name')
        if not name.endswith('_sc'):
            continue
        spheres = [c for c in link.findall('collision') if c.find('geometry/sphere') is not None]
        for first, second in zip(spheres[::2], spheres[1::2], strict=True):
            a, b = (to_link[name] @ np.append(floats(c.find('origin').get('xyz')), 1.0) for c in (first, second))
            out.append((name.removesuffix('_sc'), a[:3], b[:3], float(first.find('geometry/sphere').get('radius'))))
    return out


def test_the_fr3_self_collision_table_is_the_franka_description_model():
    own = sk.arm_table('fr3').self_collision
    upstream = sc_capsules_in_link_axes()
    assert len(own.capsules) == len(upstream)
    for c, (link, a, b, radius) in zip(own.capsules, upstream, strict=True):
        ends = np.array([c.a, c.b])
        apart = min(np.abs(ends - [a, b]).max(), np.abs(ends - [b, a]).max())  # a segment has no direction
        assert c.link == link and c.radius == radius and apart < 1e-12, c
    links = list(dict.fromkeys(link for link, *_ in upstream))
    srdf = ET.parse(FRANKA / 'fr3.srdf').getroot()
    skipped = {frozenset((row.get('link1'), row.get('link2'))) for row in srdf.findall('disable_collisions')}
    assert {frozenset(p) for p in own.pairs} == {frozenset(p) for p in itertools.combinations(links, 2)} - skipped


def test_only_the_fixed_base_link_of_the_fr3_stays_out_of_the_box_checks():
    table = sk.arm_table('fr3')
    assert {c.link for c in table.capsules if not c.in_planes} == {'link0'}


YAM_URDF = (REPO / 'data' / 'yam.urdf').read_text()
YAM_PARK = np.zeros(6)
YAM_START = np.array([0.0, 1.047, 1.047, 0.0, 0.0, 0.0])


@pytest.mark.parametrize('link', ['base', 'link1', 'link2', 'link3', 'link4', 'link5'])
def test_the_yam_capsules_of_each_link_cover_its_mesh(link):
    capsules = [c for c in sk.arm_table('yam').capsules if c.link == link]
    assert capsules
    xyz, rpy = fit_tool().YAM_LINKS[link]
    mesh = trimesh.load(MESHES / 'yam' / f'{link}.stl')
    pose = fit_tool().transform(xyz, rpy)
    points = surface(mesh, seed=7) @ pose[:3, :3].T + pose[:3, 3]
    assert outside(points, capsules).max() <= 0.0


@pytest.mark.parametrize('opening', [0.0, 0.01, 0.0237, 0.04, 0.0475])
def test_the_linear_4310_capsules_cover_its_meshes_over_the_finger_slide(opening):
    tool = fit_tool()
    table = sk.gripper_table('linear_4310')
    body = [c for c in table.capsules if c.role == 'rigid']
    housing = trimesh.load(MESHES / 'linear_4310' / 'gripper.stl')
    pose = tool.transform(*tool.LINEAR_4310_HOUSING)
    assert outside(surface(housing, seed=3) @ pose[:3, :3].T + pose[:3, 3], body).max() <= 0.0
    for side in ('left', 'right'):
        finger = [c for c in table.capsules if c.name == f'{side}_finger']
        assert finger and {c.role for c in finger} == {'pad'}
        assert outside(tool.linear_4310_finger(side, opening), finger).max() <= 0.0


def test_the_linear_4310_fingers_reach_toward_a_plane_at_most_6_mm_past_their_meshes_up_to_a_45_degree_tilt():
    """Else the desk side holds the pads of a tilted grasp above a flat object."""
    tool = fit_tool()
    table = sk.gripper_table('linear_4310')
    down = tilted_down(45)
    for side in ('left', 'right'):
        finger = [c for c in table.capsules if c.name == f'{side}_finger']
        points = np.vstack([tool.linear_4310_finger(side, o) for o in np.linspace(0.0, tool.LINEAR_4310_TRAVEL, 11)])
        assert reach_past(points, finger, down).max() <= 0.006, side


def test_the_linear_4310_housing_reaches_toward_a_plane_at_most_11_mm_past_its_mesh_up_to_a_90_degree_tilt():
    """Else the desk side holds a tilted grasp whose housing keeps its margin from the desk."""
    tool = fit_tool()
    body = [c for c in sk.gripper_table('linear_4310').capsules if c.role == 'rigid']
    pose = tool.transform(*tool.LINEAR_4310_HOUSING)
    housing = surface(trimesh.load(MESHES / 'linear_4310' / 'gripper.stl'), seed=3) @ pose[:3, :3].T + pose[:3, 3]
    assert reach_past(housing, body, tilted_down(90)).max() <= 0.011


def test_only_the_fixed_base_of_the_yam_stays_out_of_the_box_checks():
    assert {c.link for c in sk.arm_table('yam').capsules if not c.in_planes} == {'base'}


@pytest.mark.parametrize('pose', [YAM_PARK, YAM_START])
def test_each_yam_self_pair_keeps_its_clearance_at_the_park_and_the_start_pose(pose):
    """Else the self check stops the park, or the move to the start pose."""
    model = sk.load_arm(YAM_URDF, sk.arm_table('yam'), sk.gripper_table('linear_4310'), gripper_self_pairs=True)
    guard = sk.guard(model)
    names = [pair.name for pair in model.self_collision.pairs]
    assert set(names) == {'base-link3', 'base-link4', 'base-link5', 'link1-link5'} | {
        f'{link}-gripper' for link in ('base', 'link1', 'link2', 'link3')
    }
    for index, row in enumerate(guard.distances(pose).pairs):
        assert row.clearance > guard.self_pair_limit(index), names[index]


def test_a_yam_move_from_the_start_pose_to_the_park_pose_is_not_cut():
    model = sk.load_arm(YAM_URDF, sk.arm_table('yam'), sk.gripper_table('linear_4310'), gripper_self_pairs=True)
    result = sk.guard(model).clip(YAM_START, YAM_PARK)
    assert not result.bound
    np.testing.assert_array_equal(result.q, YAM_PARK)


WXAI_REST = np.zeros(6)
WXAI_HOME = np.array([0.0, 1.571, 1.178, 0.0, 0.0, 0.0])


@pytest.mark.parametrize('link', ['base_link', 'link_1', 'link_2', 'link_3', 'link_4', 'link_5'])
def test_the_wxai_capsules_of_each_link_cover_its_mesh(link):
    capsules = [c for c in sk.arm_table('wxai').capsules if c.link == link]
    assert capsules
    assert outside(surface(trimesh.load(MESHES / 'wxai' / f'{link}.stl'), seed=7), capsules).max() <= 0.0


@pytest.mark.parametrize('opening', [0.0, 0.01, 0.022, 0.035, 0.044])
def test_the_wxai_v0_follower_capsules_cover_its_meshes_over_the_finger_slide(opening):
    tool = fit_tool()
    table = sk.gripper_table('wxai_v0_follower')
    body = [c for c in table.capsules if c.name == 'body']
    assert outside(surface(trimesh.load(MESHES / 'wxai' / 'link_6.stl'), seed=3), body).max() <= 0.0
    for side in ('left', 'right'):
        assert outside(tool.wxai_slid(side, 'carriage', opening), body).max() <= 0.0
        finger = [c for c in table.capsules if c.name.startswith(f'{side}_finger')]
        assert {c.role for c in finger} == {'pad'}
        assert outside(tool.wxai_slid(side, 'gripper', opening), finger).max() <= 0.0


def test_the_wxai_v0_follower_capsules_cover_the_d405_and_its_mount():
    tool = fit_tool()
    table = sk.gripper_table('wxai_v0_follower')
    assert outside(tool.wxai_d405_mount(), [c for c in table.capsules if c.name.startswith('d405_mount')]).max() <= 0
    assert outside(tool.wxai_d405(), [c for c in table.capsules if c.name == 'd405']).max() <= 0.0


def test_only_the_fixed_base_of_the_wxai_stays_out_of_the_box_checks():
    assert {c.link for c in sk.arm_table('wxai').capsules if not c.in_planes} == {'base_link'}


def wxai_model() -> sk.ArmModel:
    urdf = (REPO / 'data' / 'wxai_follower.urdf').read_text()
    return sk.load_arm(urdf, sk.arm_table('wxai'), sk.gripper_table('wxai_v0_follower'), gripper_self_pairs=True)


@pytest.mark.parametrize('pose', [WXAI_REST, WXAI_HOME])
def test_each_wxai_self_pair_keeps_its_clearance_at_the_rest_and_the_home_pose(pose):
    """Else the self check stops the park at rest, or the move home."""
    model = wxai_model()
    guard = sk.guard(model)
    names = [pair.name for pair in model.self_collision.pairs]
    assert names
    for index, row in enumerate(guard.distances(pose).pairs):
        assert row.clearance > guard.self_pair_limit(index), names[index]


def test_a_wxai_move_from_home_to_rest_is_not_cut():
    result = sk.guard(wxai_model()).clip(WXAI_HOME, WXAI_REST)
    assert not result.bound
    np.testing.assert_array_equal(result.q, WXAI_REST)


def test_the_wxai_self_pairs_stop_a_wrist_turn_of_the_gripper_into_the_forearm():
    folded = np.array([0.0, 1.571, 2.356, 0.0, 1.57, 0.0])
    result = sk.guard(wxai_model()).clip(WXAI_HOME, folded)
    assert result.self_bound
    assert 0.0 < result.fraction < 1.0


def header_tool():
    spec = importlib.util.spec_from_file_location('gen_fr3_speed_limits', REPO / 'tests' / 'gen_fr3_speed_limits.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_fr3_speed_limit_header_is_the_output_of_its_generator():
    tool = header_tool()
    assert tool.HEADER.read_text() == tool.header(tool.fr3_joint_speed())


def test_the_fr3_urdf_range_lies_inside_the_curve_range_of_the_speed_table(fr3):
    table = sk.arm_table('fr3').joint_speed.limits()
    links = sorted((link for link in fr3.chain.links if link.joint >= 0), key=lambda link: link.joint)
    lower, upper = np.array([link.lower for link in links]), np.array([link.upper for link in links])
    assert len(links) == 7
    assert (lower - table.lower).min() > 0.0035  # the least inset, 3.58 mrad on joint 6
    assert (table.upper - upper).min() > 0.0035


def test_only_the_fr3_table_has_a_joint_speed_limit():
    assert [sk.arm_table(arm).joint_speed is None for arm in ('fr3', 'yam', 'wxai')] == [False, True, True]


def test_the_speed_table_gives_the_core_the_curve_and_within_share_caps_a_rate_limits_at_its_share():
    table = sk.arm_table('fr3').joint_speed
    limits = table.limits()
    assert limits.tolerance == 0.001
    np.testing.assert_array_equal(limits.brake.accel, [6.0, 2.585, 3.5, 4.0, 17.0, 5.5, 17.0])
    q = np.zeros(7)
    q[0] = 2.7
    down, up = sk.speed_limits_at(limits, q)
    assert up[0] == np.sqrt(12.0 * (2.7501 - 2.7)) - 0.3 - 0.001
    assert down[1] == -2.62 + 0.001
    base = sk.RateLimits(
        max_speed=limits.max_speed, max_accel=np.full(7, np.inf), lower=limits.lower, upper=limits.upper, max_dt=0.01
    )
    capped = sk.within_share(base, limits, 0.8)
    np.testing.assert_allclose(capped.max_speed, 0.8 * (limits.max_speed - 0.001), rtol=0, atol=1e-15)
    np.testing.assert_allclose(capped.brake.accel, 0.64 * limits.brake.accel, rtol=1e-15)
    np.testing.assert_allclose(capped.brake.offset, 0.8 * (limits.brake.offset + 0.001), rtol=1e-15)
    speed = sk.RateLimiter.stop_speed(2.7501 - 2.7, 0.0, capped.brake.accel[0], capped.brake.offset[0])
    assert abs(speed - 0.8 * up[0]) <= 1e-12
    with pytest.raises(ValueError, match='brake'):
        sk.within_share(capped, limits, 0.8)
    with pytest.raises(ValueError, match='share'):
        sk.within_share(base, limits, 1.5)
