import hashlib
import importlib.util
import itertools
import json
import xml.etree.ElementTree as ET

import numpy as np
import pytest
import shared_kinematics as sk
from conftest import REPO
from shared_kinematics.tables import MountedCapsule
from shared_kinematics.urdf import origin_matrix

trimesh = pytest.importorskip('trimesh')
cKDTree = pytest.importorskip('scipy.spatial').cKDTree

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


@pytest.mark.parametrize('link', [f'link{k}' for k in range(8)])
def test_the_fr3_capsules_of_each_link_cover_its_collision_mesh(link):
    capsules = [c for c in sk.arm_table('fr3').capsules if c.link == link]
    assert capsules
    assert outside(surface(trimesh.load(MESHES / 'fr3' / f'{link}.stl'), seed=7), capsules).max() <= 0.0


@pytest.mark.parametrize('grip', [0.0, 0.25, 0.5, 0.75, 1.0])
def test_the_robotiq_2f85_capsules_cover_its_meshes_over_the_grip_range(grip):
    table = sk.gripper_table('robotiq_2f85', hulls=True)
    tool = fit_tool()
    parts = tool.robotiq_2f85_parts(grip)
    housing = [c for c in table.capsules if c.name == 'body']
    for side in ('left', 'right'):
        for name, held in (('linkage', tool.ROBOTIQ_2F85_LINKAGE), ('finger', tool.ROBOTIQ_2F85_FINGER)):
            capsule = [c for c in table.capsules if c.name == f'{side}_{name}']
            assert len(capsule) == 1
            for part in held:
                assert outside(parts[f'{side}_{part}'], capsule).max() <= 0.0, f'{side}_{part}'
    for part in tool.ROBOTIQ_2F85_HOUSING:
        assert outside(parts[part], housing).max() <= 0.0, part


def test_the_robotiq_2f85_housing_is_the_one_rigid_capsule_and_ends_before_the_fingers():
    rigid = [c for c in sk.gripper_table('robotiq_2f85').capsules if c.role == 'rigid']
    assert [c.name for c in rigid] == ['body']
    # the housing mesh ends 101.8 mm from the flange; the pads reach 179.6 mm
    assert max(max(c.a[2], c.b[2]) + c.radius for c in rigid) < 0.111


def test_with_its_hulls_a_robotiq_2f85_in_line_with_a_side_passes_it_by_30_mm_before_a_rigid_part_is_at_5_mm():
    reach = {c.name: max(z for _, _, z in c.hull) for c in sk.gripper_table('robotiq_2f85', hulls=True).capsules}
    rigid = {c.name for c in sk.gripper_table('robotiq_2f85', hulls=True).capsules if c.role == 'rigid'}
    assert rigid == {'body', 'left_linkage', 'right_linkage'}
    open_finger = robotiq_2f85_mesh(1.0)[:, 2].max()  # an open finger reaches less far than a closed one
    assert open_finger - max(reach[name] for name in rigid) > 0.030 + 0.005


def fr3_with_robotiq_2f85() -> sk.ArmModel:
    urdf = (REPO / 'data' / 'fr3.urdf').read_text()
    return sk.load_arm(urdf, sk.arm_table('fr3'), sk.gripper_table('robotiq_2f85', hulls=True), gripper_self_pairs=True)


def robotiq_2f85_mesh(opening: float) -> np.ndarray:
    return np.vstack(list(fit_tool().robotiq_2f85_parts(1.0 - opening).values()))


def all_around(tilts_deg, approach: np.ndarray) -> np.ndarray:
    """Unit directions at each tilt from `approach`, 24 headings around it."""
    first = np.cross(approach, np.roll(approach, 1))
    second = np.cross(approach, first)
    tilt, turn = np.meshgrid(np.radians(tilts_deg), np.linspace(0, 2 * np.pi, 24, endpoint=False))
    tilt, turn = tilt.reshape(-1, 1), turn.reshape(-1, 1)
    return np.cos(tilt) * approach + np.sin(tilt) * (np.cos(turn) * first + np.sin(turn) * second)


def gripper_past_its_mesh(
    model: sk.ArmModel, q: np.ndarray, flange: str, toward: np.ndarray, mesh: np.ndarray, opening: sk.Opening | float
) -> np.ndarray:
    """For a side in each direction `toward` in the flange axes, how far the guard puts the lowest gripper point past
    that of `mesh`, m."""
    link = model.chain.find(flange)
    pose = model.base_pose @ model.chain.frames(q)[link]
    normals = -toward @ pose[:3, :3].T
    sides = [sk.Side(name=f'side{i}', kind='surface', n=tuple(n), d=1.0) for i, n in enumerate(normals)]
    guard = sk.guard(model, sk.Box(sides=sides, margin=0.0))
    gripper = {body.capsule.name for body in model.bodies if body.capsule.link == link}
    lowest = dict.fromkeys((side.name for side in sides), np.inf)
    for row in guard.distances(q, opening=opening).planes:
        if row.body in gripper:
            lowest[row.side] = min(lowest[row.side], row.distance)
    points = mesh @ pose[:3, :3].T + pose[:3, 3]
    return (points @ normals.T).min(axis=0) + 1.0 - np.array(list(lowest.values()))


FR3_DOWN = np.array([0.0, 0.2, 0.0, -2.2, 0.0, 2.4, np.pi / 4])
ALONG_Z, ALONG_X = np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0])
# A hull leaves out corners up to 0.05 mm past it, and a finger arc is up to 0.02 mm past the line between two rows
ABOVE_THE_MESH = 7e-5  # m


@pytest.mark.parametrize('opening', [0.0, 0.03, 0.34, 0.5, 0.78, 1.0])
def test_at_its_opening_a_side_meets_the_robotiq_2f85_at_its_mesh(opening):
    """The finger capsule reaches 19 mm past the open fingertip, and 40 mm past the closed one at a tilt."""
    model, mesh = fr3_with_robotiq_2f85(), robotiq_2f85_mesh(opening)

    def past(tilts_deg):
        toward = all_around(tilts_deg, ALONG_Z)
        return gripper_past_its_mesh(model, FR3_DOWN, 'link8', toward, mesh, opening)

    assert -ABOVE_THE_MESH <= past([0, 15, 30, 45]).min() and past([0, 15, 30, 45]).max() <= 1e-4
    assert -ABOVE_THE_MESH <= past([60, 75, 90]).min() and past([60, 75, 90]).max() <= 0.011


@pytest.mark.parametrize('opening', [0.0, 0.2, 0.5, 0.8, 1.0])
def test_with_no_opening_a_side_meets_no_robotiq_2f85_finger_past_the_side(opening):
    model = fr3_with_robotiq_2f85()
    toward = all_around([0, 15, 30, 45, 60, 75, 90], ALONG_Z)
    mesh = robotiq_2f85_mesh(opening)
    past = gripper_past_its_mesh(model, FR3_DOWN, 'link8', toward, mesh, sk.Opening())
    assert past.min() >= -ABOVE_THE_MESH


def test_a_desk_keeps_its_margin_from_the_robotiq_2f85_coupler_of_a_tilted_hand():
    """The linkage hull holds the near end of the coupler, which at a tilt of 69 degrees is lower than the fingers."""
    model = fr3_with_robotiq_2f85()
    tilted = np.array([0.0, 0.6, 0.0, -2.2, 0.0, 1.6, np.pi / 4])
    coupler = fit_tool().robotiq_2f85_parts(1.0)['left_coupler']

    def coupler_height(q):
        pose = model.chain.frames(q)[model.chain.find('link8')]
        return (coupler @ pose[:3, :3].T + pose[:3, 3])[:, 2].min()

    desk = coupler_height(tilted) - 0.002
    side = sk.Side(name='desk', kind='surface', n=(0.0, 0.0, 1.0), d=-desk)
    box = sk.Box(sides=[side], finger_bend_travel=0.03)
    guard = sk.guard(model, box)
    parts = {r.body: r for r in guard.distances(tilted, opening=0.0).planes}
    assert parts['left_linkage'].distance < box.margin
    assert all(parts[f'left_{pad}'].distance > 0.003 for pad in ('finger', 'knuckle'))  # the pads are over the desk

    above = tilted - [0.0, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0]
    result = guard.clip(above, tilted, opening=0.0)
    assert result.bound_sides == ['desk']
    assert coupler_height(result.q) - desk == pytest.approx(box.margin, abs=sk.GuardParams().path_tolerance)


def test_the_robotiq_2f85_knuckles_join_no_self_pair():
    """Their capsules reach past the linkage capsules, so a self pair would stop the arm up to 11 mm earlier."""
    model = fr3_with_robotiq_2f85()
    in_pairs = [c.radius for c in model.self_collision.capsules if c.name == 'gripper']
    table = {c.name: c.radius for c in sk.gripper_table('robotiq_2f85', hulls=True).capsules}
    assert in_pairs == [radius for name, radius in table.items() if not name.endswith('knuckle')]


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
        assert [c.role for c in finger] == ['pad']
        assert outside(tool.linear_4310_finger(side, opening), finger).max() <= 0.0


@pytest.mark.parametrize('opening', [0.0, 0.01, 0.0237, 0.04, 0.0475])
def test_the_linear_4310_self_capsules_cover_its_meshes_over_the_finger_slide(opening):
    tool = fit_tool()
    capsules = sk.gripper_table('linear_4310').self_capsules
    meshes = {
        'gripper.stl': tool.transform(*tool.LINEAR_4310_HOUSING),
        **{f'tip_{side}.stl': tool.linear_4310_finger_pose(side, opening) for side in ('left', 'right')},
    }
    for mesh, pose in meshes.items():
        points = surface(trimesh.load(MESHES / 'linear_4310' / mesh), seed=3) @ pose[:3, :3].T + pose[:3, 3]
        assert outside(points, capsules).max() <= 0.0


def mesh_gap_to_the_base(q: np.ndarray, opening: float) -> float:
    """The least distance between the surface points of the linear_4310 and those of the YAM base, m."""
    tool = fit_tool()
    chain = yam_with_linear_4310().chain
    flange = chain.frames(q)[chain.find('link6')]

    def placed(mesh: str, pose: np.ndarray) -> np.ndarray:
        return surface(trimesh.load(MESHES / mesh), seed=5) @ pose[:3, :3].T + pose[:3, 3]

    gripper = [placed('linear_4310/gripper.stl', flange @ tool.transform(*tool.LINEAR_4310_HOUSING))]
    for side in ('left', 'right'):
        gripper.append(placed(f'linear_4310/tip_{side}.stl', flange @ tool.linear_4310_finger_pose(side, opening)))
    base = cKDTree(placed('yam/base.stl', tool.transform(*tool.YAM_LINKS['base'])))
    return float(base.query(np.vstack(gripper))[0].min())


def test_the_yam_guard_lets_the_gripper_reach_near_the_base_while_the_meshes_stay_far_apart():
    q = np.radians([80.9, 58.65, 42.0, -66.15, 12.1, 69.05])
    assert min(mesh_gap_to_the_base(q, opening) for opening in (0.0, 0.0237, 0.0475)) > 0.07
    model = yam_with_linear_4310()
    names = [p.name for p in model.self_collision.pairs]
    pair = sk.guard(model).distances(q).pairs[names.index('base-gripper')]
    assert pair.clearance > 0.05


def linear_4310_mesh_vertices(opening: float) -> dict[str, np.ndarray]:
    """The raw mesh vertices of each linear_4310 part in the flange axes, as data/yam.urdf places them."""
    robot = ET.fromstring(YAM_URDF)

    def visual(link: str) -> tuple[np.ndarray, str]:
        found = robot.find(f"link[@name='{link}']/visual")
        origin = found.find('origin')
        return origin_matrix(floats(origin.get('xyz')), floats(origin.get('rpy'))), found.find('geometry/mesh').get(
            'filename'
        )

    def moved(pose: np.ndarray, mesh: str) -> np.ndarray:
        return trimesh.load(MESHES / 'linear_4310' / mesh).vertices @ pose[:3, :3].T + pose[:3, 3]

    out = {'body': moved(*visual('link6'))}
    for side, joint in (('left', 'joint7'), ('right', 'joint8')):
        origin = robot.find(f"joint[@name='{joint}']/origin")
        slide = origin_matrix(floats(origin.get('xyz')), floats(origin.get('rpy')))
        slide[:3, 3] += slide[:3, :3] @ np.array([0.0, 0.0, -opening])  # the joint axis is -z
        pose, mesh = visual(f'tip_{side}')
        out[f'{side}_finger'] = moved(slide @ pose, mesh)
    return out


def linear_4310_over_the_slide() -> dict[str, np.ndarray]:
    """The raw mesh vertices of each linear_4310 part in the flange axes, the fingers at 11 openings over the slide."""
    openings = [linear_4310_mesh_vertices(o) for o in np.linspace(0.0, 0.0475, 11)]
    return {part: np.vstack([at[part] for at in openings]) for part in openings[0]}


def yam_with_linear_4310() -> sk.ArmModel:
    return sk.load_arm(YAM_URDF, sk.arm_table('yam'), sk.gripper_table('linear_4310'), gripper_self_pairs=True)


def past_the_mesh(
    guard: sk.Guard, q: np.ndarray, parts: dict[str, np.ndarray], opening: sk.Opening | float | None = None
) -> np.ndarray:
    """For each side and each linear_4310 part, how far the plane distance of the guard at `opening` (None: every
    opening) is below that of the mesh, m."""
    model = guard.model
    flange = model.base_pose @ model.chain.frames(q)[model.chain.find('link6')]
    sides = {p.name: p for p in guard.planes}
    out = []
    for row in guard.distances(q, opening=sk.Opening() if opening is None else opening).planes:
        if row.body in parts:
            side = sides[row.side]
            points = parts[row.body] @ flange[:3, :3].T + flange[:3, 3]
            out.append((points @ side.n).min() + side.d - row.distance)
    assert len(out) == len(parts) * len(sides)
    return np.array(out)


def test_the_guard_puts_each_linear_4310_part_at_the_distance_of_its_mesh_from_each_side():
    """Else the box holds a move whose real gripper is still clear of a side."""
    model = yam_with_linear_4310()
    rng = np.random.default_rng(5)
    normals = rng.normal(size=(24, 3))
    sides = [sk.Side(name=f'side{i}', kind='surface', n=tuple(n), d=1.0) for i, n in enumerate(normals)]
    guard = sk.guard(model, sk.Box(sides=sides))
    lower = np.array([link.lower for link in model.chain.links if link.joint >= 0])
    upper = np.array([link.upper for link in model.chain.links if link.joint >= 0])
    parts = linear_4310_over_the_slide()
    worst = max(np.abs(past_the_mesh(guard, q, parts)).max() for q in rng.uniform(lower, upper, (100, 6)))
    assert worst <= 2e-6


def random_sides_guard(model: sk.ArmModel, seed: int) -> sk.Guard:
    normals = np.random.default_rng(seed).normal(size=(24, 3))
    return sk.guard(
        model,
        sk.Box(sides=[sk.Side(name=f'side{i}', kind='surface', n=tuple(n), d=1.0) for i, n in enumerate(normals)]),
    )


def random_yam_poses(model: sk.ArmModel, count: int, seed: int) -> np.ndarray:
    lower = np.array([link.lower for link in model.chain.links if link.joint >= 0])
    upper = np.array([link.upper for link in model.chain.links if link.joint >= 0])
    return np.random.default_rng(seed).uniform(lower, upper, (count, 6))


def fingers_of(parts: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    return {name: points for name, points in parts.items() if name.endswith('finger')}


@pytest.mark.parametrize('opening', [0.0, 0.37, 1.0])
def test_at_one_opening_the_guard_puts_each_linear_4310_finger_at_the_distance_of_its_mesh(opening):
    """Else a side stops a finger that the real slide keeps clear of it."""
    model = yam_with_linear_4310()
    guard = random_sides_guard(model, 9)
    fingers = fingers_of(linear_4310_mesh_vertices(opening * 0.0475))
    worst = max(np.abs(past_the_mesh(guard, q, fingers, opening)).max() for q in random_yam_poses(model, 50, 9))
    assert worst <= 2e-6


def test_over_a_grip_move_the_guard_puts_each_linear_4310_finger_at_its_lowest_mesh_on_the_move():
    model = yam_with_linear_4310()
    guard = random_sides_guard(model, 11)
    on_the_move = [linear_4310_mesh_vertices(o) for o in np.linspace(0.2, 0.8, 7) * 0.0475]
    fingers = fingers_of({part: np.vstack([at[part] for at in on_the_move]) for part in on_the_move[0]})
    move = sk.Opening(0.8, 0.2)
    worst = max(np.abs(past_the_mesh(guard, q, fingers, move)).max() for q in random_yam_poses(model, 50, 11))
    assert worst <= 2e-6


def test_a_yam_move_into_the_desk_with_closed_fingers_stops_the_closed_fingertip_at_the_desk():
    """The wrist turn puts the open end of the slide lower: every opening stops the closed fingertip 20 mm above."""
    model = yam_with_linear_4310()
    guard = sk.guard(model, sk.Box(sides=[sk.Side(name='desk', kind='surface', n=(0, 0, 1), d=0.0)], margin=0.0))
    start = np.array([0.0, 1.2, 0.9, -0.3, 0.5, 0.0])
    result = guard.clip(start, start + np.array([0.0, 0.8, 0.0, 0.0, 0.0, 0.0]), opening=0.0)
    assert result.bound_sides == ['desk']
    flange = model.base_pose @ model.chain.frames(result.q)[model.chain.find('link6')]
    closed = fingers_of(linear_4310_mesh_vertices(0.0))
    lowest = min((points @ flange[:3, :3].T + flange[:3, 3])[:, 2].min() for points in closed.values())
    assert -0.001 <= lowest <= 0.001


def tilted_down(most_tilt_deg: float) -> np.ndarray:
    """Unit directions from straight down the flange axis (-z) to a tilt of `most_tilt_deg`, all around it."""
    tilt, turn = np.meshgrid(
        np.radians(np.linspace(0, most_tilt_deg, 10)), np.linspace(0, 2 * np.pi, 36, endpoint=False)
    )
    return np.stack([np.sin(tilt) * np.cos(turn), np.sin(tilt) * np.sin(turn), -np.cos(tilt)], axis=-1).reshape(-1, 3)


def test_up_to_a_45_degree_tilt_a_side_meets_the_linear_4310_fingers_at_their_mesh():
    """A finger capsule reaches up to 31 mm past the finger mesh at these tilts, so a side must meet the hull."""
    model = yam_with_linear_4310()
    flange = model.base_pose @ model.chain.frames(YAM_START)[model.chain.find('link6')]
    toward = tilted_down(45) @ flange[:3, :3].T
    sides = [sk.Side(name=f'side{i}', kind='surface', n=tuple(-t), d=1.0) for i, t in enumerate(toward)]
    guard = sk.guard(model, sk.Box(sides=sides))
    parts = {name: points for name, points in linear_4310_over_the_slide().items() if name.endswith('finger')}
    past = past_the_mesh(guard, YAM_START, parts)
    assert past.max() <= 2e-6, f'a finger capsule reaches {past.max() * 1e3:.1f} mm past the mesh'


def test_a_yam_move_into_the_desk_stops_the_lowest_fingertip_at_the_desk():
    """With no pad allowance, the lowest fingertip stops at the desk."""
    model = yam_with_linear_4310()
    box = sk.Box(sides=[sk.Side(name='desk', kind='surface', n=(0, 0, 1), d=0.0)], margin=0.0)
    guard = sk.guard(model, box)
    start = np.array([0.0, 1.2, 0.9, -0.3, 0.0, 0.0])
    result = guard.clip(start, start + np.array([0.0, 0.8, 0.0, 0.0, 0.0, 0.0]))
    assert result.bound_sides == ['desk']
    flange = model.base_pose @ model.chain.frames(result.q)[model.chain.find('link6')]
    parts = linear_4310_over_the_slide()
    lowest = min((points @ flange[:3, :3].T + flange[:3, 3])[:, 2].min() for points in parts.values())
    assert -0.001 <= lowest <= 0.001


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
    table = sk.gripper_table('wxai_v0_follower', hulls=True)
    body = [c for c in table.capsules if c.name == 'body']
    assert outside(surface(trimesh.load(MESHES / 'wxai' / 'link_6.stl'), seed=3), body).max() <= 0.0
    for side in ('left', 'right'):
        assert outside(tool.wxai_slid(side, 'carriage', opening), body).max() <= 0.0
        finger = [c for c in table.capsules if c.name.startswith(f'{side}_finger')]
        assert {c.role for c in finger} == {'pad'}
        assert outside(tool.wxai_slid(side, 'gripper', opening), finger).max() <= 0.0


def test_the_wxai_v0_follower_capsules_cover_the_d405_and_its_mount():
    tool = fit_tool()
    table = sk.gripper_table('wxai_v0_follower', hulls=True)
    assert outside(tool.wxai_d405_mount(), [c for c in table.capsules if c.name.startswith('d405_mount')]).max() <= 0
    assert outside(tool.wxai_d405(), [c for c in table.capsules if c.name == 'd405']).max() <= 0.0


@pytest.mark.parametrize('opening', [0.0, 0.3, 0.5, 1.0])
def test_at_its_opening_a_side_meets_the_wxai_v0_follower_at_its_mesh(opening):
    """The gripper capsules reach up to 27 mm past the mesh."""
    tool = fit_tool()
    slid = [
        tool.wxai_slid(side, part, opening * tool.WXAI_TRAVEL)
        for side in ('left', 'right')
        for part in ('carriage', 'gripper')
    ]
    housing = trimesh.load(MESHES / 'wxai' / 'link_6.stl').vertices
    mesh = np.vstack([housing, tool.wxai_d405_mount(), tool.wxai_d405(), *slid])
    toward = all_around([0, 15, 30, 45, 60, 75, 90], ALONG_X)
    past = gripper_past_its_mesh(wxai_model(), WXAI_HOME, 'link_6', toward, mesh, opening)
    assert -ABOVE_THE_MESH <= past.min() and past.max() <= 1e-4


def test_only_the_fixed_base_of_the_wxai_stays_out_of_the_box_checks():
    assert {c.link for c in sk.arm_table('wxai').capsules if not c.in_planes} == {'base_link'}


def wxai_model() -> sk.ArmModel:
    urdf = (REPO / 'data' / 'wxai_follower.urdf').read_text()
    return sk.load_arm(
        urdf, sk.arm_table('wxai'), sk.gripper_table('wxai_v0_follower', hulls=True), gripper_self_pairs=True
    )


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


# The capsules of each table with no hull, as release 0.1.12 has them: name, a, b, radius, role
CAPSULES_ALONE = {
    'robotiq_2f85': [
        ('body', (0.0, -0.0026, 0.0147), (-0.0091, -0.0027, 0.0674), 0.043, 'rigid'),
        ('left_linkage', (0.0001, -0.0392, 0.0838), (0.0, -0.0355, 0.1125), 0.0404, 'pad'),
        ('left_finger', (0.0001, -0.0155, 0.1502), (-0.0001, -0.0522, 0.1241), 0.0294, 'pad'),
        ('right_linkage', (-0.0001, 0.0392, 0.0838), (0.0, 0.0355, 0.1125), 0.0404, 'pad'),
        ('right_finger', (-0.0001, 0.0155, 0.1502), (0.0001, 0.0522, 0.1241), 0.0294, 'pad'),
    ],
    'linear_4310': [
        ('body', (0.0, -0.0198, -0.0319), (0.0, 0.0203, -0.0313), 0.0504, 'rigid'),
        ('left_finger', (-0.0029, -0.0325, -0.0931), (-0.014, 0.0138, -0.0916), 0.0554, 'pad'),
        ('right_finger', (0.0025, 0.0314, -0.093), (0.0183, -0.0124, -0.0921), 0.0559, 'pad'),
    ],
    'wxai_v0_follower': [
        ('body', (0.0448, 0.0662, 0.0), (0.0452, -0.0656, 0.0), 0.0543, 'rigid'),
        ('d405_mount', (0.0448, -0.0004, 0.0461), (0.0475, 0.0086, 0.0543), 0.0432, 'rigid'),
        ('d405', (0.0513, 0.0125, 0.0569), (0.0513, -0.0125, 0.0569), 0.0265, 'rigid'),
        ('left_finger', (0.1174, 0.024, 0.0002), (0.0997, 0.0458, -0.0007), 0.0464, 'pad'),
        ('right_finger', (0.1174, -0.024, -0.0001), (0.1, -0.0453, 0.0), 0.0464, 'pad'),
    ],
}


def arm_with(gripper: sk.GripperTable) -> sk.ArmModel:
    """The arm that carries `gripper`, with the gripper in its self pairs."""
    urdf, arm = {
        'robotiq_2f85': ('fr3.urdf', 'fr3'),
        'linear_4310': ('yam.urdf', 'yam'),
        'wxai_v0_follower': ('wxai_follower.urdf', 'wxai'),
    }[gripper.gripper]
    return sk.load_arm((REPO / 'data' / urdf).read_text(), sk.arm_table(arm), gripper, gripper_self_pairs=True)


@pytest.mark.parametrize('name', ['robotiq_2f85', 'wxai_v0_follower'])
def test_a_caller_that_names_no_shape_gets_the_capsules_of_release_0_1_12(name):
    table = sk.gripper_table(name)
    assert [(c.name, c.a, c.b, c.radius, c.role) for c in table.capsules] == CAPSULES_ALONE[name]
    assert all(c.hull is None and c.hull_offsets is None for c in table.capsules)


SHAPE_FIELDS = {'name', 'a', 'b', 'radius', 'role', 'in_planes', 'hull', 'hull_offsets'}
# The sha256 of these fields of the linear_4310 table of release 0.1.12
LINEAR_4310_DIGEST = '2ebe5550a8f33707d326a6038d899323c0656dfbc55ddbaf7a31ba0b581d2704'


def test_the_linear_4310_table_is_that_of_release_0_1_12():
    table = sk.gripper_table('linear_4310')
    assert all(c.hull is not None for c in table.capsules)
    text = json.dumps([c.model_dump(include=SHAPE_FIELDS) for c in table.capsules], sort_keys=True)
    assert hashlib.sha256(text.encode()).hexdigest() == LINEAR_4310_DIGEST


@pytest.mark.parametrize('name', CAPSULES_ALONE)
def test_a_table_gives_the_shape_that_the_caller_names(name):
    assert all(c.hull is not None for c in sk.gripper_table(name, hulls=True).capsules)
    assert sk.gripper_table(name, hulls=False) == sk.gripper_table(name, hulls=True).without_hulls()


@pytest.mark.parametrize('name', CAPSULES_ALONE)
def test_a_table_without_hulls_guards_as_its_capsules_alone(name):
    table = sk.gripper_table(name, hulls=True)
    bare = table.without_hulls()
    assert [(c.name, c.a, c.b, c.radius, c.role) for c in bare.capsules] == CAPSULES_ALONE[name]
    assert all(c.hull is None and c.hull_offsets is None for c in bare.capsules)

    capsules = [
        MountedCapsule(name=part, a=a, b=b, radius=radius, role=role)
        for part, a, b, radius, role in CAPSULES_ALONE[name]
    ]
    alone = sk.GripperTable(gripper=name, mount=table.mount, capsules=capsules, self_capsules=table.self_capsules)
    sides = [
        sk.Side(name='desk', kind='surface', n=(0.0, 0.0, 1.0), d=0.0),
        sk.Side(name='front', kind='virtual', n=(-1.0, 0.0, 0.0), d=0.4),
    ]
    given, expected, hulls = (sk.guard(arm_with(t), sk.Box(sides=sides)) for t in (bare, alone, table))
    rng = np.random.default_rng(5)
    nearer = 0
    for _ in range(200):
        q, q_to = rng.uniform(-1.5, 1.5, (2, given.model.chain.joint_count))
        opening = rng.uniform()
        rows, same = given.distances(q, opening=opening), expected.distances(q, opening=opening)
        assert [(r.body, r.side, r.distance) for r in rows.planes] == [
            (r.body, r.side, r.distance) for r in same.planes
        ]
        assert [r.clearance for r in rows.pairs] == [r.clearance for r in same.pairs]
        cut, as_cut = given.clip(q, q_to, opening=opening), expected.clip(q, q_to, opening=opening)
        np.testing.assert_array_equal(cut.q, as_cut.q)
        assert cut.bound_sides == as_cut.bound_sides
        at_hulls = min(r.distance for r in hulls.distances(q, opening=opening).planes)
        nearer += min(r.distance for r in rows.planes) < at_hulls - 1e-3
    assert nearer > 0  # the capsules meet a side before the hulls do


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
