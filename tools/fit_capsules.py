"""Fit the bounded capsules of the arm and gripper tables to their collision meshes, and find the hull corners of the
gripper parts.

Run once when a mesh changes, then review and commit the tables:

    uv run --group dev python tools/fit_capsules.py

Each link or part gets one capsule, or two when two hold it in much less volume; the YAM base and the self capsules of
the linear_4310 get one for each piece of a cut mesh. The capsules of a mesh hold every vertex and a dense sample of its
surface; the capsule of a cut piece holds every vertex of it. A hull holds the convex hull corners, rounded to 1 um; a
finger hull holds the closed finger, and its offsets move it with the opening. A part that turns or slides inside one
hull has the corners of its whole travel.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import trimesh
from scipy.optimize import minimize, minimize_scalar
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
from trimesh.intersections import slice_faces_plane

ROOT = Path(__file__).resolve().parents[1]
MESHES = ROOT / 'data' / 'meshes'
TABLES = ROOT / 'python' / 'shared_kinematics'
SAMPLES = 4000  # surface points per mesh, beside its vertices
SEED = 0
GROW = 0.0005  # m of radius over the fit, so that rounding cannot uncover a point
TWO_CAPSULES_IF_BELOW = 0.75  # the part of one capsule's volume that two must stay under


@dataclass
class Fit:
    a: np.ndarray
    b: np.ndarray
    radius: float

    @property
    def volume(self) -> float:
        return np.pi * self.radius**2 * np.linalg.norm(self.b - self.a) + 4 / 3 * np.pi * self.radius**3


def distance_to_segment(points: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ab = b - a
    t = np.clip((points - a) @ ab / max(ab @ ab, 1e-18), 0.0, 1.0)
    return np.linalg.norm(points - (a + t[:, None] * ab), axis=1)


def capsule_on_line(points: np.ndarray, origin: np.ndarray, axis: np.ndarray) -> Fit:
    """The least-volume capsule whose segment lies on the line through `origin` along unit `axis`."""
    rel = points - origin
    t = rel @ axis
    rho = np.linalg.norm(rel - t[:, None] * axis, axis=1)

    def segment(radius: float) -> tuple[float, float]:
        h = np.sqrt(np.maximum(radius**2 - rho**2, 0.0))
        lo, hi = np.max(t - h), np.min(t + h)  # the segment must reach t - h and t + h of each point
        return (hi, lo) if hi <= lo else ((hi + lo) / 2, (hi + lo) / 2)

    def volume(radius: float) -> float:
        lo, hi = segment(radius)
        return np.pi * radius**2 * (hi - lo) + 4 / 3 * np.pi * radius**3

    least = rho.max()
    most = max(least * 4, np.ptp(t)) + 1e-6
    radius = minimize_scalar(volume, bounds=(least, most), method='bounded', options={'xatol': 1e-6}).x
    lo, hi = segment(radius)
    return Fit(origin + lo * axis, origin + hi * axis, radius)


def fit_one(points: np.ndarray, main: int = 0) -> Fit:
    """The least capsule from a search that starts along principal axis `main`, 0 for the longest."""
    # A capsule is convex: it holds the points when it holds the corners of their hull.
    points = points[ConvexHull(points).vertices]
    center = points.mean(axis=0)
    _, _, vt = np.linalg.svd(points - center, full_matrices=False)
    basis = np.roll(vt, -main, axis=0)  # rows: main axis, then two across it

    def unpack(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        axis = basis[0] + x[0] * basis[1] + x[1] * basis[2]
        return center + x[2] * basis[1] + x[3] * basis[2], axis / np.linalg.norm(axis)

    best = minimize(
        lambda x: capsule_on_line(points, *unpack(x)).volume,
        np.zeros(4),
        method='Nelder-Mead',
        options={'xatol': 1e-6, 'fatol': 1e-12, 'maxiter': 4000},
    )
    return capsule_on_line(points, *unpack(best.x))


def covering(fit: Fit, points: np.ndarray, grow: float = GROW) -> Fit:
    """`fit` rounded to 0.1 mm, its radius grown by `grow` past every point."""
    a, b = np.round(fit.a, 4), np.round(fit.b, 4)
    radius = np.ceil((distance_to_segment(points, a, b).max() + grow) * 1e4) / 1e4
    return Fit(a, b, float(radius))


def fit(points: np.ndarray, grow: float = GROW) -> list[Fit]:
    one = covering(fit_one(points), points, grow)
    center = points.mean(axis=0)
    main = np.linalg.svd(points - center, full_matrices=False)[2][0]
    t = (points - center) @ main
    best = [one]
    for cut in np.quantile(t, np.linspace(0.2, 0.8, 13)):
        parts = [points[t <= cut], points[t > cut]]
        if min(len(p) for p in parts) < 4:
            continue
        two = [covering(fit_one(p), p, grow) for p in parts]
        if sum(f.volume for f in two) < min(TWO_CAPSULES_IF_BELOW * one.volume, sum(f.volume for f in best)):
            best = two
    return best


def fit_parts(parts: list[np.ndarray]) -> list[Fit]:
    """One capsule for each part. The sides of a part can be near in length, so each axis starts one search."""
    return [
        min((covering(fit_one(points, main), points, YAM_GROW) for main in range(3)), key=lambda f: f.volume)
        for points in parts
    ]


def cut(mesh: trimesh.Trimesh, axis: int, at: float) -> list[trimesh.Trimesh]:
    """The pieces of `mesh` below and above `at` on `axis`. Each piece has a vertex where an edge crosses the cut."""
    normal = np.eye(3)[axis]
    pieces = [slice_faces_plane(mesh.vertices, mesh.faces, way * normal, at * normal) for way in (-1, 1)]
    return [trimesh.Trimesh(vertices, faces) for vertices, faces, *_ in pieces]


def mesh_points(mesh: trimesh.Trimesh) -> np.ndarray:
    surface, _ = trimesh.sample.sample_surface(mesh, SAMPLES, seed=SEED)
    return np.vstack([mesh.vertices, surface])


def transform(xyz, rpy) -> np.ndarray:
    t = np.eye(4)
    t[:3, :3] = Rotation.from_euler('xyz', rpy).as_matrix()
    t[:3, 3] = xyz
    return t


def turn(axis, angle) -> np.ndarray:
    t = np.eye(4)
    t[:3, :3] = Rotation.from_rotvec(np.asarray(axis, float) * angle).as_matrix()
    return t


def moved(mesh: trimesh.Trimesh, pose: np.ndarray) -> np.ndarray:
    return mesh_points(mesh) @ pose[:3, :3].T + pose[:3, 3]


# The Robotiq 2F-85 on the FR3 flange, as positronic's model grafts it: (link, parent, xyz, rpy, grip axis, mesh,
# mesh offset). A joint with a grip axis turns by grip * 0.8 rad.
GRIP_TRAVEL = 0.8
GRIP_STEPS = 11
HALF_PI = 1.5707963268


# The 2F-85 parts: the housing, and on each side the linkage and the finger.
ROBOTIQ_2F85_HOUSING = ('mount', 'base')
ROBOTIQ_2F85_LINKAGE = ('driver', 'coupler', 'spring_link')
ROBOTIQ_2F85_FINGER = ('follower', 'pad', 'silicone_pad')


def robotiq_2f85_rows(side: str, sign: int, base_yaw: float) -> list[tuple]:
    return [
        (f'{side}_driver', 'base', (0, sign * 0.0306011, 0.054904), (0, 0, base_yaw), (1, 0, 0), 'driver', None),
        (f'{side}_coupler', f'{side}_driver', (0, 0.0315, -0.0041), (0, 0, 0), None, 'coupler', None),
        (f'{side}_spring_link', 'base', (0, sign * 0.0132, 0.0609), (0, 0, base_yaw), (1, 0, 0), 'spring_link', None),
        (
            f'{side}_follower',
            f'{side}_spring_link',
            (0, 0.037, 0.044),
            (0, 0, 0),
            (-1, 0, 0),
            'follower',
            (0, 0.018, -0.0065),
        ),
        (f'{side}_pad', f'{side}_follower', (0, -0.0009, 0.00702), (0, 0, 0), None, 'pad', None),
        (f'{side}_silicone_pad', f'{side}_pad', (0, 0, 0), (0, 0, 0), None, 'silicone_pad', None),
    ]


def robotiq_2f85_poses(grip: float) -> dict[str, tuple[str, np.ndarray]]:
    """The mesh of each 2F-85 part and its pose in the flange frame at `grip` (0 open, 1 closed)."""
    mount = transform((0, 0, 0.007), (0, 0, HALF_PI))
    frames = {'mount': mount, 'base': mount @ transform((0, 0, 0.0038), (0, 0, -HALF_PI))}
    meshes = {'mount': ('base_mount', frames['mount']), 'base': ('base', frames['base'])}
    for side, sign, yaw in (('right', 1, 0.0), ('left', -1, np.pi)):
        for link, parent, xyz, rpy, axis, mesh, offset in robotiq_2f85_rows(side, sign, yaw):
            frame = frames[parent] @ transform(xyz, rpy)
            if axis is not None:
                frame = frame @ turn(axis, grip * GRIP_TRAVEL)
            frames[link] = frame
            meshes[link] = (mesh, frame @ transform(offset or (0, 0, 0), (0, 0, 0)))
    return meshes


def robotiq_2f85_parts(grip: float) -> dict[str, np.ndarray]:
    """The mesh points of each 2F-85 part in the flange frame at `grip` (0 open, 1 closed)."""
    meshes = {p.stem: trimesh.load(p) for p in (MESHES / 'robotiq_2f85').glob('*.stl')}
    return {part: moved(meshes[mesh], pose) for part, (mesh, pose) in robotiq_2f85_poses(grip).items()}


def hull_corners(meshes: list[tuple[trimesh.Trimesh, np.ndarray]]) -> list[list[float]]:
    """The corners of the convex hull of the vertices of each mesh at its pose, rounded to 1 um."""
    return corners_of(np.vstack([mesh.vertices @ pose[:3, :3].T + pose[:3, 3] for mesh, pose in meshes]))


def corners_of(points: np.ndarray) -> list[list[float]]:
    """The corners of the convex hull of `points`, rounded to 1 um."""
    return (np.round(points[ConvexHull(points).vertices], 6) + 0.0).tolist()  # + 0.0 writes -0.0 as 0.0


# The guard reads each hull corner on each tick. Without the corners that lie less than this past the hull of the
# others, the 2F-85 has about a third of its corners.
HULL_TOLERANCE = 5e-5  # m


def fewer_corners(hull: list[list[float]]) -> list[list[float]]:
    """The corners of `hull` without those that lie at most HULL_TOLERANCE past the hull of the others."""
    corners = np.array(hull)
    kept = sorted({*corners.argmin(axis=0).tolist(), *corners.argmax(axis=0).tolist()})
    while True:
        planes = ConvexHull(corners[kept]).equations
        past = (corners @ planes[:, :3].T + planes[:, 3]).max(axis=1)
        if past.max() <= HULL_TOLERANCE:
            return corners_of(corners[kept])
        kept.append(int(past.argmax()))


def offset_rows(offsets: list[np.ndarray]) -> list[dict]:
    """Rows of `hull_offsets` for `offsets` at evenly spaced openings from 0 to 1, rounded to 1 um."""
    openings = np.linspace(0.0, 1.0, len(offsets))
    return [
        {'opening': float(o), 'offset': (np.round(x, 6) + 0.0).tolist()} for o, x in zip(openings, offsets, strict=True)
    ]


def rows(
    name: str,
    link: str | None,
    fits: list[Fit],
    role: str,
    in_planes: bool,
    hull: list[list[float]] | None = None,
    hull_offsets: list[dict] | None = None,
) -> list[dict]:
    """Table rows for `fits`, each with `hull` and `hull_offsets`. A gripper row names no link: it is fixed to the
    flange of the arm."""
    return [
        {
            'name': name if len(fits) == 1 else f'{name}_{i}',
            **({'link': link} if link else {}),
            'a': [round(float(x), 4) for x in f.a],
            'b': [round(float(x), 4) for x in f.b],
            'radius': f.radius,
            'role': role,
            'in_planes': in_planes,
            **({'hull': hull} if hull is not None else {}),
            **({'hull_offsets': hull_offsets} if hull_offsets is not None else {}),
        }
        for i, f in enumerate(fits)
    ]


def fr3_capsules() -> list[dict]:
    out = []
    for k in range(8):
        points = mesh_points(trimesh.load(MESHES / 'fr3' / f'link{k}.stl'))
        # link0 is fixed to the mount, so the box does not bound it.
        out += rows(f'link{k}', f'link{k}', fit(points), 'rigid', in_planes=k >= 1)
    return out


# The pads of the 2F-85 stay parallel, so each finger moves on an arc without a turn: 57.5 mm of radius over
# GRIP_TRAVEL. Between two of these rows, the line lies at most 0.02 mm inside the arc.
ROBOTIQ_2F85_OFFSETS = 17
# The far end of the linkage, the knuckle, turns as it moves. It gets a hull that moves this share of the finger offset
# and holds each turn; the near end gets one hull over the whole travel. The two values give the least gap to the mesh
# over openings and tilts.
KNUCKLE_SHARE = 0.78
KNUCKLE_FROM_PIVOT = 0.040  # m


def robotiq_2f85_offsets(side: str) -> list[np.ndarray]:
    """How far the `side` finger is from closed, at ROBOTIQ_2F85_OFFSETS evenly spaced openings from closed to open."""
    poses = [robotiq_2f85_poses(grip)[f'{side}_follower'][1] for grip in np.linspace(1.0, 0.0, ROBOTIQ_2F85_OFFSETS)]
    assert all(np.allclose(pose[:3, :3], poses[0][:3, :3], atol=1e-9) for pose in poses)
    return [pose[:3, 3] - poses[0][:3, 3] for pose in poses]


def robotiq_2f85_vertices(side: str, part: str, grip: float) -> np.ndarray:
    mesh, pose = robotiq_2f85_poses(grip)[f'{side}_{part}']
    return trimesh.load(MESHES / 'robotiq_2f85' / f'{mesh}.stl').vertices @ pose[:3, :3].T + pose[:3, 3]


def robotiq_2f85_linkage(side: str) -> tuple[np.ndarray, np.ndarray]:
    """The vertices of the near end of the `side` linkage at each opening, and those of the knuckle at each opening,
    moved back by its offset there."""
    near, knuckle = [], []
    for grip, offset in zip(np.linspace(1.0, 0.0, ROBOTIQ_2F85_OFFSETS), robotiq_2f85_offsets(side), strict=True):
        poses = robotiq_2f85_poses(grip)
        for part in ROBOTIQ_2F85_LINKAGE:
            # The coupler is fixed to the driver, so both turn about the driver joint
            pivot = poses[f'{side}_{"driver" if part == "coupler" else part}'][1][:3, 3]
            points = robotiq_2f85_vertices(side, part, grip)
            far = np.linalg.norm((points - pivot)[:, 1:], axis=1) > KNUCKLE_FROM_PIVOT
            near.append(points[~far])
            knuckle.append(points[far] - KNUCKLE_SHARE * offset)
    return np.vstack(near), np.vstack(knuckle)


def robotiq_2f85_capsules() -> list[dict]:
    """The housing, and on each side the linkage, its knuckle and the finger, each with its hull. The knuckle and the
    finger move with the opening. They are pads: at a tilt a rigid knuckle would keep the fingers off a desk. The
    linkage is rigid at its hull; its capsule reaches 42 mm past the hull, and as a rigid part it would do the same."""
    grips = [robotiq_2f85_parts(g) for g in np.linspace(0.0, 1.0, GRIP_STEPS)]
    poses = robotiq_2f85_poses(0.0)
    housing = [
        (trimesh.load(MESHES / 'robotiq_2f85' / f'{mesh}.stl'), pose)
        for mesh, pose in (poses[part] for part in ROBOTIQ_2F85_HOUSING)
    ]
    points = np.vstack([g[p] for g in grips for p in ROBOTIQ_2F85_HOUSING])
    out = rows('body', None, fit(points), 'rigid', True, fewer_corners(hull_corners(housing)))
    for side in ('left', 'right'):
        near, knuckle = robotiq_2f85_linkage(side)
        offsets = robotiq_2f85_offsets(side)
        swept = np.vstack([knuckle + KNUCKLE_SHARE * offset for offset in offsets])
        finger = np.vstack([robotiq_2f85_vertices(side, part, 1.0) for part in ROBOTIQ_2F85_FINGER])
        capsules = {
            name: covering(fit_one(points), points)
            for name, points in (
                ('linkage', np.vstack([g[f'{side}_{p}'] for g in grips for p in ROBOTIQ_2F85_LINKAGE])),
                ('knuckle', swept),
                ('finger', np.vstack([g[f'{side}_{p}'] for g in grips for p in ROBOTIQ_2F85_FINGER])),
            )
        }
        hulls = {
            'linkage': (near, None),
            'knuckle': (knuckle, offset_rows([KNUCKLE_SHARE * offset for offset in offsets])),
            'finger': (finger, offset_rows(offsets)),
        }
        # The linkage capsule also holds the knuckle mesh
        more = {'linkage': {'role_without_hull': 'pad'}, 'knuckle': {'in_self_pairs': False}, 'finger': {}}
        for name, (vertices, moves) in hulls.items():
            hull = fewer_corners(corners_of(vertices))
            role = 'rigid' if name == 'linkage' else 'pad'
            out.append({**rows(f'{side}_{name}', None, [capsules[name]], role, True, hull, moves)[0], **more[name]})
    return out


# The YAM links and the visual origin of each mesh in its link (data/yam.urdf). The base is fixed to the mount.
YAM_LINKS = {
    'base': ((0.0374957408313106, 0.0464006377298596, 0.187501137731438), (0.0, 1.5708, 3.1415963267949)),
    'link1': ((-0.119501, -0.0464, -0.0374968), (0.0, 0.0, 0.0)),
    'link2': ((-0.0740001, -0.08025, -0.0174977), (0.0, 0.0, 0.0)),
    'link3': ((-0.0740003, -0.0813, -0.281499), (0.0, 0.0, 0.0)),
    'link4': ((-0.0140003, -0.0125, -0.0364989), (0.0, 0.0, 0.0)),
    'link5': ((0.0265, -0.0463995, 0.0375), (0.0, 0.0, 0.0)),
}
# The linear_4310 gripper on the YAM flange link6 (data/yam.urdf): the housing, and each finger as (slide joint origin,
# visual origin). A finger slides along -z of its joint frame, from 0 (closed) to LINEAR_4310_TRAVEL (open).
LINEAR_4310_HOUSING = ((-0.014, -0.0463995, 0.0731), (0.0, 0.0, 0.0))
LINEAR_4310_FINGERS = {
    'left': (
        ((-0.0238981, 0.0450619, -0.0545599), (1.570794327, -1.570792327, 3.141590654)),
        ((0.129783, 0.00999321, -0.0914614), (1.570800327, -8.000045071e-12, 1.570800327)),
    ),
    'right': (
        ((0.0238981, -0.0450619, -0.0545599), (1.570800569, 0.0, 0.0)),
        ((-0.0379932, 0.129783, 0.00133753), (-1.570800569, 0.0, 0.0)),
    ),
}
LINEAR_4310_TRAVEL = 0.0475

# The YAM grow: on a link of two capsules, the surface between the samples at the cut stays inside
YAM_GROW = 0.001

# Where the fit cuts a mesh, m in the axes of its table: the YAM base between its plate and its column, the housing
# between its wide and its round part, and each finger between its tip and its carriage
YAM_BASE_CUT = 0.02
LINEAR_4310_HOUSING_CUT = -0.027
LINEAR_4310_FINGER_CUT = -0.104


def yam_capsules() -> list[dict]:
    out = []
    for link, (xyz, rpy) in YAM_LINKS.items():
        mesh = trimesh.load(MESHES / 'yam' / f'{link}.stl')
        if link == 'base':
            plate, column = cut(mesh.apply_transform(transform(xyz, rpy)), 2, YAM_BASE_CUT)
            fits = fit_parts([piece.vertices for piece in (*cut(plate, 0, 0.0), column)])
        else:
            fits = fit(moved(mesh, transform(xyz, rpy)), YAM_GROW)
        out += rows(link, link, fits, 'rigid', in_planes=link != 'base')
    return out


def linear_4310_finger_pose(side: str, opening: float) -> np.ndarray:
    """The pose of the mesh of one linear_4310 finger in the flange frame, `opening` m from closed."""
    (joint_xyz, joint_rpy), (xyz, rpy) = LINEAR_4310_FINGERS[side]
    return transform(joint_xyz, joint_rpy) @ transform((0.0, 0.0, -opening), (0.0, 0.0, 0.0)) @ transform(xyz, rpy)


def linear_4310_finger(side: str, opening: float) -> np.ndarray:
    """The mesh points of one linear_4310 finger in the flange frame, `opening` m from closed."""
    return moved(trimesh.load(MESHES / 'linear_4310' / f'tip_{side}.stl'), linear_4310_finger_pose(side, opening))


def linear_4310_slide(side: str) -> list[dict]:
    """The hull offsets of one linear_4310 finger: closed at opening 0, and the whole slide at opening 1. The finger
    does not turn, so the line between the two is its slide."""
    closed, opened = linear_4310_finger_pose(side, 0.0), linear_4310_finger_pose(side, LINEAR_4310_TRAVEL)
    assert np.allclose(closed[:3, :3], opened[:3, :3], atol=1e-12)
    return offset_rows([np.zeros(3), opened[:3, 3] - closed[:3, 3]])


def linear_4310_capsules() -> list[dict]:
    """The housing, rigid, and each finger over the whole slide, as a pad. Each part also takes its hull; a finger hull
    holds the finger closed, and its offsets move it along the slide."""
    housing_mesh = trimesh.load(MESHES / 'linear_4310' / 'gripper.stl')
    housing_pose = transform(*LINEAR_4310_HOUSING)
    housing = moved(housing_mesh, housing_pose)
    out = rows('body', None, fit(housing), 'rigid', True, hull_corners([(housing_mesh, housing_pose)]))
    for side in LINEAR_4310_FINGERS:
        openings = np.linspace(0.0, LINEAR_4310_TRAVEL, GRIP_STEPS)
        points = np.vstack([linear_4310_finger(side, o) for o in openings])
        tip = trimesh.load(MESHES / 'linear_4310' / f'tip_{side}.stl')
        hull = hull_corners([(tip, linear_4310_finger_pose(side, 0.0))])
        out += rows(
            f'{side}_finger', None, [covering(fit_one(points), points)], 'pad', True, hull, linear_4310_slide(side)
        )
    return out


def linear_4310_self_capsules() -> list[dict]:
    """The capsules of the self pairs: two for the housing, and three for each finger over the whole slide."""
    housing = trimesh.load(MESHES / 'linear_4310' / 'gripper.stl').apply_transform(transform(*LINEAR_4310_HOUSING))
    parts = [piece.vertices for piece in cut(housing, 2, LINEAR_4310_HOUSING_CUT)]
    for side in LINEAR_4310_FINGERS:
        mesh = trimesh.load(MESHES / 'linear_4310' / f'tip_{side}.stl')
        ends = []
        for opening in (0.0, LINEAR_4310_TRAVEL):
            tip, carriage = cut(
                mesh.copy().apply_transform(linear_4310_finger_pose(side, opening)), 2, LINEAR_4310_FINGER_CUT
            )
            ends.append([tip, *cut(carriage, 0, 0.0)])
        parts += [np.vstack([closed.vertices, opened.vertices]) for closed, opened in zip(*ends, strict=True)]
    return [{'a': f.a.tolist(), 'b': f.b.tolist(), 'radius': f.radius} for f in fit_parts(parts)]


# The Trossen WidowX AI (data/wxai_follower.urdf): each link mesh sits at the origin of its link. The base is fixed to
# the mount. The wxai_v0 follower end effector on the flange link_6: the link_6 housing, the D405 camera on its mount,
# and each finger (carriage and finger) on a slide joint at WXAI_FINGERS, from 0 (closed) to WXAI_TRAVEL (open).
WXAI_LINKS = ('base_link', 'link_1', 'link_2', 'link_3', 'link_4', 'link_5')
WXAI_FINGERS = {'left': ((0.0865, 0.023, 0.0), (0.0, 1.0, 0.0)), 'right': ((0.0865, -0.023, 0.0), (0.0, -1.0, 0.0))}
WXAI_TRAVEL = 0.044
WXAI_D405_MOUNT = transform((0.012, 0.0, 0.0), (0.0, 0.0, 0.0))
# The D405 collision box of the URDF in link_6: the camera joints from the mount to camera_link, then the box origin
WXAI_D405 = (
    WXAI_D405_MOUNT
    @ transform((0.02927207801, 0.0, 0.03824951197), (0.0, 0.3490658503988659, 0.0))
    @ transform((0.01085, 0.009, 0.021), (0.0, 0.0, 0.0))
    @ transform((-0.0078, -0.009, 0.0), (0.0, 0.0, 0.0))
)
WXAI_D405_SIZE = (0.023, 0.042, 0.042)
# As on the YAM: on a part of two capsules, the surface between the samples at the cut stays inside
WXAI_GROW = 0.001


def wxai_capsules() -> list[dict]:
    out = []
    for link in WXAI_LINKS:
        points = mesh_points(trimesh.load(MESHES / 'wxai' / f'{link}.stl'))
        out += rows(link, link, fit(points, WXAI_GROW), 'rigid', in_planes=link != 'base_link')
    return out


def wxai_slide_pose(side: str, opening: float) -> np.ndarray:
    """The pose of the `side` slide of the wxai_v0 follower in the link_6 frame, `opening` m from closed."""
    origin, axis = WXAI_FINGERS[side]
    return transform(np.add(origin, np.multiply(axis, opening)), (0.0, 0.0, 0.0))


def wxai_slid(side: str, part: str, opening: float) -> np.ndarray:
    """The mesh points of `part` on the `side` slide of the wxai_v0 follower in the link_6 frame, `opening` m from
    closed."""
    return moved(trimesh.load(MESHES / 'wxai' / f'{part}_{side}.stl'), wxai_slide_pose(side, opening))


def wxai_over_slide(part: str) -> dict[str, np.ndarray]:
    """The mesh points of `part` on each slide over the whole travel."""
    openings = np.linspace(0.0, WXAI_TRAVEL, GRIP_STEPS)
    return {side: np.vstack([wxai_slid(side, part, o) for o in openings]) for side in WXAI_FINGERS}


def wxai_d405_mount() -> np.ndarray:
    return moved(trimesh.load(MESHES / 'wxai' / 'camera_mount_d405.stl'), WXAI_D405_MOUNT)


def wxai_d405() -> np.ndarray:
    return moved(trimesh.creation.box(WXAI_D405_SIZE), WXAI_D405)


def wxai_v0_follower_capsules() -> list[dict]:
    """The housing with both carriages (they slide inside it), the D405 and its mount, and each finger. Each part also
    takes its hull; a finger hull holds the finger closed, and its offsets move it along the slide."""

    def mesh(name: str) -> trimesh.Trimesh:
        return trimesh.load(MESHES / 'wxai' / f'{name}.stl')

    slides = {side: [wxai_slide_pose(side, opening) for opening in (0.0, WXAI_TRAVEL)] for side in WXAI_FINGERS}
    carriages = [(mesh(f'carriage_{side}'), pose) for side, ends in slides.items() for pose in ends]
    housing = np.vstack([mesh_points(mesh('link_6')), *wxai_over_slide('carriage').values()])
    hull = fewer_corners(hull_corners([(mesh('link_6'), np.eye(4)), *carriages]))
    out = rows('body', None, fit(housing, WXAI_GROW), 'rigid', True, hull)
    hull = fewer_corners(hull_corners([(mesh('camera_mount_d405'), WXAI_D405_MOUNT)]))
    out += rows('d405_mount', None, fit(wxai_d405_mount(), WXAI_GROW), 'rigid', True, hull)
    hull = fewer_corners(hull_corners([(trimesh.creation.box(WXAI_D405_SIZE), WXAI_D405)]))
    out += rows('d405', None, fit(wxai_d405(), WXAI_GROW), 'rigid', True, hull)
    for side, points in wxai_over_slide('gripper').items():
        closed, opened = slides[side]
        hull = fewer_corners(hull_corners([(mesh(f'gripper_{side}'), closed)]))
        offsets = offset_rows([np.zeros(3), opened[:3, 3] - closed[:3, 3]])
        out += rows(f'{side}_finger', None, fit(points, WXAI_GROW), 'pad', True, hull, offsets)
    return out


def table_text(table: dict) -> str:
    """`table` as JSON with an indent of 2, and each hull corner and each hull offset on one line."""
    lists, capsules = [], []
    for capsule in table['capsules']:
        for key in ('hull', 'hull_offsets'):
            if key in capsule:
                lists.append(capsule[key])
                capsule = {**capsule, key: f'@list {len(lists) - 1}'}
        capsules.append(capsule)
    text = json.dumps({**table, 'capsules': capsules}, indent=2)
    for i, items in enumerate(lists):
        lines = ',\n'.join(' ' * 8 + json.dumps(item) for item in items)
        text = text.replace(f'"@list {i}"', f'[\n{lines}\n      ]')
    return text + '\n'


def update(path: Path, capsules: list[dict], self_capsules: list[dict] | None = None) -> None:
    table = json.loads(path.read_text())
    table['capsules'] = capsules
    if self_capsules is not None:
        table['self_capsules'] = self_capsules
    path.write_text(table_text(table))
    print(f'{path.relative_to(ROOT)}: {len(capsules)} capsules')
    for c in capsules:
        print(f'  {c["name"]:>14} {c.get("link", "flange"):>6} r {c["radius"] * 1e3:5.1f} mm  a {c["a"]}  b {c["b"]}')


def main() -> None:
    update(TABLES / 'arms' / 'fr3.json', fr3_capsules())
    update(TABLES / 'grippers' / 'robotiq_2f85.json', robotiq_2f85_capsules())
    update(TABLES / 'arms' / 'yam.json', yam_capsules())
    update(TABLES / 'grippers' / 'linear_4310.json', linear_4310_capsules(), linear_4310_self_capsules())
    update(TABLES / 'arms' / 'wxai.json', wxai_capsules())
    update(TABLES / 'grippers' / 'wxai_v0_follower.json', wxai_v0_follower_capsules())
    for grip in (0.0, 1.0):
        parts = robotiq_2f85_parts(grip)
        tips = np.vstack([parts[f'{side}_silicone_pad'] for side in ('left', 'right')])
        print(
            f'grip {grip}: pad tips reach z {tips[:, 2].max() * 1e3:.1f} mm, y {tips[:, 1].min() * 1e3:.1f} .. '
            f'{tips[:, 1].max() * 1e3:.1f} mm'
        )


if __name__ == '__main__':
    main()
