"""Fit the bounded capsules of the arm and gripper tables to their collision meshes.

Run once when a mesh changes, then review and commit the tables:

    uv run --group dev python tools/fit_capsules.py

Each link or part gets one capsule, or two when two hold it in much less volume. A fitted capsule holds every mesh
vertex and a dense sample of the mesh surface; the tests check it again.
"""

import itertools
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import trimesh
from scipy.optimize import minimize, minimize_scalar
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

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


def fit_one(points: np.ndarray) -> Fit:
    # A capsule is convex: it holds the points when it holds the corners of their hull.
    points = points[ConvexHull(points).vertices]
    center = points.mean(axis=0)
    _, _, vt = np.linalg.svd(points - center, full_matrices=False)
    basis = vt  # rows: main axis, then two across it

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


# The 2F-85 parts by role: the housing keeps the margin; the linkage and the finger of each side may pass a desk.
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


def robotiq_2f85_parts(grip: float) -> dict[str, np.ndarray]:
    """The mesh points of each 2F-85 part in the flange frame at `grip` (0 open, 1 closed)."""
    meshes = {p.stem: trimesh.load(p) for p in (MESHES / 'robotiq_2f85').glob('*.stl')}
    mount = transform((0, 0, 0.007), (0, 0, HALF_PI))
    poses = {'mount': mount, 'base': mount @ transform((0, 0, 0.0038), (0, 0, -HALF_PI))}
    points = {'mount': moved(meshes['base_mount'], poses['mount']), 'base': moved(meshes['base'], poses['base'])}
    for side, sign, yaw in (('right', 1, 0.0), ('left', -1, np.pi)):
        for link, parent, xyz, rpy, axis, mesh, offset in robotiq_2f85_rows(side, sign, yaw):
            pose = poses[parent] @ transform(xyz, rpy)
            if axis is not None:
                pose = pose @ turn(axis, grip * GRIP_TRAVEL)
            poses[link] = pose
            points[link] = moved(meshes[mesh], pose @ transform(offset or (0, 0, 0), (0, 0, 0)))
    return points


def rows(name: str, link: str | None, fits: list[Fit], role: str, in_planes: bool, numbered: bool = True) -> list[dict]:
    """Table rows for `fits`. A gripper row names no link: it is fixed to the flange of the arm. With `numbered`, the
    rows of two or more fits are `<name>_<i>`; else each row is `name`."""
    return [
        {
            'name': name if len(fits) == 1 or not numbered else f'{name}_{i}',
            **({'link': link} if link else {}),
            'a': [round(float(x), 4) for x in f.a],
            'b': [round(float(x), 4) for x in f.b],
            'radius': f.radius,
            'role': role,
            'in_planes': in_planes,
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


def robotiq_2f85_capsules() -> list[dict]:
    """The housing, rigid; and on each side the linkage and the finger, which bend against a desk, as pads."""
    grips = [robotiq_2f85_parts(g) for g in np.linspace(0.0, 1.0, GRIP_STEPS)]
    out = rows('body', None, fit(np.vstack([g[p] for g in grips for p in ROBOTIQ_2F85_HOUSING])), 'rigid', True)
    for side in ('left', 'right'):
        for name, parts in (('linkage', ROBOTIQ_2F85_LINKAGE), ('finger', ROBOTIQ_2F85_FINGER)):
            points = np.vstack([g[f'{side}_{p}'] for g in grips for p in parts])
            out += rows(f'{side}_{name}', None, [covering(fit_one(points), points)], 'pad', True)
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
# The finger narrows toward its tip: one capsule per height band keeps it close at a tilt. The cuts are z in the
# flange axes, m.
LINEAR_4310_FINGER_CUTS = (-0.115, -0.085)
# The housing is a column on a plate that is wider than the column, with its top face at z -0.045. One capsule holds
# the column, and one each strip of the plate, cut at x; in the flange axes, m. The strips meet edge to edge, so the
# fit cuts the mesh, not its points: each capsule then holds all of the surface up to its cuts.
LINEAR_4310_PLATE_TOP = -0.0445
LINEAR_4310_PLATE_CUTS = (-0.0162, 0.0, 0.0162)

# The YAM grow: on a link of two capsules, the surface between the samples at the cut stays inside
YAM_GROW = 0.001


def yam_capsules() -> list[dict]:
    out = []
    for link, (xyz, rpy) in YAM_LINKS.items():
        points = moved(trimesh.load(MESHES / 'yam' / f'{link}.stl'), transform(xyz, rpy))
        out += rows(link, link, fit(points, YAM_GROW), 'rigid', in_planes=link != 'base')
    return out


def slabs(points: np.ndarray, axis: int, cuts: tuple[float, ...]) -> list[np.ndarray]:
    """`points` cut across `axis` at `cuts` (m, ascending). A point on a cut goes to both slabs."""
    edges = (-np.inf, *cuts, np.inf)
    return [points[(points[:, axis] >= lo) & (points[:, axis] <= hi)] for lo, hi in itertools.pairwise(edges)]


def mesh_slabs(mesh: trimesh.Trimesh, axis: int, cuts: tuple[float, ...]) -> list[trimesh.Trimesh]:
    """The parts of `mesh` between each two cuts across `axis` (m, ascending). A cut splits each face that crosses it,
    so the vertices of a part hold all of its surface in their hull."""
    normal = np.eye(3)[axis]

    def keep(part: trimesh.Trimesh, side: np.ndarray, at: float) -> trimesh.Trimesh:
        vertices, faces = trimesh.intersections.slice_faces_plane(part.vertices, part.faces, side, normal * at)[:2]
        return trimesh.Trimesh(vertices, faces, process=False)

    parts = []
    for lo, hi in itertools.pairwise((-np.inf, *cuts, np.inf)):
        part = mesh
        if lo > -np.inf:
            part = keep(part, normal, lo)
        if hi < np.inf:
            part = keep(part, -normal, hi)
        parts.append(part)
    return parts


def linear_4310_finger(side: str, opening: float) -> np.ndarray:
    """The mesh points of one linear_4310 finger in the flange frame, `opening` m from closed."""
    (joint_xyz, joint_rpy), (xyz, rpy) = LINEAR_4310_FINGERS[side]
    pose = transform(joint_xyz, joint_rpy) @ transform((0.0, 0.0, -opening), (0.0, 0.0, 0.0)) @ transform(xyz, rpy)
    return moved(trimesh.load(MESHES / 'linear_4310' / f'tip_{side}.stl'), pose)


def linear_4310_capsules() -> list[dict]:
    housing = trimesh.load(MESHES / 'linear_4310' / 'gripper.stl').apply_transform(transform(*LINEAR_4310_HOUSING))
    plate, column = mesh_slabs(housing, 2, (LINEAR_4310_PLATE_TOP,))
    parts = [mesh_points(part) for part in (column, *mesh_slabs(plate, 0, LINEAR_4310_PLATE_CUTS))]
    out = rows('body', None, [covering(fit_one(part), part) for part in parts], 'rigid', True, numbered=False)
    for side in LINEAR_4310_FINGERS:
        openings = np.linspace(0.0, LINEAR_4310_TRAVEL, GRIP_STEPS)
        points = np.vstack([linear_4310_finger(side, o) for o in openings])
        bands = [covering(fit_one(band), band) for band in slabs(points, 2, LINEAR_4310_FINGER_CUTS)]
        out += rows(f'{side}_finger', None, bands, 'pad', True, numbered=False)
    return out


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


def wxai_slid(side: str, part: str, opening: float) -> np.ndarray:
    """The mesh points of `part` on the `side` slide of the wxai_v0 follower in the link_6 frame, `opening` m from
    closed."""
    origin, axis = WXAI_FINGERS[side]
    pose = transform(np.add(origin, np.multiply(axis, opening)), (0.0, 0.0, 0.0))
    return moved(trimesh.load(MESHES / 'wxai' / f'{part}_{side}.stl'), pose)


def wxai_over_slide(part: str) -> dict[str, np.ndarray]:
    """The mesh points of `part` on each slide over the whole travel."""
    openings = np.linspace(0.0, WXAI_TRAVEL, GRIP_STEPS)
    return {side: np.vstack([wxai_slid(side, part, o) for o in openings]) for side in WXAI_FINGERS}


def wxai_d405_mount() -> np.ndarray:
    return moved(trimesh.load(MESHES / 'wxai' / 'camera_mount_d405.stl'), WXAI_D405_MOUNT)


def wxai_d405() -> np.ndarray:
    return moved(trimesh.creation.box(WXAI_D405_SIZE), WXAI_D405)


def wxai_v0_follower_capsules() -> list[dict]:
    """The housing with both carriages (they slide inside it), the D405 and its mount, and each finger."""
    housing = mesh_points(trimesh.load(MESHES / 'wxai' / 'link_6.stl'))
    body = np.vstack([housing, *wxai_over_slide('carriage').values()])
    out = rows('body', None, fit(body, WXAI_GROW), 'rigid', True)
    out += rows('d405_mount', None, fit(wxai_d405_mount(), WXAI_GROW), 'rigid', True)
    out += rows('d405', None, fit(wxai_d405(), WXAI_GROW), 'rigid', True)
    for side, points in wxai_over_slide('gripper').items():
        out += rows(f'{side}_finger', None, fit(points, WXAI_GROW), 'pad', True)
    return out


def update(path: Path, capsules: list[dict]) -> None:
    table = json.loads(path.read_text())
    table['capsules'] = capsules
    path.write_text(json.dumps(table, indent=2) + '\n')
    print(f'{path.relative_to(ROOT)}: {len(capsules)} capsules')
    for c in capsules:
        print(f'  {c["name"]:>14} {c.get("link", "flange"):>6} r {c["radius"] * 1e3:5.1f} mm  a {c["a"]}  b {c["b"]}')


def main() -> None:
    update(TABLES / 'arms' / 'fr3.json', fr3_capsules())
    update(TABLES / 'grippers' / 'robotiq_2f85.json', robotiq_2f85_capsules())
    update(TABLES / 'arms' / 'yam.json', yam_capsules())
    update(TABLES / 'grippers' / 'linear_4310.json', linear_4310_capsules())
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
