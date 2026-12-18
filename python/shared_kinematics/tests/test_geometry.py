"""Equivalence, analytical, and edge-case tests for capsule set predicates and GJK convex-hull distance."""

import numpy as np
import pytest
import shared_kinematics as sk
from scipy.spatial.distance import cdist


def _py_segment_point_distances(points: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    d = b - a
    dd = np.einsum('ij,ij->i', d, d)
    t = np.clip(np.where(dd > 0.0, np.einsum('ij,ij->i', points - a, d) / np.where(dd > 0.0, dd, 1.0), 0.0), 0.0, 1.0)
    return np.linalg.norm(points - a - t[:, None] * d, axis=1)


def _py_segment_distances(p0: np.ndarray, p1: np.ndarray, q0: np.ndarray, q1: np.ndarray) -> np.ndarray:
    d0, d1, r = p1 - p0, q1 - q0, p0 - q0
    n = np.cross(d0, d1)
    denom = np.einsum('ij,ij->i', n, n)
    skew = denom > 0.0
    safe = np.where(skew, denom, 1.0)
    s = np.clip(np.where(skew, np.einsum('ij,ij->i', n, np.cross(d1, r)) / safe, 0.0), 0.0, 1.0)
    t = np.clip(np.where(skew, np.einsum('ij,ij->i', n, np.cross(d0, r)) / safe, 0.0), 0.0, 1.0)
    inside = np.linalg.norm(r + d0 * s[:, None] - d1 * t[:, None], axis=1)
    ends = (
        _py_segment_point_distances(p0, q0, q1),
        _py_segment_point_distances(p1, q0, q1),
        _py_segment_point_distances(q0, p0, p1),
        _py_segment_point_distances(q1, p0, p1),
    )
    return np.minimum(inside, np.min(ends, axis=0))


def _py_touching(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    touches = np.zeros(len(first), dtype=bool)
    if len(first) == 0 or len(second) == 0:
        return touches
    centers = [(c[:, :3] + c[:, 3:6]) / 2 for c in (first, second)]
    bounds = [np.linalg.norm(c[:, 3:6] - c[:, :3], axis=1) / 2 + c[:, 6] for c in (first, second)]
    i, j = np.nonzero(cdist(centers[0], centers[1]) < bounds[0][:, None] + bounds[1][None, :] + 1e-12)
    gaps = _py_segment_distances(first[i, :3], first[i, 3:6], second[j, :3], second[j, 3:6])
    touches[i[gaps < first[i, 6] + second[j, 6]]] = True
    return touches


def _py_lies_inside(inner: np.ndarray, outer: np.ndarray) -> bool:
    if len(inner) == 0:
        return True
    if len(outer) == 0:
        return False
    inner_max = np.max(np.abs(inner), axis=1)[:, None]
    outer_max = np.max(np.abs(outer), axis=1)[None, :]
    roundoff = 1e-12 * np.maximum(inner_max, outer_max)
    room = outer[None, :, 6] - inner[:, 6, None] + roundoff
    a, b = outer[None, :, :3], outer[None, :, 3:6]
    d = b - a
    dd = np.sum(d * d, axis=2)

    def dists(pts: np.ndarray) -> np.ndarray:
        along = np.sum((pts[:, None, :] - a) * d, axis=2)
        t = np.clip(np.where(dd > 0.0, along / np.where(dd > 0.0, dd, 1.0), 0.0), 0.0, 1.0)
        return np.linalg.norm(pts[:, None, :] - a - t[..., None] * d, axis=2)

    ends_in = (dists(inner[:, :3]) <= room) & (dists(inner[:, 3:6]) <= room)
    return bool(np.all(np.any(ends_in, axis=1)))


def _py_nearest_on_triangle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
    ab, ac = b - a, c - a
    d1, d2 = -ab @ a, -ac @ a
    if d1 <= 0 and d2 <= 0:
        return a, [a]
    d3, d4 = -ab @ b, -ac @ b
    if d3 >= 0 and d4 <= d3:
        return b, [b]
    vc = d1 * d4 - d3 * d2
    if vc <= 0 and d1 >= 0 and d3 <= 0:
        return a + d1 / (d1 - d3) * ab, [a, b]
    d5, d6 = -ab @ c, -ac @ c
    if d6 >= 0 and d5 <= d6:
        return c, [c]
    vb = d5 * d2 - d1 * d6
    if vb <= 0 and d2 >= 0 and d6 <= 0:
        return a + d2 / (d2 - d6) * ac, [a, c]
    va = d3 * d6 - d5 * d4
    if va <= 0 and d4 - d3 >= 0 and d5 - d6 >= 0:
        return b + (d4 - d3) / ((d4 - d3) + (d5 - d6)) * (c - b), [b, c]
    total = va + vb + vc
    return a + ab * (vb / total) + ac * (vc / total), [a, b, c]


def _py_nearest_on_simplex(points: list[np.ndarray]) -> tuple[np.ndarray, list[np.ndarray]]:
    if len(points) == 1:
        return points[0], points
    if len(points) == 2:
        a, b = points
        ab = b - a
        t = float(np.clip(-(a @ ab) / max(ab @ ab, 1e-300), 0.0, 1.0))
        return a + t * ab, [a] if t == 0.0 else [b] if t == 1.0 else points
    if len(points) == 3:
        return _py_nearest_on_triangle(*points)
    faces = []
    is_flat = False
    for k in range(4):
        face = [p for i, p in enumerate(points) if i != k]
        normal = np.cross(face[1] - face[0], face[2] - face[0])
        to_corner = points[k] - face[0]
        corner_side = float(normal @ to_corner)
        if abs(corner_side) <= 1e-12 * np.linalg.norm(normal) * np.linalg.norm(to_corner):
            is_flat = True
        faces.append((face, normal, corner_side))
    best: tuple[np.ndarray, list[np.ndarray]] | None = None
    for face, normal, corner_side in faces:
        if is_flat or (normal @ -face[0]) * corner_side < 0:
            found = _py_nearest_on_triangle(*face)
            if best is None or found[0] @ found[0] < best[0] @ best[0]:
                best = found
    return (np.zeros(3), points) if best is None else best


def _py_hull_distance(first: np.ndarray, second: np.ndarray) -> float:
    v = first[0] - second[0]
    if v @ v == 0.0:
        return 0.0
    simplex: list[np.ndarray] = [v]
    for _ in range(128):
        w = first[np.argmin(first @ v)] - second[np.argmax(second @ v)]
        v_sq = float(v @ v)
        if v_sq - float(v @ w) <= 1e-12 * v_sq or any(np.array_equal(w, p) for p in simplex):
            break
        v, simplex = _py_nearest_on_simplex([*simplex, w])
        max_sq = max(float(p @ p) for p in simplex)
        if float(v @ v) <= 1e-24 * max_sq or len(simplex) == 4:
            return 0.0
    return float(np.sqrt(v @ v))


@pytest.mark.parametrize('scale', [1e-4, 1e-2, 1.0, 1e2])
def test_capsules_touching_and_overlap_match_python_reference(scale: float):
    rng = np.random.default_rng(10)
    for _ in range(40):
        n = int(rng.integers(0, 25))
        m = int(rng.integers(0, 25))
        first = np.column_stack([scale * rng.uniform(-1.0, 1.0, (n, 6)), scale * rng.uniform(0.01, 0.2, n)])
        second = np.column_stack([scale * rng.uniform(-1.0, 1.0, (m, 6)), scale * rng.uniform(0.01, 0.2, m)])
        if n > 2:
            first[0, 3:6] = first[0, :3]  # point capsule
        if m > 2:
            second[0, 3:6] = second[0, :3]
        expected = _py_touching(first, second)
        got = sk.capsules_touching(first, second)
        assert got.dtype == np.bool_
        assert np.array_equal(got, expected)
        assert sk.capsules_overlap(first, second) == bool(np.any(expected))


def test_nearly_parallel_crossing_and_grazing_capsules():
    c1 = np.array([[0.0, 0.0, 0.0, 1000.0, 0.0, 0.0, 1e-6]])
    c2 = np.array([[0.0, -3e-6, 0.0, 1000.0, 3e-6, 0.0, 1e-6]])
    assert sk.capsules_overlap(c1, c2) is True

    # Grazing collinear pair right below sum of radii.
    rng = np.random.default_rng(7)
    for _ in range(200):
        direction = rng.normal(size=3)
        direction /= np.linalg.norm(direction)
        p0 = rng.uniform(-1.0, 1.0, 3)
        p1 = p0 + 0.7 * direction
        r = 0.05
        q0 = p1 + (2.0 * r - 1e-13) * direction
        q1 = q0 + 0.6 * direction
        assert sk.capsules_overlap(np.array([[*p0, *p1, r]]), np.array([[*q0, *q1, r]])) is True


def test_geometry_accepts_non_contiguous_fortran_readonly_float32_and_empty_inputs():
    a = np.array([[0, 0, 0, 1, 0, 0, 0.05], [5, 0, 0, 6, 0, 0, 0.05], [0, 0, 0, 1, 0, 0, 0.05]], dtype=np.float32)
    b = np.asfortranarray([[0.5, 0.08, 0, 0.5, 0.08, 0, 0.05]], dtype=np.float64)
    b.flags.writeable = False
    sliced = a[::2]  # non-contiguous float32
    assert np.array_equal(sk.capsules_touching(sliced, b), np.array([True, True]))
    assert sk.capsules_overlap(sliced, b) is True
    assert sk.capsules_lie_inside(sliced, a) is True

    empty = np.empty((0, 7), dtype=np.float64)
    assert np.array_equal(sk.capsules_touching(empty, b), np.array([], dtype=bool))
    assert np.array_equal(sk.capsules_touching(b, empty), np.array([False]))
    assert sk.capsules_overlap(empty, b) is False
    assert sk.capsules_lie_inside(empty, empty) is True
    assert sk.capsules_lie_inside(b, empty) is False

    pts_a = np.asfortranarray([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float32)
    pts_b = np.array([[0.0, 2.0, 0.0], [9.0, 9.0, 9.0], [1.0, 2.0, 0.0]], dtype=np.float64)[::2]
    pts_b.flags.writeable = False
    assert abs(sk.hull_distance(pts_a, pts_b) - 2.0) < 1e-6


@pytest.mark.parametrize('scale', [1e-6, 1e-3, 1.0, 1e3])
def test_capsules_lie_inside_matches_python_reference(scale: float):
    rng = np.random.default_rng(20)
    for _ in range(60):
        a = scale * rng.uniform(-1.0, 1.0, (8, 3))
        b = scale * rng.uniform(-1.0, 1.0, (8, 3))
        r = scale * rng.uniform(0.05, 0.15, 8)
        outer = np.column_stack([a, b, r])
        t0 = rng.uniform(0.0, 1.0, (6, 1))
        t1 = rng.uniform(0.0, 1.0, (6, 1))
        idx = rng.integers(0, len(outer), size=6)
        ia = outer[idx, :3] + t0 * (outer[idx, 3:6] - outer[idx, :3])
        ib = outer[idx, :3] + t1 * (outer[idx, 3:6] - outer[idx, :3])
        jitter = scale * rng.normal(0.0, 0.02, (6, 3))
        ir = outer[idx, 6] * rng.uniform(0.5, 1.05, 6)
        inner = np.column_stack([ia + jitter, ib, ir])
        assert sk.capsules_lie_inside(inner, outer) == _py_lies_inside(inner, outer)
        assert sk.capsules_lie_inside(outer, outer) is True

    # An unrelated distant outer capsule does not loosen containment.
    outer_with_far = np.array([[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.1], [1e6, 0.0, 0.0, 1e6 + 1.0, 0.0, 0.0, 0.1]])
    assert sk.capsules_lie_inside(np.array([[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.1000005]]), outer_with_far) is False


@pytest.mark.parametrize('scale', [1e-9, 1e-6, 1.0, 1e3])
def test_hull_distance_analytical_across_scales_and_vertex_orders(scale: float):
    corners = np.array([[x, y, z] for x in (0.0, scale) for y in (0.0, scale) for z in (0.0, scale)])
    sep = corners + np.array([1.5 * scale, 0.0, 0.0])
    assert abs(sk.hull_distance(corners, sep) - 0.5 * scale) <= 1e-9 * scale
    assert abs(sk.hull_distance(sep, corners) - 0.5 * scale) <= 1e-9 * scale
    assert sk.hull_distance(corners, corners + np.array([0.5 * scale, 0.0, 0.0])) == 0.0
    assert sk.hull_distance(corners, corners + scale) == 0.0

    # Vertex-order invariance on sub-micron segments.
    origin = np.array([[0.0, 0.0, 0.0]])
    fwd = np.array([[5e-7, 0.0, 0.0], [-1e-7, 0.0, 0.0]])
    assert sk.hull_distance(fwd, origin) == 0.0
    assert sk.hull_distance(fwd[::-1], origin) == 0.0


def test_hull_distance_matches_python_reference_across_random_hulls():
    rng = np.random.default_rng(30)
    for _ in range(200):
        n = int(rng.integers(1, 50))
        m = int(rng.integers(1, 50))
        offset = rng.uniform(-0.5, 0.5, 3)
        first = rng.normal(0.0, 0.2, (n, 3))
        second = rng.normal(0.0, 0.2, (m, 3)) + offset
        expected = _py_hull_distance(first, second)
        got = sk.hull_distance(first, second)
        assert abs(got - expected) <= 1e-9, (got, expected)
        assert abs(sk.hull_distance(second, first) - got) <= 1e-9


def test_geometry_input_validation():
    good_cap = np.array([[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.05]])
    empty_cap = np.empty((0, 7))
    bad_neg = np.array([[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, -0.01]])
    bad_nan = np.array([[np.nan, 0.0, 0.0, 1.0, 0.0, 0.0, 0.05]])

    for fn in (sk.capsules_overlap, sk.capsules_touching, sk.capsules_lie_inside):
        for bad_shape in (np.zeros((2, 6)), np.zeros((0, 6)), np.zeros(7), np.zeros((1, 1, 7)), np.array(1.0)):
            with pytest.raises(ValueError, match=r'\(N, 7\)'):
                fn(bad_shape, good_cap)
            with pytest.raises(ValueError, match=r'\(N, 7\)'):
                fn(good_cap, bad_shape)
        with pytest.raises(ValueError, match='negative capsule radius'):
            fn(bad_neg, good_cap)
        with pytest.raises(ValueError, match='negative capsule radius'):
            fn(empty_cap, bad_neg)
        with pytest.raises(ValueError, match='not finite'):
            fn(bad_nan, good_cap)
        with pytest.raises(ValueError, match='not finite'):
            fn(good_cap, bad_nan)

    good_pts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    for bad_shape in (np.zeros((2, 2)), np.zeros((0, 2)), np.zeros(3), np.zeros((1, 1, 3))):
        with pytest.raises(ValueError, match=r'\(N, 3\)'):
            sk.hull_distance(bad_shape, good_pts)
        with pytest.raises(ValueError, match=r'\(N, 3\)'):
            sk.hull_distance(good_pts, bad_shape)
    with pytest.raises(ValueError, match='no points'):
        sk.hull_distance(np.zeros((0, 3)), good_pts)
    with pytest.raises(ValueError, match='no points'):
        sk.hull_distance(good_pts, np.zeros((0, 3)))
    with pytest.raises(ValueError, match='not finite'):
        sk.hull_distance(np.array([[np.inf, 0.0, 0.0]]), good_pts)
    with pytest.raises(ValueError, match='not finite'):
        sk.hull_distance(good_pts, np.array([[0.0, np.nan, 0.0]]))
