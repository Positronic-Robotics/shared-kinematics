import importlib.util
import sys

import numpy as np
import pytest
import shared_kinematics as sk
from conftest import REPO

SAMPLES = 2000
# A made-up six-joint arm: a, d, alpha, theta of each joint, with offsets that the two conventions read apart
DH = np.array([
    [0.05, 0.30, -np.pi / 2, 0.1],
    [0.40, 0.00, 0.0, -np.pi / 2],
    [0.03, 0.02, -np.pi / 2, 0.2],
    [0.00, 0.35, np.pi / 2, 0.0],
    [0.00, 0.00, -np.pi / 2, 0.3],
    [0.00, 0.10, 0.0, -0.4],
])


def tool():
    spec = importlib.util.spec_from_file_location('dh_urdf', REPO / 'tools' / 'dh_urdf.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


dh_urdf = tool()


def rot(axis: int, angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    m = {0: [[1, 0, 0], [0, c, -s], [0, s, c]], 2: [[c, -s, 0], [s, c, 0], [0, 0, 1]]}[axis]
    t = np.eye(4)
    t[:3, :3] = m
    return t


def move(x: float, z: float) -> np.ndarray:
    t = np.eye(4)
    t[0, 3], t[2, 3] = x, z
    return t


def flange(q: np.ndarray, convention: dh_urdf.Convention) -> np.ndarray:
    """The flange frame of `DH` at `q`, as the vendor model computes it."""
    t = np.eye(4)
    for (a, d, alpha, theta), angle in zip(DH, q, strict=True):
        if convention is dh_urdf.Convention.STANDARD:
            t = t @ rot(2, theta + angle) @ move(0, d) @ move(a, 0) @ rot(0, alpha)
        else:
            t = t @ rot(0, alpha) @ move(a, 0) @ rot(2, theta + angle) @ move(0, d)
    return t


def jacobian(q: np.ndarray, convention: dh_urdf.Convention, step: float = 1e-5) -> np.ndarray:
    """The flange Jacobian of `DH` at `q` from central differences of `flange`."""
    out = np.zeros((6, len(q)))
    for j in range(len(q)):
        dq = np.zeros(len(q))
        dq[j] = step
        plus, minus = flange(q + dq, convention), flange(q - dq, convention)
        out[:3, j] = (plus[:3, 3] - minus[:3, 3]) / (2 * step)
        spin = (plus[:3, :3] - minus[:3, :3]) / (2 * step) @ flange(q, convention)[:3, :3].T
        out[3:, j] = [spin[2, 1], spin[0, 2], spin[1, 0]]
    return out


def quat_xyzw(r: np.ndarray) -> np.ndarray:
    w = np.sqrt(max(1e-12, 1 + np.trace(r))) / 2
    return np.array([(r[2, 1] - r[1, 2]) / (4 * w), (r[0, 2] - r[2, 0]) / (4 * w), (r[1, 0] - r[0, 1]) / (4 * w), w])


@pytest.fixture(scope='module', params=list(dh_urdf.Convention))
def samples(request) -> tuple[dh_urdf.Convention, dict[str, np.ndarray]]:
    rng = np.random.default_rng(7)
    q = rng.uniform(-np.pi, np.pi, (SAMPLES, len(DH)))
    frames = [flange(x, request.param) for x in q]
    return request.param, {
        'dh': DH,
        'q': q,
        'position': np.array([f[:3, 3] for f in frames]),
        'quat_xyzw': np.array([quat_xyzw(f[:3, :3]) for f in frames]),
        'jacobian': np.array([jacobian(x, request.param) for x in q]),
    }


def test_the_urdf_of_the_samples_convention_matches_their_fk_and_jacobian_at_2000_joint_sets(samples):
    convention, data = samples
    errors = dh_urdf.compare(dh_urdf.urdf(DH, convention, 'arm'), data)
    print(f'{convention}: {errors}')
    assert errors.in_tolerance, errors


def test_the_urdf_of_the_other_convention_misses_the_samples_by_more_than_1_mm(samples):
    convention, data = samples
    other = next(c for c in dh_urdf.Convention if c is not convention)
    errors = dh_urdf.compare(dh_urdf.urdf(DH, other, 'arm'), data)
    assert errors.position_mm > 1.0


def test_the_tool_writes_the_urdf_of_the_convention_in_tolerance(samples, tmp_path, monkeypatch, capsys):
    convention, data = samples
    np.savez(tmp_path / 'samples.npz', **data)
    out = tmp_path / 'arm.urdf'
    monkeypatch.setattr(sys, 'argv', ['dh_urdf', str(tmp_path / 'samples.npz'), '--name', 'arm', '--out', str(out)])
    dh_urdf.main()
    assert out.read_text() == dh_urdf.urdf(DH, convention, 'arm')
    assert f'{convention}: {SAMPLES} samples' in capsys.readouterr().out


def test_the_tool_exits_with_an_error_when_no_convention_is_in_tolerance(samples, tmp_path, monkeypatch):
    _, data = samples
    shifted = {**data, 'position': data['position'] + [0.0, 0.0, 0.001]}
    np.savez(tmp_path / 'samples.npz', **shifted)
    out = tmp_path / 'arm.urdf'
    monkeypatch.setattr(sys, 'argv', ['dh_urdf', str(tmp_path / 'samples.npz'), '--name', 'arm', '--out', str(out)])
    with pytest.raises(SystemExit, match='no DH convention is in tolerance'):
        dh_urdf.main()
    assert not out.exists()


def test_a_joint_with_limits_is_revolute_and_a_joint_with_none_is_continuous():
    lower = [-1.0, -np.inf, -2.0, -np.inf, -np.inf, -np.inf]
    upper = [1.0, np.inf, 2.0, np.inf, np.inf, np.inf]
    text = dh_urdf.urdf(DH, dh_urdf.Convention.STANDARD, 'arm', lower, upper)
    chain = sk.chain_from_urdf(text, [f'joint{i}' for i in range(1, 7)])
    joints = sorted((link for link in chain.links if link.joint >= 0), key=lambda link: link.joint)
    assert [link.lower for link in joints] == lower
    assert [link.upper for link in joints] == upper


@pytest.mark.parametrize('rpy', [(0.3, -0.7, 2.1), (0.0, np.pi / 2, 0.4), (1.2, -np.pi / 2, 0.0), (np.pi, 0.0, 0.0)])
def test_rpy_of_gives_back_the_rotation_of_a_urdf_origin(rpy):
    origin = sk.urdf.origin_matrix([0.0, 0.0, 0.0], rpy)
    np.testing.assert_allclose(sk.urdf.origin_matrix([0.0, 0.0, 0.0], dh_urdf.rpy_of(origin)), origin, atol=1e-12)


@pytest.mark.parametrize('key', ['position', 'quat_xyzw', 'jacobian'])
def test_a_non_finite_sample_puts_the_urdf_out_of_tolerance(samples, key):
    convention, data = samples
    broken = {**data, key: data[key].copy()}
    broken[key][5] = np.nan
    errors = dh_urdf.compare(dh_urdf.urdf(DH, convention, 'arm'), broken)
    assert not errors.in_tolerance


def test_the_tool_exits_with_an_error_on_a_file_with_no_samples(samples, tmp_path, monkeypatch):
    _, data = samples
    empty = {key: value if key == 'dh' else value[:0] for key, value in data.items()}
    np.savez(tmp_path / 'samples.npz', **empty)
    out = tmp_path / 'arm.urdf'
    monkeypatch.setattr(sys, 'argv', ['dh_urdf', str(tmp_path / 'samples.npz'), '--name', 'arm', '--out', str(out)])
    with pytest.raises(SystemExit, match='no samples'):
        dh_urdf.main()
    assert not out.exists()
