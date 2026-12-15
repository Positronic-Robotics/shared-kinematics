"""Write the URDF of an arm from its DH table, and check it against FK and Jacobian samples of the vendor model.

Each DH row holds `a`, `d`, `alpha` and `theta` of one joint, in metres and radians. Each joint turns about z.

- standard: the frame of joint i is the frame of joint i-1 times Rz(theta + q) Tz(d) Tx(a) Rx(alpha).
- modified: the frame of joint i is the frame of joint i-1 times Rx(alpha) Tx(a) Rz(theta + q) Tz(d).

In both conventions the flange is the frame of the last joint.

The sample file is an `.npz` with `dh` (one row of a, d, alpha, theta per joint), `q` (n x joints), `position`
(n x 3, m) and `quat_xyzw` (n x 4) of the flange in the base frame, and `jacobian` (n x 6 x joints: the rows vx, vy,
vz, wx, wy, wz of the flange origin). The tool checks the URDF of each convention against the samples, prints the
worst errors, and writes the URDF that is in tolerance:

    python tools/dh_urdf.py samples.npz --name cron --out data/cron.urdf
"""

import argparse
import enum
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import shared_kinematics as sk

POSITION_TOL_MM = 0.1
ROTATION_TOL_DEG = 0.01
JACOBIAN_TOL = 1e-6


class Convention(enum.StrEnum):
    STANDARD = 'standard'
    MODIFIED = 'modified'


@dataclass(frozen=True)
class Errors:
    """The worst error of a URDF over the samples."""

    position_mm: float
    rotation_deg: float
    # The Frobenius norm of the Jacobian difference over the norm of the sample Jacobian
    jacobian: float

    @property
    def in_tolerance(self) -> bool:
        return (
            self.position_mm <= POSITION_TOL_MM
            and self.rotation_deg <= ROTATION_TOL_DEG
            and self.jacobian <= JACOBIAN_TOL
        )


def _turn(axis: int, angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    i, j = [(1, 2), (2, 0), (0, 1)][axis]
    t = np.eye(4)
    t[i, i], t[i, j], t[j, i], t[j, j] = c, -s, s, c
    return t


def _shift(axis: int, distance: float) -> np.ndarray:
    t = np.eye(4)
    t[axis, 3] = distance
    return t


def joint_origins(dh: np.ndarray, convention: Convention) -> list[np.ndarray]:
    """The origin of each joint in the frame of the link before it, then the origin of the flange."""
    if convention is Convention.STANDARD:
        rows = [_turn(2, theta) @ _shift(2, d) @ _shift(0, a) @ _turn(0, alpha) for a, d, alpha, theta in dh]
        return [np.eye(4), *rows]
    rows = [_turn(0, alpha) @ _shift(0, a) @ _turn(2, theta) @ _shift(2, d) for a, d, alpha, theta in dh]
    return [*rows, np.eye(4)]


def rpy_of(matrix: np.ndarray) -> np.ndarray:
    """The fixed-axis roll, pitch and yaw of the rotation of `matrix`, as a URDF origin reads them."""
    r = matrix[:3, :3]
    pitch = np.arctan2(-r[2, 0], np.hypot(r[0, 0], r[1, 0]))
    if np.hypot(r[0, 0], r[1, 0]) < 1e-12:
        # At pitch +-90 degrees only roll - yaw (or roll + yaw) is defined: put it all in roll
        return np.array([np.arctan2(-r[1, 2], r[1, 1]), pitch, 0.0])
    return np.array([np.arctan2(r[2, 1], r[2, 2]), pitch, np.arctan2(r[1, 0], r[0, 0])])


def _numbers(values: np.ndarray) -> str:
    return ' '.join(f'{v:.12g}' for v in values + 0.0)


def urdf(
    dh: np.ndarray,
    convention: Convention,
    name: str,
    lower: Sequence[float] | None = None,
    upper: Sequence[float] | None = None,
) -> str:
    """The URDF of the DH table: links `base`, `link1` .. `linkN` and `flange`, joints `joint1` .. `jointN`.

    A joint with finite `lower` and `upper` is revolute with those limits; a joint with no limits is continuous.
    """
    count = len(dh)
    lower = np.full(count, -np.inf) if lower is None else np.asarray(lower, dtype=float)
    upper = np.full(count, np.inf) if upper is None else np.asarray(upper, dtype=float)
    links = ['base', *(f'link{i}' for i in range(1, count + 1)), 'flange']
    lines = ['<?xml version="1.0"?>', f'<robot name="{name}">', *(f'  <link name="{link}"/>' for link in links)]
    for i, origin in enumerate(joint_origins(dh, convention)):
        place = f'<origin xyz="{_numbers(origin[:3, 3])}" rpy="{_numbers(rpy_of(origin))}"/>'
        ends = f'<parent link="{links[i]}"/><child link="{links[i + 1]}"/>'
        if i == count:
            lines.append(f'  <joint name="flange_joint" type="fixed">{place}{ends}</joint>')
            continue
        bounded = np.isfinite(lower[i]) and np.isfinite(upper[i])
        kind = 'revolute' if bounded else 'continuous'
        limit = f'<limit lower="{lower[i]:.12g}" upper="{upper[i]:.12g}" effort="0" velocity="0"/>' if bounded else ''
        lines.append(f'  <joint name="joint{i + 1}" type="{kind}">{place}{ends}<axis xyz="0 0 1"/>{limit}</joint>')
    lines.append('</robot>')
    return '\n'.join(lines) + '\n'


def quat_matrix(quat_xyzw: np.ndarray) -> np.ndarray:
    x, y, z, w = quat_xyzw / np.linalg.norm(quat_xyzw)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def flange_jacobian(chain: sk.Chain, frames: list[np.ndarray], flange: int) -> np.ndarray:
    """The 6 x joints map from joint speeds to the speed and the turn rate of the flange origin, in the base frame."""
    tip = frames[flange][:3, 3]
    jacobian = np.zeros((6, chain.joint_count))
    for k, link in enumerate(chain.links):
        if link.joint < 0:
            continue
        axis = frames[k][:3, :3] @ np.asarray(link.axis)
        jacobian[:3, link.joint] = np.cross(axis, tip - frames[k][:3, 3])
        jacobian[3:, link.joint] = axis
    return jacobian


def compare(text: str, samples: dict[str, np.ndarray]) -> Errors:
    """The worst errors of the URDF `text` against the vendor samples. A non-finite sample gives a NaN error."""
    if not len(samples['q']):
        raise ValueError('the sample file has no samples')
    chain = sk.chain_from_urdf(text, [f'joint{i}' for i in range(1, len(samples['dh']) + 1)])
    flange = chain.find('flange')
    position, rotation, jacobian = [], [], []
    for q, xyz, quat, theirs in zip(
        samples['q'], samples['position'], samples['quat_xyzw'], samples['jacobian'], strict=True
    ):
        frames = chain.frames(q)
        position.append(np.linalg.norm(frames[flange][:3, 3] - xyz) * 1e3)
        turn = frames[flange][:3, :3].T @ quat_matrix(quat)
        rotation.append(np.degrees(np.arccos(np.clip((np.trace(turn) - 1) / 2, -1, 1))))
        ours = flange_jacobian(chain, frames, flange)
        jacobian.append(np.linalg.norm(ours - theirs) / np.linalg.norm(theirs))
    # np.max keeps a NaN, and a NaN error is out of tolerance
    return Errors(float(np.max(position)), float(np.max(rotation)), float(np.max(jacobian)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('samples', type=Path, help='the .npz file of the vendor samples')
    parser.add_argument('--name', required=True, help='the robot name in the URDF')
    parser.add_argument('--out', type=Path, required=True, help='where to write the URDF')
    args = parser.parse_args()
    with np.load(args.samples) as file:
        samples = {key: file[key] for key in ('dh', 'q', 'position', 'quat_xyzw', 'jacobian')}
    if not len(samples['q']):
        sys.exit('the sample file has no samples')
    passed = None
    for convention in Convention:
        text = urdf(samples['dh'], convention, args.name)
        errors = compare(text, samples)
        print(
            f'{convention}: {len(samples["q"])} samples, position {errors.position_mm:.3g} mm, '
            f'rotation {errors.rotation_deg:.3g} deg, jacobian {errors.jacobian:.3g}'
        )
        if errors.in_tolerance:
            passed = text
    if passed is None:
        sys.exit('no DH convention is in tolerance: the vendor model has offsets that the DH table does not show')
    args.out.write_text(passed)


if __name__ == '__main__':
    main()
