"""Build an `ArmModel` from a URDF and the capsule tables."""

from collections.abc import Sequence
from typing import NamedTuple

import numpy as np

from ._core import ArmModel, Body, Capsule, Chain, HullOffset, ParallelTest, Role, SelfCollision, SelfPair
from .tables import ArmTable, Attachment, GripperTable, MountedCapsule, Vec3
from .urdf import chain_from_urdf

_ROLES = {'pad': Role.PAD, 'rigid': Role.RIGID}
_PARALLEL_TESTS = {'angle': ParallelTest.ANGLE, 'franka32': ParallelTest.FRANKA_32}
GRIPPER_GROUP = 'gripper'  # the self-collision group of the gripper capsules


def _link(chain: Chain, name: str) -> int:
    index = chain.find(name)
    if index < 0:
        raise ValueError(f'the chain has no link {name}')
    return index


def _body(chain: Chain, link: str, capsule: MountedCapsule) -> Body:
    return Body(
        Capsule(capsule.name, _link(chain, link), np.array(capsule.a), np.array(capsule.b), capsule.radius),
        _ROLES[capsule.role],
        capsule.in_planes,
        np.zeros((0, 3)) if capsule.hull is None else np.array(capsule.hull),
        [HullOffset(row.opening, np.array(row.offset)) for row in capsule.hull_offsets or ()],
    )


def joints_between(chain: Chain, a: int, b: int) -> int:
    """The count of joints on the path between links a and b."""
    return len(set(chain.moving_joints(a)) ^ set(chain.moving_joints(b)))


def pairs_two_joints_apart(chain: Chain, links: Sequence[str]) -> list[tuple[str, str]]:
    """Every pair of `links` with two or more joints between them, in the order of `links`."""
    index = {name: _link(chain, name) for name in links}
    ordered = sorted(set(links), key=index.__getitem__)
    return [
        (a, b)
        for i, a in enumerate(ordered)
        for b in ordered[i + 1 :]
        if joints_between(chain, index[a], index[b]) >= 2
    ]


class _Part(NamedTuple):
    """A self-collision group fixed to one link beside the arm's own: the gripper or an attachment."""

    name: str
    link: str
    capsules: list[tuple[Vec3, Vec3, float]]
    pairs_with: list[str] | None  # None: each link and earlier part 2+ joints away
    gripper: bool = False  # its pairs keep GuardParams.gripper_clearance
    clearance: float | None = None  # the least clearance of its pairs; None: the arm table clearance


def _pair_clearance(attachments: Sequence[float | None], table: float) -> float | None:
    """The clearance of a pair with these attachment clearances: the larger one, where None is the `table` one."""
    if all(c is None for c in attachments):
        return None
    return max(table if c is None else c for c in attachments)


def _self_collision(chain: Chain, table: ArmTable, parts: Sequence[_Part]) -> SelfCollision:
    own = table.self_collision
    if own.capsules is not None:
        rows = [(c.link, c.link, c.a, c.b, c.radius) for c in own.capsules]
    else:
        rows = [(c.link, c.link, c.a, c.b, c.radius) for c in table.capsules]
    pairs = list(own.pairs) if own.pairs is not None else pairs_two_joints_apart(chain, [r[0] for r in rows])
    own_pairs = len(pairs)
    gripper_pair_indices = set()
    pair_clearance: dict[int, float | None] = {}
    attachment_clearance: dict[str, float | None] = {}
    link_of = {group: _link(chain, link) for group, link, *_ in rows}
    mesh_group: dict[str, str] = {}  # the group of the arm capsules of a link, where it has its own self capsules
    if own.capsules is not None:
        mesh_group = {c.link: f'{c.link} mesh' for c in table.capsules}
        rows += [(mesh_group[c.link], c.link, c.a, c.b, c.radius) for c in table.capsules]
    first_group: dict[int, str] = {}  # an attachment pair checks the capsules that hold the link mesh
    for part in parts:
        at = _link(chain, part.link)
        others = part.pairs_with
        if others is None:
            reach = [g for g, k in link_of.items() if joints_between(chain, at, k) >= 2]
            others = sorted(reach, key=link_of.__getitem__)
        if part.name in link_of or part.name in mesh_group.values():
            raise ValueError(f'attachment {part.name} has the name of a group')
        link_of[part.name] = at
        rows += [(part.name, part.link, a, b, radius) for a, b, radius in part.capsules]
        if part.gripper:
            gripper_pair_indices.update(range(len(pairs), len(pairs) + len(others)))
        else:
            attachment_clearance[part.name] = part.clearance
        for index, group in enumerate(others, start=len(pairs)):
            ends = [attachment_clearance[g] for g in (group, part.name) if g in attachment_clearance]
            pair_clearance[index] = _pair_clearance(ends, own.clearance)
            if not part.gripper:
                first_group[index] = mesh_group.get(group, group)
        pairs += [(g, part.name) for g in others]
    capsules = [Capsule(group, _link(chain, link), np.array(a), np.array(b), r) for group, link, a, b, r in rows]
    names = [group for group, *_ in rows]
    own_test = _PARALLEL_TESTS[own.parallel_test]
    self_pairs = []
    for index, (first, second) in enumerate(pairs):
        a = [i for i, n in enumerate(names) if n == first_group.get(index, first)]
        b = [i for i, n in enumerate(names) if n == second]
        if not a or not b:
            raise ValueError(f'self pair {first}-{second} names a group with no capsule')
        parallel = own_test if index < own_pairs else ParallelTest.ANGLE
        gripper = index in gripper_pair_indices
        self_pairs.append(SelfPair(f'{first}-{second}', a, b, parallel, gripper, pair_clearance.get(index)))
    return SelfCollision(capsules, self_pairs, own.clearance)


def load_arm(
    urdf: str,
    arm: ArmTable,
    gripper: GripperTable | None = None,
    attachments: Sequence[Attachment] = (),
    base_pose: np.ndarray | None = None,
    gripper_self_pairs: bool = False,
) -> ArmModel:
    """The model of one arm.

    `urdf` is the arm's URDF text, as its driver reports it. `arm_table` and `gripper_table` load a bundled table.
    `base_pose` is T_rig_base, the arm base in the rig frame (identity when None). The gripper capsules join the box
    checks; the attachments join the box checks and the self pairs, at their `self_clearance` from the arm capsules
    of each link. With `gripper_self_pairs`, the `self_capsules` of the gripper, or else its capsules with
    `in_self_pairs`, join the self pairs as the group `gripper`, against the `gripper_pairs` of the arm table, or else
    each link 2+ joints from the flange, at `GuardParams.gripper_clearance`.
    """
    if gripper_self_pairs and gripper is None:
        raise ValueError('gripper_self_pairs needs a gripper table')
    chain = chain_from_urdf(urdf, arm.joints)
    bodies = [_body(chain, c.link, c) for c in arm.capsules]
    if gripper is not None:
        bodies += [_body(chain, arm.flange, c) for c in gripper.capsules]
    bodies += [_body(chain, a.link, MountedCapsule(name=a.name, a=a.a, b=a.b, radius=a.radius)) for a in attachments]
    pose = np.eye(4) if base_pose is None else np.asarray(base_pose, dtype=float)
    parts = [
        _Part(a.name, a.link, [(a.a, a.b, a.radius)], a.pairs_with, clearance=a.self_clearance) for a in attachments
    ]
    if gripper_self_pairs:
        joined = gripper.self_capsules or [c for c in gripper.capsules if c.in_self_pairs]
        capsules = [(c.a, c.b, c.radius) for c in joined]
        parts.insert(0, _Part(GRIPPER_GROUP, arm.flange, capsules, arm.self_collision.gripper_pairs, gripper=True))
    return ArmModel(chain, bodies, _self_collision(chain, arm, parts), pose)
