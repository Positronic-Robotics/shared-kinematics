"""The capsule tables of the arms and the grippers, and the attachment entries of a rig."""

import json
from importlib import resources
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat

from ._core import JointSpeedLimits, RangeBrake

Vec3 = tuple[FiniteFloat, FiniteFloat, FiniteFloat]
Length = Annotated[FiniteFloat, Field(ge=0.0)]
Positive = Annotated[FiniteFloat, Field(gt=0.0)]
Fraction = Annotated[FiniteFloat, Field(ge=0.0, le=1.0)]


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra='forbid')


class HullOffset(_Frozen):
    """Where a hull sits at one gripper opening, from 0 (closed) to 1 (open): each corner moves by `offset`, m."""

    opening: Fraction
    offset: Vec3


class MountedCapsule(_Frozen):
    """A capsule in the axes of the link it is fixed to: the segment a-b grown by `radius`, in m."""

    name: str
    a: Vec3
    b: Vec3
    radius: Length
    role: Literal['pad', 'rigid'] = 'rigid'
    in_planes: bool = True  # False for a part that sits on the arm mount and cannot leave its place
    in_self_pairs: bool = True  # False for a gripper part whose mesh lies in the capsule of another gripper part
    # The corners of the convex hull of the part mesh in the same axes, inside the capsule; a side meets the part at its
    # lowest corner. None: at its capsule.
    hull: list[Vec3] | None = None
    # The offset of the hull by rising opening, from 0 to 1, linear between two rows. None: the hull does not move.
    hull_offsets: list[HullOffset] | None = None
    # The role in `GripperTable.without_hulls`, where a capsule reaches far past its mesh. None: `role`.
    role_without_hull: Literal['pad', 'rigid'] | None = None


class LinkCapsule(MountedCapsule):
    link: str


class FlangeCapsule(_Frozen):
    a: Vec3
    b: Vec3
    radius: Length


class SelfCapsule(FlangeCapsule):
    link: str


class SelfCollisionTable(_Frozen):
    """Capsules grouped by link, and the link pairs that keep `clearance` apart.

    No capsules: the arm capsules. No pairs: every pair of links two or more joints apart. No gripper pairs: the gripper
    pairs with each link two or more joints from the flange.
    """

    source: str
    clearance: Length
    capsules: list[SelfCapsule] | None = None
    pairs: list[tuple[str, str]] | None = None
    gripper_pairs: list[str] | None = None  # the groups that the gripper keeps clear of with `gripper_self_pairs`
    parallel_test: Literal['angle', 'franka32'] = 'angle'  # how the pairs of this table test parallel axes


class JointSpeed(_Frozen):
    """The maker's speed limit of one joint near its own range [lower, upper]; `accel` is half the k of sqrt(k d)."""

    max_speed: Positive
    accel: Positive
    offset: Length
    lower: FiniteFloat
    upper: FiniteFloat


class JointSpeedTable(_Frozen):
    """The maker's joint speed limit near the joint range, as `source` gives it; `limits()` gives it to the core."""

    source: str
    tolerance: Length
    joints: list[JointSpeed]

    def limits(self) -> JointSpeedLimits:
        return JointSpeedLimits(
            max_speed=[j.max_speed for j in self.joints],
            brake=RangeBrake(accel=[j.accel for j in self.joints], offset=[j.offset for j in self.joints]),
            tolerance=self.tolerance,
            lower=[j.lower for j in self.joints],
            upper=[j.upper for j in self.joints],
        )


class ArmTable(_Frozen):
    """The capsules of one arm (tools/fit_capsules.py fits them to the link meshes), and its joint speed limit."""

    arm: str
    joints: list[str]
    flange: str
    capsules: list[LinkCapsule]
    self_collision: SelfCollisionTable
    joint_speed: JointSpeedTable | None = None  # the maker's joint speed limit, if the maker gives one


class GripperTable(_Frozen):
    """The capsules of one gripper, in the flange axes of the arm, over its whole grip range. A part hull with offsets
    moves with the opening."""

    gripper: str
    mount: str
    capsules: list[MountedCapsule]
    # Capsules for the self pairs only, closer to the mesh. None: the `capsules` with `in_self_pairs`.
    self_capsules: list[FlangeCapsule] | None = None

    def without_hulls(self) -> 'GripperTable':
        """This table with no hull, so a side meets each part at its capsule, with its `role_without_hull`. A part with
        `in_self_pairs` false is dropped: another capsule holds its mesh."""
        capsules = [
            MountedCapsule(
                name=c.name, a=c.a, b=c.b, radius=c.radius, role=c.role_without_hull or c.role, in_planes=c.in_planes
            )
            for c in self.capsules
            if c.in_self_pairs
        ]
        return GripperTable(gripper=self.gripper, mount=self.mount, capsules=capsules, self_capsules=self.self_capsules)


class Attachment(_Frozen):
    """A rigid part fixed to a link that the arm model does not hold, for example a wrist camera."""

    name: str
    mount_type: str
    link: str
    a: Vec3
    b: Vec3
    radius: Length
    # The self-collision groups that the part keeps clear of; None: each link and earlier attachment 2+ joints away.
    pairs_with: list[str] | None = None
    # The least clearance of its self pairs, m; None: the clearance of the arm table. A pair of two attachments keeps
    # the larger one.
    self_clearance: Length | None = None


def arm_table(arm: str) -> ArmTable:
    """The table of a bundled arm, for example `fr3`."""
    text = resources.files(__package__).joinpath('arms', f'{arm}.json').read_text()
    return ArmTable.model_validate(json.loads(text))


# At a side that was measured with the capsules, a gripper with hulls goes past the surface. So the caller asks for the
# hulls of each gripper that is not here.
_HULLS_BY_DEFAULT = frozenset({'linear_4310'})


def gripper_table(gripper: str, *, hulls: bool | None = None) -> GripperTable:
    """The table of a bundled gripper, for example `robotiq_2f85`: with its mesh hulls, or, where `hulls` is false, the
    table of `without_hulls`. None gives the hulls of `linear_4310` and the capsules alone of each other gripper."""
    text = resources.files(__package__).joinpath('grippers', f'{gripper}.json').read_text()
    table = GripperTable.model_validate(json.loads(text))
    with_hulls = gripper in _HULLS_BY_DEFAULT if hulls is None else hulls
    return table if with_hulls else table.without_hulls()
