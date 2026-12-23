"""The box of a rig: its sides in the rig frame, and the allowances of the desk rule."""

from typing import Annotated, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat

from ._core import ArmModel, Distances, Guard, GuardParams, Plane, PlaneDistance, SideKind, SideRule
from .tables import Length, Vec3

DESK = 'desk'
Positive = Annotated[FiniteFloat, Field(gt=0.0)]
_KINDS = {'surface': SideKind.SURFACE, 'virtual': SideKind.VIRTUAL}


class Side(BaseModel):
    """One side: a point x of the rig frame is inside when n . x + d >= 0."""

    model_config = ConfigDict(frozen=True, extra='forbid')

    name: str
    kind: Literal['surface', 'virtual']
    n: Vec3
    d: FiniteFloat


class Box(BaseModel):
    """The sides of a rig and the desk rule.

    A pad keeps `pad_margin` from every side, and may go below a `surface` desk by `finger_bend_travel` less
    `pad_margin`. Every other part keeps `margin` from every side. A pad that may go below the desk meets it at most
    at `touch_speed`, m/s. `press_cap`, N, is the most force with which a pad below the desk may press; the guard does
    not read it. `side_rule` is what a side takes from a step toward it: `whole_step` slows the whole step, and
    `toward_part` takes only the part toward the side, so the arm goes on along it.
    """

    model_config = ConfigDict(frozen=True, extra='forbid')

    sides: list[Side]
    finger_bend_travel: Length = 0.0
    margin: Length = 0.005
    pad_margin: Length = 0.0
    touch_speed: Positive = GuardParams().touch_speed
    press_cap: Positive = 10.0
    side_rule: Literal['whole_step', 'toward_part'] = 'whole_step'

    def planes(self) -> list[Plane]:
        return [
            Plane(
                side.name,
                _KINDS[side.kind],
                np.array(side.n),
                side.d,
                (self.finger_bend_travel if side.name == DESK and side.kind == 'surface' else 0.0) - self.pad_margin,
                -self.margin,
            )
            for side in self.sides
        ]


def guard(model: ArmModel, box: Box | None = None, params: GuardParams | None = None) -> Guard:
    """The guard of one arm. With no box, clip keeps the self pairs and speed_scale returns 1. With a box, the guard
    takes the touch speed and the side rule of the box in place of those of `params`, and refuses `params` that ask for
    another side rule than the box."""
    params = GuardParams() if params is None else params
    if box is None:
        return Guard(model, [], params)
    return Guard(model, box.planes(), _with_box_fields(params, box))


_SIDE_RULES = {'whole_step': SideRule.WHOLE_STEP, 'toward_part': SideRule.TOWARD_PART}


def _with_box_fields(params: GuardParams, box: Box) -> GuardParams:
    side_rule = _SIDE_RULES[box.side_rule]
    if params.side_rule not in (GuardParams().side_rule, side_rule):
        raise ValueError(f'the box has the side rule {box.side_rule}; set Box.side_rule, not GuardParams.side_rule')
    fields = {name: getattr(params, name) for name in dir(params) if not name.startswith('_')}
    return GuardParams(**{**fields, 'touch_speed': box.touch_speed, 'side_rule': side_rule})


def deepest_per_side(distances: Distances) -> dict[str, PlaneDistance]:
    """For each side, the part nearest to its floor or deepest past it."""
    deepest: dict[str, PlaneDistance] = {}
    for row in distances.planes:
        held = deepest.get(row.side)
        if held is None or row.distance - row.floor < held.distance - held.floor:
            deepest[row.side] = row
    return deepest
