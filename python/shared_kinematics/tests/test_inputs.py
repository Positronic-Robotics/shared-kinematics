"""Each numeric field of each input type refuses a value that has no meaning for it.

The tests walk the fields, so a new field or a new input type with no check fails here.
"""

import math
from types import NoneType, UnionType
from typing import Annotated, Union, get_args, get_origin

import numpy as np
import pydantic
import pytest
import shared_kinematics as sk
from shared_kinematics import _core, box, tables

# The fields whose sign has a meaning: a side offset, an allowance, a joint limit.
SIGNED = {'d', 'pad_allowance', 'rigid_allowance', 'lower', 'upper'}
# The fields of one type whose sign has a meaning: the clearance of the points of a fingertip that presses on a table.
SIGNED_OF = {'LinkPoints': {'clearance'}}
# An infinite joint limit is no limit on that side, and an infinite max_accel is no acceleration cap.
NO_LIMIT = {'lower': -math.inf, 'upper': math.inf, 'window': math.inf, 'max_accel': math.inf}
# The values that each int field or index refuses: a count below its least, an index outside its list.
INT_BAD = {
    'least_samples': [0],
    'bisections': [-1],
    'max_swept_samples': [0],
    'parent': [-2, -1, 1, 5],  # the parent of link 1 is link 0
    'joint': [-2, 1],  # -1 is a fixed link; the chain has one joint
    'link': [-1, 99],
    'a': [[-1], [99]],
    'b': [[-1], [99]],
    'max_iterations': [0],
    'tool_link': [-1, 99],
    'rounds': [-1],
    'halvings': [-1],
    'passes': [0],
    'readings': [0, -1],
}
# The properties that the core computes and no caller sets.
DERIVED = {'joint_count', 'self_rate_bounds', 'plane_rate_bounds', 'started', 'sent', 'speeds', 'self_pairs'}
# The types that the core returns and never takes.
OUTPUTS = {
    'ClipResult',
    'ScaleResult',
    'SideStep',
    'PlaneDistance',
    'PressStep',
    'PairDistance',
    'OtherDistance',
    'Distances',
    'RateStep',
    'StepBounds',
    'StreamTick',
    'ReachResult',
    'TrackStep',
    'RestWait',
}

Q = np.zeros(7)
ONES = np.ones(2)
CAPS = np.ones(7)
ROOT = sk.Link('base', -1)
ARM = sk.Chain([ROOT, sk.Link('arm', 0, np.eye(4), 0, np.array([0.0, 0.0, 1.0]))])


def _models(fr3):
    """Each bound input type: valid keyword arguments, and the call that checks an instance."""
    capsule = sk.Capsule('c', 1, np.zeros(3), np.array([0.0, 0.0, 0.1]), 0.02)
    hull = np.array([[0.0, 0.0, 0.05], [0.01, 0.0, 0.0]])
    opened = sk.HullOffset(1.0, np.array([0.0, 0.0, 0.01]))
    self_collision = sk.SelfCollision([], [], 0.05)
    track = sk.TrackParams(max_speed=CAPS, max_accel=CAPS, max_dt=0.01)
    limits = sk.RateLimits(max_speed=ONES, max_accel=ONES, lower=-ONES, upper=ONES, max_dt=0.01)
    arm_limits = sk.RateLimits(max_speed=CAPS, max_accel=CAPS, lower=-CAPS, upper=CAPS, max_dt=0.01)
    return {
        'GuardParams': ({}, lambda p: sk.guard(fr3, params=p)),
        'Plane': (
            {
                'name': 'front',
                'kind': sk.SideKind.SURFACE,
                'n': np.array([-1.0, 0, 0]),
                'd': 1.0,
                'pad_allowance': 0.0,
                'rigid_allowance': 0.0,
            },
            lambda s: sk.Guard(fr3, [s]),
        ),
        'WorldCapsule': (
            {'a': np.array([1.0, 0, 0]), 'b': np.array([1.0, 0, 1]), 'radius': 0.05},
            lambda w: sk.guard(fr3).clip(Q, Q, [[w]]),
        ),
        'Capsule': (
            {'name': 'c', 'link': 1, 'a': np.zeros(3), 'b': np.array([0.0, 0, 0.1]), 'radius': 0.02},
            lambda c: sk.ArmModel(fr3.chain, [sk.Body(c)], self_collision),
        ),
        'Body': (
            {'capsule': capsule, 'hull': hull, 'hull_offsets': [sk.HullOffset(0.0, np.zeros(3)), opened]},
            lambda b: sk.ArmModel(fr3.chain, [b], self_collision),
        ),
        'HullOffset': (
            {'opening': 0.0, 'offset': np.zeros(3)},
            lambda h: sk.ArmModel(fr3.chain, [sk.Body(capsule, hull=hull, hull_offsets=[h, opened])], self_collision),
        ),
        'Opening': ({'start': 0.5, 'end': 0.5}, lambda o: sk.guard(fr3).distances(Q, opening=o)),
        'GripperReport': ({'measured': 0.5, 'commanded': 0.5, 'at': 0.0}, lambda r: r),
        'Link': (
            {
                'name': 'arm',
                'parent': 0,
                'origin': np.eye(4),
                'joint': 0,
                'axis': np.array([0.0, 0, 1]),
                'lower': -1.0,
                'upper': 1.0,
            },
            lambda link: sk.Chain([ROOT, link]),
        ),
        'Chain': ({'links': [ROOT]}, lambda c: c),
        'SelfPair': (
            {'name': 'p', 'a': [0], 'b': [0], 'clearance': 0.02},
            lambda p: sk.ArmModel(fr3.chain, [], sk.SelfCollision([capsule], [p], 0.05)),
        ),
        'SelfCollision': (
            {'capsules': [], 'pairs': [], 'clearance': 0.05},
            lambda s: sk.ArmModel(fr3.chain, list(fr3.bodies), s),
        ),
        'ArmModel': (
            {'chain': fr3.chain, 'bodies': list(fr3.bodies), 'self_collision': self_collision, 'base_pose': np.eye(4)},
            lambda m: m,
        ),
        'Guard': ({'model': fr3}, lambda g: g),
        'RateLimits': (
            {'max_speed': ONES, 'max_accel': ONES, 'lower': -ONES, 'upper': ONES, 'max_dt': 0.01},
            sk.RateLimiter,
        ),
        'RangeBrake': (
            {'accel': ONES, 'offset': ONES},
            lambda b: sk.RateLimiter(
                sk.RateLimits(max_speed=ONES, max_accel=ONES, lower=-ONES, upper=ONES, max_dt=0.01, brake=b)
            ),
        ),
        'JointSpeedLimits': (
            {
                'max_speed': ONES,
                'brake': sk.RangeBrake(accel=ONES, offset=ONES),
                'tolerance': 0.001,
                'lower': -2 * ONES,
                'upper': 2 * ONES,
            },
            lambda s: sk.within_share(limits, s, 0.8),
        ),
        'RateLimiter': ({'limits': limits}, lambda r: r),
        'JointStream': ({'limits': limits, 'rest_after': 0.04}, lambda s: s),
        'GuardedStream': ({'stream': sk.JointStream(arm_limits, 0.04), 'guard': sk.Guard(fr3)}, lambda g: g),
        'StreamObstacles': (
            {'check': sk.ObstacleCheck(fr3.chain, [], []), 'approach_rate': 2.0},
            lambda o: sk.GuardedStream(sk.JointStream(arm_limits, 0.04), sk.Guard(fr3), o),
        ),
        'ReachParams': ({'posture': Q}, lambda p: sk.ReachSolver(sk.Guard(fr3), 1, params=p)),
        'ReachSolver': ({'guard': sk.Guard(fr3), 'tool_link': 1, 'tool': np.eye(4)}, lambda s: s),
        'TrackParams': (
            {'max_speed': CAPS, 'max_accel': CAPS, 'max_dt': 0.01},
            lambda p: sk.Tracker(sk.Guard(fr3), 1, params=p),
        ),
        'Tracker': ({'guard': sk.Guard(fr3), 'tool_link': 1, 'params': track}, lambda t: t),
        'PoseTarget': ({'pose': np.eye(4)}, lambda t: sk.Tracker(sk.Guard(fr3), 1, params=track).step(t, Q, 0.01)),
        'JointTarget': ({'q': Q}, lambda t: sk.Tracker(sk.Guard(fr3), 1, params=track).step(t, Q, 0.01)),
        'LinkPoints': (
            {
                'link': 1,
                'points': np.array([[0.1, 0.0, 0.0], [0.2, 0.0, 0.0]]),
                'cover': np.full(2, 0.01),
                'clearance': 0.0,
            },
            lambda p: sk.ObstacleCheck(ARM, [p], []),
        ),
        'Obstacle': ({'lower': np.zeros(3), 'upper': np.ones(3)}, lambda o: sk.ObstacleCheck(ARM, [], [o])),
        'ObstacleCheckParams': ({}, lambda p: sk.ObstacleCheck(ARM, [], [], params=p)),
        'ObstacleCheck': ({'chain': ARM, 'links': [], 'obstacles': [], 'base_pose': np.eye(4)}, lambda c: c),
        'HoldCount': ({'sides': ['front']}, lambda c: c),
        'RestRule': ({'max_speed': 0.005, 'readings': 20, 'period': 0.001, 'timeout': 1.0}, lambda r: r),
    }


def _bad_values(type_name, name, value):
    if isinstance(value, float):
        bad = [v for v in (math.nan, math.inf, -math.inf) if NO_LIMIT.get(name) != v]
        return bad if name in SIGNED or name in SIGNED_OF.get(type_name, ()) else [*bad, -0.01]
    if type(value) is int or (isinstance(value, list) and value and all(type(x) is int for x in value)):
        return INT_BAD[name]
    if isinstance(value, np.ndarray) and value.dtype == float:
        out = []
        for v in (math.nan, math.inf):
            if NO_LIMIT.get(name) == v:
                continue
            broken = value.copy()
            broken.flat[value.size - 1 if value.ndim == 1 else 3] = v  # the last element, or a translation
            out.append(broken)
        return out
    return []


def _bound_inputs():
    return sorted(
        name
        for name, value in vars(_core).items()
        if isinstance(value, type) and not name.startswith('_') and not hasattr(value, '__members__')
    )


def test_each_bound_input_type_is_walked(fr3):
    assert set(_bound_inputs()) - OUTPUTS == set(_models(fr3))


@pytest.mark.parametrize('type_name', sorted(set(_bound_inputs()) - OUTPUTS))
def test_each_numeric_field_of_a_bound_type_refuses_a_value_with_no_meaning(fr3, type_name):
    kwargs, use = _models(fr3)[type_name]
    cls = getattr(_core, type_name)
    default = cls(**kwargs)
    fields = [n for n in dir(cls) if isinstance(getattr(cls, n), property) and n not in DERIVED]
    for field in fields:
        for bad in _bad_values(type_name, field, getattr(default, field)):
            with pytest.raises(ValueError):
                use(cls(**{**kwargs, field: bad}))


def _is_float(annotation) -> bool:
    if get_origin(annotation) is Annotated:
        return _is_float(get_args(annotation)[0])
    if get_origin(annotation) in (Union, UnionType):  # an optional number; `Annotated[...] | None` gives Union
        return any(_is_float(a) for a in get_args(annotation) if a is not NoneType)
    return annotation is float


VALID = {
    'Side': {'name': 'front', 'kind': 'surface', 'n': (1.0, 0.0, 0.0), 'd': 0.5},
    'Box': {'sides': []},
    'HullOffset': {'opening': 0.0, 'offset': (0.0, 0.0, 0.0)},
    'MountedCapsule': {'name': 'c', 'a': (0.0, 0.0, 0.0), 'b': (0.0, 0.0, 0.1), 'radius': 0.02},
    'LinkCapsule': {'name': 'c', 'link': 'l', 'a': (0.0, 0.0, 0.0), 'b': (0.0, 0.0, 0.1), 'radius': 0.02},
    'FlangeCapsule': {'a': (0.0, 0.0, 0.0), 'b': (0.0, 0.0, 0.1), 'radius': 0.02},
    'SelfCapsule': {'link': 'l', 'a': (0.0, 0.0, 0.0), 'b': (0.0, 0.0, 0.1), 'radius': 0.02},
    'SelfCollisionTable': {'source': 's', 'clearance': 0.05},
    'JointSpeed': {'max_speed': 2.62, 'accel': 6.0, 'offset': 0.3, 'lower': -2.75, 'upper': 2.75},
    'JointSpeedTable': {'source': 's', 'tolerance': 0.001, 'joints': []},
    'Attachment': {
        'name': 'c',
        'mount_type': 'm',
        'link': 'l',
        'a': (0.0, 0.0, 0.0),
        'b': (0.0, 0.0, 0.1),
        'radius': 0.02,
    },
}


def _table_inputs():
    return {
        name: value
        for module in (tables, box)
        for name, value in vars(module).items()
        if isinstance(value, type)
        and issubclass(value, pydantic.BaseModel)
        and value.__module__ == module.__name__
        and any(_is_float(f.annotation) or get_origin(f.annotation) is tuple for f in value.model_fields.values())
    }


def test_each_table_type_with_a_number_is_walked():
    assert set(_table_inputs()) == set(VALID)


def test_an_optional_length_is_walked_as_a_number():
    assert _is_float(tables.Attachment.model_fields['self_clearance'].annotation)


@pytest.mark.parametrize('type_name', sorted(VALID))
def test_each_numeric_field_of_a_table_refuses_a_value_with_no_meaning(type_name):
    cls = _table_inputs()[type_name]
    for field, info in cls.model_fields.items():
        if _is_float(info.annotation):
            bad = [math.nan, math.inf, -math.inf] + ([] if field in SIGNED else [-0.01])
        elif get_origin(info.annotation) is tuple and all(_is_float(a) for a in get_args(info.annotation)):
            bad = [(math.nan, 0.0, 0.0), (math.inf, 0.0, 0.0)]
        else:
            assert info.annotation is not int, f'{type_name}.{field} is an int with no case here'
            continue
        for value in bad:
            with pytest.raises(pydantic.ValidationError):
                cls(**{**VALID[type_name], field: value})


@pytest.mark.parametrize('big', [(1e308, 0.0, 0.0), (1e308, 1e308, 0.0)])
def test_a_large_finite_direction_gives_a_unit_normal_and_axis(fr3, big):
    scaled = np.array(big) / 1e308
    unit = scaled / np.linalg.norm(scaled)
    side = sk.Side(name='front', kind='surface', n=big, d=1.0)
    np.testing.assert_allclose(sk.guard(fr3, sk.Box(sides=[side])).planes[0].n, unit, atol=1e-12)
    chain = sk.Chain([ROOT, sk.Link('arm', 0, np.eye(4), 0, np.array(big))])
    np.testing.assert_allclose(chain.links[1].axis, unit, atol=1e-12)
