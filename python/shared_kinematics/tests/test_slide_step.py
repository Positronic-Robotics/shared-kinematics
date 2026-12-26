import numpy as np
import pytest
import shared_kinematics as sk
from conftest import REPO

ARMS = {
    'fr3': ('fr3', 'robotiq_2f85', [0.0, 0.2, 0.0, -2.2, 0.0, 2.4, 0.785]),
    'yam': ('yam', 'linear_4310', [0.0, 1.3, 1.3, -0.9, 0.0, 0.0]),
    'wxai_follower': ('wxai', 'wxai_v0_follower', [0.0, 1.3, 1.3, -1.2, 0.0, 0.0]),
}

# The normal of a wall in front of the hand, the part that reaches farthest.
FRONT = np.array([-1.0, 0.0, 0.0])


@pytest.fixture(scope='module', params=ARMS)
def arm(request) -> tuple[sk.ArmModel, np.ndarray]:
    table, gripper, start = ARMS[request.param]
    urdf = (REPO / 'data' / f'{request.param}.urdf').read_text()
    return sk.load_arm(urdf, sk.arm_table(table), sk.gripper_table(gripper)), np.array(start)


def side_that_touches(model: sk.ArmModel, q: np.ndarray, normal: np.ndarray, gap: float, opening: float) -> sk.Side:
    """A side `gap` off the part nearest to it at q."""
    normal = normal / np.linalg.norm(normal)
    probe = sk.guard(model, sk.Box(sides=[sk.Side(name='probe', kind='surface', n=tuple(normal), d=0.0)]))
    nearest = min(row.distance for row in probe.distances(q, opening=opening).planes)
    return sk.Side(name=f'side {normal.round(3)}', kind='surface', n=tuple(normal), d=gap - nearest)


def floors_and_values(guard: sk.Guard, q: np.ndarray, opening: float) -> tuple[np.ndarray, np.ndarray]:
    at = guard.distances(q, opening=opening)
    floors = [row.floor for row in at.planes] + [guard.self_pair_limit(k) for k in range(len(at.pairs))]
    return np.array(floors), np.array([row.distance for row in at.planes] + [pair.clearance for pair in at.pairs])


def test_a_random_step_keeps_the_floors_of_clip_over_its_whole_line_and_turns_no_joint_farther(arm):
    model, start = arm
    rng = np.random.default_rng(1)
    slid = 0
    for _ in range(200):
        q = start + rng.normal(0, 0.2, len(start))
        opening, dt = rng.uniform(), rng.choice([0.001, 0.01])
        normals = [FRONT, rng.normal(size=3)][: rng.integers(1, 3)]
        sides = [side_that_touches(model, q, n, rng.choice([0.0, 0.01, -0.005]), opening) for n in normals]
        guard = sk.guard(model, sk.Box(sides=sides, finger_bend_travel=rng.choice([0.0, 0.01])))
        wish = rng.normal(0, 1.5 * dt, len(q))
        out = guard.slide_step(q, q + rng.normal(0, 0.01, len(q)), q + wish, dt, opening=opening)
        limits, at_start = floors_and_values(guard, q, opening)
        for part in np.linspace(0.05, 1.0, 20):
            values = floors_and_values(guard, q + part * (out.q - q), opening)[1]
            assert (values - np.minimum(limits, at_start)).min() > -2e-9
        assert np.abs(out.q - q).max() <= np.abs(wish).max() * (1 + 1e-9)
        slid += out.slid
    assert slid > 60


def test_a_step_into_a_side_keeps_its_part_along_the_side(arm):
    model, q = arm
    box = sk.Box(sides=[side_that_touches(model, q, FRONT, 0.0, 0.5)])
    guard = sk.guard(model, box)
    turn = np.zeros(len(q))
    turn[0] = 0.002  # the base turns the hand along the wall
    near = min(guard.distances(q, opening=0.5).planes, key=lambda row: row.distance)
    into = -0.001 * np.array(near.gradient) / np.abs(near.gradient).max()
    assert guard.speed_scale(q, turn + into, 0.01, opening=0.5).s < 1e-6
    out = guard.slide_step(q, q, q + turn + into, 0.01, opening=0.5)
    assert out.slid and out.slowest == box.sides[0].name
    assert out.q[0] - q[0] == pytest.approx(turn[0] + into[0], rel=0.05)


def test_a_slide_keeps_the_step_bounds_of_a_limiter(arm):
    model, q = arm
    n = len(q)
    guard = sk.guard(model, sk.Box(sides=[side_that_touches(model, q, FRONT, 0.0, 0.5)]))
    caps = {'max_speed': np.full(n, 1.0), 'max_accel': np.full(n, 5.0), 'max_dt': 0.01}
    limiter = sk.RateLimiter(sk.RateLimits(**caps, lower=np.full(n, -4.0), upper=np.full(n, 4.0)))
    bounds = limiter.step_bounds(q, np.zeros(n), 0.01)
    near = min(guard.distances(q, opening=0.5).planes, key=lambda row: row.distance)
    goal = q - 0.1 * np.array(near.gradient) / np.abs(near.gradient).max() + 0.1 * np.eye(n)[0]
    wish = limiter.step(q, np.zeros(n), goal, 0.01).q
    out = guard.slide_step(q, q, wish, 0.01, opening=0.5, bounds=bounds)
    assert out.slid
    assert np.all(out.q - q <= bounds.most + 1e-10) and np.all(out.q - q >= bounds.least - 1e-10)


def hand(model: sk.ArmModel, q: np.ndarray) -> np.ndarray:
    pads = [body.capsule for body in model.bodies if body.role == sk.Role.PAD]
    on_one_link = [pad for pad in pads if pad.link == pads[0].link]
    middle = np.mean([0.5 * (np.array(pad.a) + np.array(pad.b)) for pad in on_one_link], axis=0)
    return (model.chain.frames(q)[pads[0].link] @ np.append(middle, 1.0))[:3]


def test_the_side_rule_of_the_box_sets_the_slide_of_clip(arm):
    model, q = arm
    side = side_that_touches(model, q, FRONT, 0.0, 0.5)
    guards = {rule: sk.guard(model, sk.Box(sides=[side], side_rule=rule)) for rule in ('whole_step', 'toward_part')}
    assert sk.guard(model, sk.Box(sides=[side])).params.side_rule == sk.SideRule.WHOLE_STEP
    assert guards['toward_part'].params.side_rule == sk.SideRule.TOWARD_PART
    near = min(guards['whole_step'].distances(q, opening=0.5).planes, key=lambda row: row.distance)
    target = q - 0.1 * np.array(near.gradient) / np.abs(near.gradient).max()
    slip = {}
    for rule, guard in guards.items():
        end = guard.clip(q, target, opening=0.5).q
        slip[rule] = np.linalg.norm((hand(model, end) - hand(model, target))[1:])
    assert slip['toward_part'] < 0.5 * slip['whole_step']


def test_params_with_another_side_rule_than_the_box_are_refused(arm):
    model, q = arm
    toward_part = sk.GuardParams(side_rule=sk.SideRule.TOWARD_PART)
    side = side_that_touches(model, q, FRONT, 0.0, 0.5)
    with pytest.raises(ValueError, match='Box.side_rule'):
        sk.guard(model, sk.Box(sides=[side]), toward_part)
    box = sk.Box(sides=[side], side_rule='toward_part')
    assert sk.guard(model, box, toward_part).params.side_rule == sk.SideRule.TOWARD_PART


def test_a_box_refuses_an_unknown_side_rule():
    with pytest.raises(ValueError, match='side_rule'):
        sk.Box(side_rule='slide')


def test_a_step_with_no_meaning_is_refused(arm):
    model, q = arm
    guard = sk.guard(model, None)
    bad = np.full(len(q), np.nan)
    for sent, read, to, dt in [
        (bad, q, q, 0.01),
        (q, bad, q, 0.01),
        (q, q, bad, 0.01),
        (q[1:], q, q, 0.01),
        (q, q, q, 0),
    ]:
        with pytest.raises(ValueError):
            guard.slide_step(sent, read, to, dt)


def test_a_self_pair_turns_a_move_only_with_self_slides(arm):
    model, q = arm
    rows = sk.guard(model).distances(q).pairs
    k = min(range(len(rows)), key=lambda i: rows[i].clearance)
    collision = sk.SelfCollision(model.self_collision.capsules, [model.self_collision.pairs[k]], rows[k].clearance)
    at_limit = sk.ArmModel(model.chain, model.bodies, collision, model.base_pose)
    up = rows[k].gradient / np.linalg.norm(rows[k].gradient)
    along = 0.004 * np.linalg.svd(up[None])[2][-1]
    into = q + along - 0.002 * up
    box = sk.Box(sides=[], side_rule='toward_part')
    stops, slides = (sk.guard(at_limit, box, sk.GuardParams(self_slides=on)) for on in (False, True))
    for guard, moves in ((stops, False), (slides, True)):
        clip, step = guard.clip(q, into), guard.slide_step(q, q, into, 0.01)
        assert clip.self_bound and clip.slid == step.slid == moves
        for end in (clip.q, step.q):
            assert ((end - q) @ along > 0.5 * along @ along) == moves
