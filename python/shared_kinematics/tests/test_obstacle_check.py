from pathlib import Path

import numpy as np
import pytest
import shared_kinematics as sk

CASES = Path(__file__).resolve().parents[3] / 'data' / 'yam_obstacle_cases.npz'
# The numpy check sums in another order, so a step differs by rounding alone
TOLERANCE_RAD = 1e-9


@pytest.fixture(scope='module')
def cases() -> dict[str, np.ndarray]:
    return dict(np.load(CASES))


def yam_parts(cases: dict[str, np.ndarray]) -> tuple[sk.Chain, list[sk.LinkPoints], list[sk.Obstacle]]:
    """The chain, the points and the obstacles of the YAM arm of the cases."""
    links = [
        sk.Link(f'link{i}', int(parent), origin, int(joint), axis if joint >= 0 else np.array([0.0, 0.0, 1.0]))
        for i, (parent, origin, joint, axis) in enumerate(
            zip(cases['link_parent'], cases['link_origin'], cases['link_joint'], cases['link_axis'], strict=True)
        )
    ]
    first = cases['first']
    points = [
        sk.LinkPoints(int(link), cases['points'][a:b], cases['cover'][a:b], float(clearance))
        for link, a, b, clearance in zip(cases['point_link'], first[:-1], first[1:], cases['clearance'], strict=True)
    ]
    obstacles = [sk.Obstacle(lo, hi) for lo, hi in zip(cases['lower'], cases['upper'], strict=True)]
    return sk.Chain(links), points, obstacles


def yam_checks(cases: dict[str, np.ndarray], obstacles: list[sk.Obstacle] | None = None) -> list[sk.ObstacleCheck]:
    """A check of each arm base of the cases."""
    chain, points, all_obstacles = yam_parts(cases)
    chosen = all_obstacles if obstacles is None else obstacles
    return [sk.ObstacleCheck(chain, points, chosen, base) for base in cases['base_pose']]


def test_the_step_is_the_step_of_the_numpy_check_on_recorded_calls(cases):
    checks = yam_checks(cases)
    steps = np.array([
        checks[arm].clear_step(sent, measured, step, rate, low, high, bool(within))
        for arm, sent, measured, step, rate, low, high, within in zip(
            cases['arm'],
            cases['sent'],
            cases['measured'],
            cases['step'],
            cases['rate'],
            cases['low'],
            cases['high'],
            cases['within_farthest'],
            strict=True,
        )
    ])
    assert np.max(np.abs(steps - cases['out'])) <= TOLERANCE_RAD
    changed = np.any(cases['out'] != cases['step'], axis=1)
    assert changed.sum() >= 100 and (~changed).sum() >= 100  # the cases hold steps that the check cuts, and others


def test_the_least_gap_is_the_least_of_every_point(cases):
    checks = yam_checks(cases)
    least = [checks[arm].least_gap(q) for arm, q in zip(cases['pose_arm'], cases['pose_q'], strict=True)]
    np.testing.assert_allclose(least, cases['pose_least_gap'], rtol=0, atol=1e-12)


def test_no_obstacle_keeps_each_step(cases):
    check = yam_checks(cases, obstacles=[])[0]
    q, step = cases['sent'][0], np.full(6, 0.3)
    assert np.array_equal(check.clear_step(q, q, step, 0.02, -np.ones(6), np.ones(6), True), step)
    assert check.least_gap(q) == np.inf


def test_the_inputs_are_checked(cases):
    check = yam_checks(cases)[0]
    q = cases['sent'][0]
    with pytest.raises(ValueError, match='expected 6 joints'):
        check.clear_step(q, q, np.zeros(5), 0.02, -np.ones(6), np.ones(6), True)
    with pytest.raises(ValueError, match='rate'):
        check.clear_step(q, q, np.zeros(6), -1.0, -np.ones(6), np.ones(6), True)
    with pytest.raises(ValueError, match='not finite'):
        check.least_gap(np.full(6, np.nan))
    with pytest.raises(ValueError, match='lower corner'):
        yam_checks(cases, obstacles=[sk.Obstacle([0.0, 0.0, 0.0], [1.0, 0.0, 1.0])])
    chain, points, obstacles = yam_parts(cases)
    with pytest.raises(ValueError, match='farther than the reach'):
        sk.ObstacleCheck(chain, points, obstacles, params=sk.ObstacleCheckParams(reach=0.1))
    with pytest.raises(ValueError, match='no point'):
        sk.ObstacleCheck(chain, [sk.LinkPoints(2, np.empty((0, 3)), np.empty(0), 0.0)], obstacles)
