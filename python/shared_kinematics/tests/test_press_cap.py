import numpy as np
import pytest
import shared_kinematics as sk

STIFFNESS = np.diag([40.0, 60.0, 50.0, 20.0, 10.0, 5.0])
DOWN = np.array([0.1, 0.5, 0.4, 0.2, 0.0, 0.1])  # the gradient of the height of a pad over a desk
WALL = np.array([0.5, 0.0, 0.1, 0.0, 0.3, 0.0])  # the gradient of its distance from a wall
CAP = 10.0


def lift(gradient: np.ndarray) -> np.ndarray:
    return np.linalg.solve(STIFFNESS, gradient)


def press(gradient: np.ndarray, q: np.ndarray, ref: np.ndarray) -> float:
    return gradient @ (q - ref) / (gradient @ lift(gradient))


def test_at_the_cap_the_step_loses_only_the_part_into_the_side():
    q = np.array([0.0, 1.0, 1.0, 0.0, 0.5, 0.0])
    ref = q - CAP * lift(DOWN)
    into = -0.01 * lift(DOWN)
    along = np.array([1e-3, 0.0, 0.0, 0.0, 1e-3, -1e-3])
    assert DOWN @ along == pytest.approx(0.0, abs=1e-15)

    out = sk.cap_press(gradients=[DOWN], stiffness=STIFFNESS, q=q, ref=ref, next=ref + along + into, cap=CAP)

    np.testing.assert_allclose(out.q, ref + along, atol=1e-12)
    np.testing.assert_allclose(out.on_line, ref, atol=1e-12)
    np.testing.assert_allclose(out.press, [CAP])
    assert out.contact == 0


def test_between_two_sides_neither_goes_past_the_cap():
    q = np.zeros(6)
    ref = q - 5.0 * lift(DOWN) - 5.0 * lift(WALL)
    along = np.array([0.0, 0.04, -0.05, 0.0, 0.05 / 3, 0.0])
    np.testing.assert_allclose([DOWN @ along, WALL @ along], 0.0, atol=1e-15)
    after = ref + along - 8.0 * lift(DOWN) - 8.0 * lift(WALL)

    out = sk.cap_press(gradients=[DOWN, WALL], stiffness=STIFFNESS, q=q, ref=ref, next=after, cap=CAP)

    assert press(DOWN, q, out.q) == pytest.approx(CAP)
    assert press(WALL, q, out.q) == pytest.approx(CAP)
    into = np.linalg.lstsq(np.column_stack([lift(DOWN), lift(WALL)]), out.q - ref - along, rcond=None)
    assert into[1].item() < 1e-20  # the rest of the step is along the two lifts


def test_a_step_with_no_contact_comes_back_bit_for_bit():
    after = np.full(6, 0.1)
    out = sk.cap_press(
        gradients=np.empty((0, 6)), stiffness=STIFFNESS, q=np.zeros(6), ref=np.zeros(6), next=after, cap=CAP
    )
    assert out.q.tolist() == after.tolist()
    assert out.contact is None


def test_an_arm_of_nine_joints_is_refused():
    zero = np.zeros(9)
    with pytest.raises(ValueError, match='at most 8 joints'):
        sk.cap_press(gradients=np.ones((1, 9)), stiffness=np.eye(9), q=zero, ref=zero, next=zero, cap=CAP)


def test_the_scale_of_a_changed_step_keeps_the_speed_cap():
    limits = sk.RateLimits(
        max_speed=np.full(6, 2.0), max_accel=np.full(6, np.inf), lower=np.full(6, -3), upper=np.full(6, 3), max_dt=0.01
    )
    step = np.array([0.08, -0.01, 0.0, 0.0, 0.0, 0.0])
    assert sk.RateLimiter(limits).step_scale(np.zeros(6), step, 0.01) == pytest.approx(0.25)
