// Checks when the press limit slows a pad and where a target that presses too hard goes, on an FR3 with a desk.

#include <cmath>
#include <functional>
#include <iostream>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "fr3_fixture.hpp"
#include "heap_count.hpp"

namespace {

using shared_kinematics::ArmModel;
using shared_kinematics::Distances;
using shared_kinematics::Guard;
using shared_kinematics::Opening;
using shared_kinematics::PadPress;
using shared_kinematics::PadRise;
using shared_kinematics::PressLimit;
using shared_kinematics::PressParams;
using shared_kinematics::SideKind;

struct Failure {
  std::string what;
};

void check(bool ok, const std::string& what) {
  if (!ok) throw Failure{what};
}

void near(double a, double b, double tolerance, const std::string& what) {
  if (!(std::abs(a - b) <= tolerance)) throw Failure{what + ": " + std::to_string(a) + ", not " + std::to_string(b)};
}

constexpr double CAP = 10.0;
constexpr double TOUCH = 0.05;
constexpr double PAD_ALLOWANCE = 0.03;

// The joint stiffness of the FR3 position loop, Nm/rad.
Eigen::VectorXd fr3_stiffness() {
  Eigen::VectorXd k(7);
  k << 3000, 3000, 3000, 2500, 2500, 2000, 2000;
  return k;
}

// The FR3 with a finger for its pad point: closed, it is a 10 mm cube there, and open 50 mm along the flange x axis.
ArmModel model_with_finger() {
  ArmModel model = fr3::model();
  shared_kinematics::Body& pads = model.bodies.back();
  pads.capsule.b = fr3::kPadPoint + Eigen::Vector3d(0.05, 0, 0);
  pads.capsule.radius = 0.01;
  pads.hull.resize(8, 3);
  for (int k = 0; k < 8; ++k)
    pads.hull.row(k) = fr3::kPadPoint + 0.005 * Eigen::Vector3d(k & 1 ? 1 : -1, k & 2 ? 1 : -1, k & 4 ? 1 : -1);
  pads.hull_offsets = {{0.0, {0, 0, 0}}, {1.0, {0.05, 0, 0}}};
  return model;
}

// An arm that rests with its pad `height` m over the desk side, and the joint reference that it holds. The gripper is
// at `opening`.
struct Rest {
  Guard guard;
  Eigen::VectorXd q;
  Eigen::VectorXd stiffness;
  PressLimit limit;
  Guard::Scratch scratch;
  Opening opening;
  Distances at;

  Rest(ArmModel model, const Eigen::VectorXd& joints, const Eigen::VectorXd& k, double height,
       const Opening& opening_ = {})
      : guard(model, {fr3::side("desk", SideKind::kSurface, {0, 0, 1},
                                {0, 0, pad_point(model, joints).z() - height}, PAD_ALLOWANCE)}),
        q(joints), stiffness(k), limit(k), opening(opening_) {
    guard.distances(q, scratch, at, {}, opening);
  }
  explicit Rest(double height = 0.0) : Rest(fr3::model(), fr3::low(), fr3_stiffness(), height) {}

  static Eigen::Vector3d pad_point(const ArmModel& model, const Eigen::VectorXd& joints) {
    return model.base_pose * model.chain.frames(joints)[fr3::kFlange] * fr3::kPadPoint;
  }
  const Eigen::VectorXd& gradient() const { return at.planes.back().gradient; }
  double compliance() const { return gradient().dot(stiffness.cwiseInverse().cwiseProduct(gradient())); }
  // The reference with which the joint springs press the pad with `newtons`.
  Eigen::VectorXd pressing(double newtons) const {
    return q - newtons * stiffness.cwiseInverse().cwiseProduct(gradient());
  }
  // The joints with the pad `down` m lower. It leaves a read with no press.
  Eigen::VectorXd lower(double down) {
    read(0.0);
    return limit.raised(guard, q, PadRise{0, at.planes.back().distance - down, -down}, scratch);
  }
  const PadPress& read(double newtons, std::optional<double> force = 0.0) {
    const auto& pads = limit.read(
        guard, at.planes, q, pressing(newtons), [&](const Eigen::Vector3d&) { return force; }, opening);
    check(pads.size() == 1, "the box does not have one pad that may pass a side");
    return pads.front();
  }
  double distance_at(const Eigen::VectorXd& joints) const {
    return guard.distances(joints, {}, opening).planes.back().distance;
  }
  std::optional<PadRise> yield(const Eigen::VectorXd& end) { return limit.yield(guard, end, CAP, scratch); }
};

void the_press_is_that_of_the_joint_springs_on_each_arm() {
  Eigen::VectorXd six(6);
  six << 80, 80, 80, 10, 10, 10;
  for (Rest rest : {Rest(), Rest(fr3::six_joint_model(), fr3::six_of(fr3::low()), six, 0.0)}) {
    const PadPress& pad = rest.read(7.0);
    near(pad.press, 7.0, 1e-9, "the press");
    near(pad.distance, 0.0, 1e-9, "the height of the arm");
    near(pad.height, -7.0 * rest.compliance(), 1e-12, "the height of the reference");
    // The arm gives way by the compliance times the force that pushes the pad up.
    const Eigen::VectorXd pushed = rest.pressing(-1.0) - rest.q;
    near(rest.gradient().dot(pushed), rest.compliance(), 1e-12, "the compliance");
  }
}

void a_part_that_may_not_pass_its_side_is_no_pad() {
  Rest rest;
  for (auto& row : rest.at.planes) row.floor = 0.0;
  const auto none = [](const Eigen::Vector3d&) { return std::optional<double>(); };
  check(rest.limit.read(rest.guard, rest.at.planes, rest.q, rest.q, none).empty(), "a part at its floor is a pad");
}

void the_force_is_read_along_the_normal_in_the_base_frame() {
  Eigen::Isometry3d tilted = Eigen::Isometry3d::Identity();
  tilted.linear() = Eigen::AngleAxisd(0.4, Eigen::Vector3d::UnitX()).toRotationMatrix();
  Rest rest(fr3::model(tilted), fr3::low(), fr3_stiffness(), 0.0);
  Eigen::Vector3d seen = Eigen::Vector3d::Zero();
  rest.limit.read(rest.guard, rest.at.planes, rest.q, rest.q, [&](const Eigen::Vector3d& n) {
    seen = n;
    return std::optional<double>(1.0);
  });
  near((tilted.linear() * seen - Eigen::Vector3d::UnitZ()).norm(), 0.0, 1e-12, "the normal");
}

void a_pad_slows_from_half_of_the_stop_press_and_stops_there() {
  Rest rest;
  const auto speed = [&](double newtons, std::optional<double> force) {
    const PadPress pad = rest.read(newtons, force);
    return rest.limit.most_speed(pad, pad.height, CAP, TOUCH);
  };
  near(speed(4.4, 0.0), TOUCH, 1e-12, "the speed under half of the stop press");
  near(speed(6.75, 0.0), 0.5 * TOUCH, 1e-9, "the speed at three quarters of the stop press");
  near(speed(6.75, 9.0), 0.0, 0.0, "the speed at a measured force at the stop press");
  near(speed(9.0, 0.0), 0.0, 0.0, "the speed at the stop press");
}

void the_limit_acts_only_near_the_side_and_low_only_with_a_reading() {
  Rest rest;
  const PadPress seen = rest.read(9.5), blind = rest.read(0.0, std::nullopt);
  check(std::isinf(rest.limit.most_speed(seen, 0.026, CAP, TOUCH)), "the limit slows a pad over its zone");
  near(rest.limit.most_speed(blind, 0.011, CAP, TOUCH), TOUCH, 1e-12, "the speed with no reading, high");
  near(rest.limit.most_speed(blind, 0.009, CAP, TOUCH), 0.0, 0.0, "the speed with no reading, low");
}

void a_deep_target_yields_near_the_cap_to_a_lower_press() {
  Rest rest;
  const Eigen::VectorXd deep = rest.lower(0.02);
  rest.read(8.4);
  check(!rest.yield(deep), "a target yields under the yield press");
  rest.read(8.6);
  const auto rise = rest.yield(deep);
  check(rise.has_value(), "a deep target does not yield");
  near(rise->level, -8.0 * rest.compliance(), 1e-9, "the height of the target that yielded");
  check(!rest.yield(rest.q), "a target at the height of the arm yields");
}

void a_press_that_yielded_is_one_press_until_it_is_released() {
  Rest rest;
  const Eigen::VectorXd deep = rest.lower(0.02);
  rest.read(8.6);
  check(rest.yield(deep).has_value(), "a deep target does not yield");
  rest.read(6.0);
  check(rest.yield(deep).has_value(), "a new target in the same press does not yield");
  rest.read(4.0);
  rest.yield(rest.q);
  rest.read(6.0);
  check(!rest.yield(deep), "a target yields after the release");
}

void a_measured_force_near_the_cap_lets_the_reference_go_no_deeper() {
  Rest rest;
  const Eigen::VectorXd deep = rest.lower(0.02);
  const double height = rest.read(2.0, 9.0).height;
  const auto rise = rest.yield(deep);
  check(rise.has_value(), "a deep target does not yield");
  check(rise->level >= height && rise->level < height + 1e-4, "the target does not yield to the height now");
}

void a_raised_target_keeps_its_place_along_the_side_and_the_turn_of_the_hand() {
  Rest rest;
  const Eigen::VectorXd deep = rest.lower(0.04);
  rest.read(8.6);
  const auto rise = rest.yield(deep);
  check(rise.has_value(), "a deep target does not yield");
  const Eigen::VectorXd up = rest.limit.raised(rest.guard, deep, *rise, rest.scratch);
  const auto hand = [&](const Eigen::VectorXd& q) { return rest.guard.model().chain.frames(q)[fr3::kFlange]; };
  const Eigen::Vector3d moved = hand(up).translation() - hand(deep).translation();
  near(rest.guard.distances(up).planes.back().distance, rise->level, 1e-5, "the height of the pad");
  near(moved.head<2>().norm(), 0.0, 2e-3, "the way along the side");
  near((hand(up).linear() - hand(deep).linear()).norm(), 0.0, 1e-3, "the turn of the hand");
}

void a_target_of_a_tilted_closed_finger_meets_the_side_at_the_closed_finger() {
  Eigen::VectorXd tilted = fr3::low();
  tilted(5) -= 0.4;
  Rest rest(model_with_finger(), tilted, fr3_stiffness(), 0.0, 0.0);
  const Eigen::VectorXd deep = rest.lower(0.02);
  near(rest.distance_at(deep), rest.at.planes.back().distance - 0.02, 1e-5, "the height of a lowered finger");
  rest.read(8.6);
  const auto rise = rest.yield(deep);
  check(rise.has_value(), "a deep target does not yield");
  near(rise->rise, 0.02 - 8.0 * rest.compliance(), 2e-5, "the rise");
  near(rest.distance_at(rest.limit.raised(rest.guard, deep, *rise, rest.scratch)), rise->level, 1e-5,
       "the height of the raised finger");
  check(!rest.yield(rest.q), "a target at the height of the arm yields");
}

void after_the_first_read_it_takes_no_heap_memory() {
  Rest rest;
  const Eigen::VectorXd deep = rest.lower(0.02), ref = rest.pressing(8.6);
  int rises = 0;
  const auto tick = [&](const Eigen::VectorXd& ref, const Eigen::VectorXd& end) {
    rest.limit.read(rest.guard, rest.at.planes, rest.q, ref, [](const Eigen::Vector3d&) { return std::optional(0.0); });
    if (const auto rise = rest.limit.yield(rest.guard, end, CAP, rest.scratch)) {
      rest.limit.raised(rest.guard, end, *rise, rest.scratch);
      ++rises;
    }
  };
  // A limit of its own: the target above comes from a call of raised().
  rest.limit = PressLimit(rest.stiffness);
  rest.limit.read(rest.guard, rest.at.planes, rest.q, rest.q,
                  [](const Eigen::Vector3d&) { return std::optional(0.0); });
  const long before = heap_allocations;
  tick(ref, deep);
  const long made = heap_allocations - before;
  check(made == 0, std::to_string(made) + " heap allocations in a tick");
  check(rises == 1, "a deep target does not yield");
}

void bad_input_is_refused() {
  const auto refused = [](const std::function<void()>& make) {
    try {
      make();
    } catch (const std::invalid_argument&) {
      return true;
    }
    return false;
  };
  check(refused([] { PressLimit(Eigen::VectorXd::Zero(7)); }), "a stiffness of 0 passes");
  check(refused([] {
          PressParams params;
          params.hold_share = 0.9;
          PressLimit(fr3_stiffness(), params);
        }),
        "a hold share over the yield share passes");
  check(refused([] {
          Rest rest;
          const Eigen::VectorXd six = Eigen::VectorXd::Zero(6);
          rest.limit.read(rest.guard, rest.at.planes, six, six,
                          [](const Eigen::Vector3d&) { return std::optional<double>(); });
        }),
        "joints of another arm pass");

  const double nan = std::numeric_limits<double>::quiet_NaN(), inf = std::numeric_limits<double>::infinity();
  Rest rest;
  const PadPress pad = rest.read(0.0);
  for (const double cap : {0.0, -1.0, nan}) {
    const std::string name = " with a press cap of " + std::to_string(cap);
    check(refused([&] { rest.limit.speed_share(pad, cap); }), "a speed share passes" + name);
    check(refused([&] { rest.limit.most_speed(pad, 0.0, cap, TOUCH); }), "a speed passes" + name);
    check(refused([&] { rest.limit.yield(rest.guard, rest.q, cap, rest.scratch); }), "a target passes" + name);
  }
  near(rest.limit.most_speed(pad, 0.0, inf, TOUCH), TOUCH, 0.0, "the speed with no press cap");
  check(refused([&] { rest.limit.most_speed(pad, nan, CAP, TOUCH); }), "a height that is NaN passes");
  for (const double touch : {-1.0, nan})
    check(refused([&] { rest.limit.most_speed(pad, 0.0, CAP, touch); }), "a bad touch speed passes");
  check(refused([&] { rest.read(nan); }), "a joint reference that is NaN passes");
  check(refused([&] { rest.read(0.0, nan); }), "a measured force that is NaN passes");
  rest.read(0.0);
  for (const PadRise& to : {PadRise{0, nan, 0.01}, PadRise{0, 0.0, nan}})
    check(refused([&] { rest.limit.raised(rest.guard, rest.q, to, rest.scratch); }), "a rise that is NaN passes");
}

}  // namespace

int main() {
  const std::vector<std::pair<std::string, std::function<void()>>> tests = {
      {"the_press_is_that_of_the_joint_springs_on_each_arm", the_press_is_that_of_the_joint_springs_on_each_arm},
      {"a_part_that_may_not_pass_its_side_is_no_pad", a_part_that_may_not_pass_its_side_is_no_pad},
      {"the_force_is_read_along_the_normal_in_the_base_frame", the_force_is_read_along_the_normal_in_the_base_frame},
      {"a_pad_slows_from_half_of_the_stop_press_and_stops_there",
       a_pad_slows_from_half_of_the_stop_press_and_stops_there},
      {"the_limit_acts_only_near_the_side_and_low_only_with_a_reading",
       the_limit_acts_only_near_the_side_and_low_only_with_a_reading},
      {"a_deep_target_yields_near_the_cap_to_a_lower_press", a_deep_target_yields_near_the_cap_to_a_lower_press},
      {"a_press_that_yielded_is_one_press_until_it_is_released",
       a_press_that_yielded_is_one_press_until_it_is_released},
      {"a_measured_force_near_the_cap_lets_the_reference_go_no_deeper",
       a_measured_force_near_the_cap_lets_the_reference_go_no_deeper},
      {"a_raised_target_keeps_its_place_along_the_side_and_the_turn_of_the_hand",
       a_raised_target_keeps_its_place_along_the_side_and_the_turn_of_the_hand},
      {"a_target_of_a_tilted_closed_finger_meets_the_side_at_the_closed_finger",
       a_target_of_a_tilted_closed_finger_meets_the_side_at_the_closed_finger},
      {"after_the_first_read_it_takes_no_heap_memory", after_the_first_read_it_takes_no_heap_memory},
      {"bad_input_is_refused", bad_input_is_refused},
  };
  int failed = 0;
  for (const auto& [name, test] : tests) {
    try {
      test();
      std::cout << "PASS " << name << "\n";
    } catch (const Failure& f) {
      std::cout << "FAIL " << name << ": " << f.what << "\n";
      ++failed;
    }
  }
  std::cout << tests.size() - failed << " passed, " << failed << " failed\n";
  return failed == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
