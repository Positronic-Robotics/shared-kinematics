// Checks JointSpeedLimits, speed_limits_at, within_share and envelope_within_curve in
// include/shared_kinematics/speed_limits.hpp on the FR3 table of tests/fr3_speed_limits.hpp. Needs only Eigen.

#include <cmath>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "fr3_fixture.hpp"
#include "fr3_speed_limits.hpp"
#include "shared_kinematics/speed_limits.hpp"

namespace {

using Eigen::VectorXd;
using shared_kinematics::EnvelopeCheck;
using shared_kinematics::JointSpeedLimits;
using shared_kinematics::RangeBrake;
using shared_kinematics::RateLimiter;
using shared_kinematics::RateLimits;

constexpr double kInf = std::numeric_limits<double>::infinity();

struct Failure {
  std::string what;
};

void check(bool ok, const std::string& what) {
  if (!ok) throw Failure{what};
}

void check_refused(const std::function<void()>& call, const std::string& what) {
  try {
    call();
  } catch (const std::invalid_argument&) {
    return;
  }
  throw Failure{what + " is not refused"};
}

VectorXd vector_of(const std::array<double, 7>& values) { return Eigen::Map<const VectorXd>(values.data(), 7); }

// The FR3 reference limits of the torque loop with no brake: the URDF range, the table cap, no acceleration cap.
RateLimits fr3_base() {
  RateLimits base;
  base.caps.max_speed = fr3_speed_limits().max_speed;
  base.caps.max_accel = VectorXd::Constant(7, kInf);
  base.caps.max_dt = 0.01;
  base.lower = vector_of(fr3::kLower);
  base.upper = vector_of(fr3::kUpper);
  return base;
}

// The curve of the FR3 table, as a curve of envelope_within_curve.
void table_curve(const VectorXd& q, VectorXd& down, VectorXd& up) {
  shared_kinematics::speed_limits_at(fr3_speed_limits(), q, down, up);
}

void the_curve_is_the_formula_and_minus_the_tolerance_at_rest() {
  const JointSpeedLimits fr3 = fr3_speed_limits();
  VectorXd down(7), up(7);
  shared_kinematics::speed_limits_at(fr3, VectorXd::Zero(7), down, up);
  check(up(0) == 2.62 - 0.001 && down(0) == -2.62 + 0.001, "joint 0 at 0 is not at the flat cap less the tolerance");
  VectorXd q = VectorXd::Zero(7);
  q(0) = 2.7;
  shared_kinematics::speed_limits_at(fr3, q, down, up);
  check(up(0) == std::sqrt(12.0 * (2.7501 - 2.7)) - 0.3 - 0.001, "joint 0 near upper is not on the root");
  q(0) = 2.749;  // sqrt(12 * 0.0011) = 0.115, under the offset 0.3
  shared_kinematics::speed_limits_at(fr3, q, down, up);
  check(up(0) == -0.001, "joint 0 in the rest band of the curve is not -tolerance");
  q(0) = 3.0;  // past the curve limit
  shared_kinematics::speed_limits_at(fr3, q, down, up);
  check(up(0) == -0.001 && std::isfinite(down(0)), "joint 0 past the curve limit is not -tolerance");
}

void within_share_keeps_the_dt_0_speed_at_the_share_of_the_curve() {
  JointSpeedLimits fr3 = fr3_speed_limits();
  RateLimits base = fr3_base();
  base.lower = fr3.lower;
  base.upper = fr3.upper;
  base.caps.max_speed(1) = 1.0;
  const RateLimits limits = shared_kinematics::within_share(base, fr3, 0.8);
  check(limits.caps.max_speed(1) == 1.0, "a base cap under the share is not kept");
  check(limits.caps.max_speed(0) == 0.8 * (2.62 - 0.001), "the cap is not the share of the curve cap");
  check(limits.caps.brake->accel(0) == 0.8 * 0.8 * 6.0 && limits.caps.brake->offset(0) == 0.8 * (0.3 + 0.001),
        "the brake of joint 0 is not the share of the curve");
  const RateLimiter limiter(limits);
  VectorXd down(7), up(7);
  for (int i = 0; i <= 2000; ++i) {
    const VectorXd q = fr3.lower + (fr3.upper - fr3.lower) * (i / 2000.0);
    shared_kinematics::speed_limits_at(fr3, q, down, up);
    for (int j = 0; j < 7; ++j) {
      const RateLimiter::RangeSpeeds range = limiter.range_speeds(j, q(j), 0.0);
      const std::string at = "joint " + std::to_string(j) + " at " + std::to_string(q(j));
      if (up(j) > 0 && up(j) < fr3.max_speed(j) - fr3.tolerance)
        check(std::abs(range.up - 0.8 * up(j)) <= 1e-12, at + ": the brake toward upper is not 0.8 of the curve");
      if (up(j) <= 0) check(range.up == 0, at + ": the brake toward upper is not 0 where the curve is not above 0");
      if (down(j) < 0 && down(j) > -(fr3.max_speed(j) - fr3.tolerance))
        check(std::abs(range.down - 0.8 * down(j)) <= 1e-12, at + ": the brake toward lower is not 0.8 of the curve");
    }
  }
}

void within_share_refuses_a_base_outside_the_curve_a_base_with_a_brake_and_a_share_outside_0_1() {
  const JointSpeedLimits fr3 = fr3_speed_limits();
  check(shared_kinematics::within_share(fr3_base(), fr3, 1.0).caps.brake.has_value(), "share 1 gives no brake");
  RateLimits low = fr3_base();
  low.lower(2) = -2.91;
  check_refused([&] { shared_kinematics::within_share(low, fr3, 0.8); }, "a base lower under the curve lower");
  RateLimits high = fr3_base();
  high.upper(3) = -0.14;
  check_refused([&] { shared_kinematics::within_share(high, fr3, 0.8); }, "a base upper over the curve upper");
  RateLimits braked = fr3_base();
  braked.caps.brake = RangeBrake{VectorXd::Constant(7, 1.0), VectorXd::Zero(7)};
  check_refused([&] { shared_kinematics::within_share(braked, fr3, 0.8); }, "a base with a brake");
  RateLimits slow = fr3_base();
  slow.caps.max_accel = VectorXd::Constant(7, 1.0);
  check_refused([&] { shared_kinematics::within_share(slow, fr3, 0.8); }, "a max_accel under the brake accel");
  for (const double share : {0.0, -0.5, 1.0 + 1e-12, std::nan("")})
    check_refused([&] { shared_kinematics::within_share(fr3_base(), fr3, share); },
                  "share " + std::to_string(share));
}

void joint_speed_limits_with_no_meaning_are_refused() {
  const std::vector<std::pair<std::string, std::function<void(JointSpeedLimits&)>>> cases = {
      {"a short max_speed", [](JointSpeedLimits& l) { l.max_speed = VectorXd::Ones(6); }},
      {"a short brake offset", [](JointSpeedLimits& l) { l.brake.offset = VectorXd::Ones(6); }},
      {"a tolerance under 0", [](JointSpeedLimits& l) { l.tolerance = -0.001; }},
      {"a max_speed at the tolerance", [](JointSpeedLimits& l) { l.max_speed(2) = l.tolerance; }},
      {"an infinite max_speed", [](JointSpeedLimits& l) { l.max_speed(2) = kInf; }},
      {"a brake accel of 0", [](JointSpeedLimits& l) { l.brake.accel(4) = 0.0; }},
      {"an infinite brake accel", [](JointSpeedLimits& l) { l.brake.accel(4) = kInf; }},
      {"a brake offset under 0", [](JointSpeedLimits& l) { l.brake.offset(4) = -0.1; }},
      {"an infinite lower", [](JointSpeedLimits& l) { l.lower(5) = -kInf; }},
      {"a lower over the upper", [](JointSpeedLimits& l) { l.lower(5) = 5.0; }},
  };
  for (const auto& [what, change] : cases) {
    JointSpeedLimits fr3 = fr3_speed_limits();
    change(fr3);
    VectorXd down(7), up(7);
    check_refused([&] { shared_kinematics::speed_limits_at(fr3, VectorXd::Zero(7), down, up); }, what);
  }
  VectorXd down(6), up(7);
  check_refused([&] { shared_kinematics::speed_limits_at(fr3_speed_limits(), VectorXd::Zero(7), down, up); },
                "a short output");
}

void the_fr3_envelope_fits_the_table_curve_at_20001_points_and_not_at_1001() {
  const RateLimits limits = shared_kinematics::within_share(fr3_base(), fr3_speed_limits(), 0.8);
  const EnvelopeCheck fine = shared_kinematics::envelope_within_curve(limits, table_curve, 0.8, 20001);
  check(fine.within, "the envelope does not fit the table curve at 20001 points");
  check(fine.worst_up.maxCoeff() <= 0.8 + 1e-12 && fine.worst_down.maxCoeff() <= 0.8 + 1e-12,
        "the worst ratio is above 0.8");
  // The grid spacing of 1001 points is above the least URDF inset, 3.6 mrad.
  check(!shared_kinematics::envelope_within_curve(limits, table_curve, 0.8, 1001).within,
        "the envelope fits at 1001 points");
}

void an_envelope_with_no_inset_from_the_curve_range_fails() {
  const JointSpeedLimits fr3 = fr3_speed_limits();
  RateLimits base = fr3_base();
  base.lower = fr3.lower;
  base.upper = fr3.upper;
  const RateLimits limits = shared_kinematics::within_share(base, fr3, 0.8);
  check(!shared_kinematics::envelope_within_curve(limits, table_curve, 0.8, 20001).within,
        "an envelope with no URDF inset fits");
}

void a_curve_that_falls_with_the_distance_to_a_side_is_refused() {
  const RateLimits limits = shared_kinematics::within_share(fr3_base(), fr3_speed_limits(), 0.8);
  const auto falls = [](const VectorXd& q, VectorXd& down, VectorXd& up) {
    table_curve(q, down, up);
    up(3) = 1.0 + q(3);  // rises toward upper
  };
  check_refused([&] { shared_kinematics::envelope_within_curve(limits, falls, 0.8, 101); }, "a falling curve");
}

void a_speed_above_0_where_the_curve_is_at_or_under_0_fails() {
  const RateLimits limits = shared_kinematics::within_share(fr3_base(), fr3_speed_limits(), 0.8);
  const auto wide_rest = [](const VectorXd& q, VectorXd& down, VectorXd& up) {
    table_curve(q, down, up);
    if (q(0) > 2.5) up(0) = -0.001;  // a rest band of 0.24 rad toward upper
  };
  const EnvelopeCheck out = shared_kinematics::envelope_within_curve(limits, wide_rest, 0.8, 20001);
  check(!out.within && out.worst_up(0) == kInf, "a speed above 0 where the curve is under 0 fits");
}

void a_speed_at_exactly_the_share_of_the_curve_fits() {
  RateLimits limits;
  limits.caps.max_speed = VectorXd::Constant(1, 0.8 * 3.0);
  limits.caps.max_accel = VectorXd::Constant(1, kInf);
  limits.caps.max_dt = 0.01;
  limits.lower = VectorXd::Constant(1, -1.0);
  limits.upper = VectorXd::Constant(1, 1.0);
  check(0.8 * 3.0 / 3.0 > 0.8, "the quotient of this case does not round above the share");
  const auto flat = [](const VectorXd&, VectorXd& down, VectorXd& up) {
    down(0) = -3.0;
    up(0) = 3.0;
  };
  check(shared_kinematics::envelope_within_curve(limits, flat, 0.8, 11).within, "a speed at 0.8 of the curve fails");
}

}  // namespace

int main() {
  const std::vector<std::pair<std::string, std::function<void()>>> tests = {
      {"the_curve_is_the_formula_and_minus_the_tolerance_at_rest",
       the_curve_is_the_formula_and_minus_the_tolerance_at_rest},
      {"within_share_keeps_the_dt_0_speed_at_the_share_of_the_curve",
       within_share_keeps_the_dt_0_speed_at_the_share_of_the_curve},
      {"within_share_refuses_a_base_outside_the_curve_a_base_with_a_brake_and_a_share_outside_0_1",
       within_share_refuses_a_base_outside_the_curve_a_base_with_a_brake_and_a_share_outside_0_1},
      {"joint_speed_limits_with_no_meaning_are_refused", joint_speed_limits_with_no_meaning_are_refused},
      {"the_fr3_envelope_fits_the_table_curve_at_20001_points_and_not_at_1001",
       the_fr3_envelope_fits_the_table_curve_at_20001_points_and_not_at_1001},
      {"an_envelope_with_no_inset_from_the_curve_range_fails", an_envelope_with_no_inset_from_the_curve_range_fails},
      {"a_curve_that_falls_with_the_distance_to_a_side_is_refused",
       a_curve_that_falls_with_the_distance_to_a_side_is_refused},
      {"a_speed_above_0_where_the_curve_is_at_or_under_0_fails",
       a_speed_above_0_where_the_curve_is_at_or_under_0_fails},
      {"a_speed_at_exactly_the_share_of_the_curve_fits", a_speed_at_exactly_the_share_of_the_curve_fits},
  };
  int failed = 0;
  for (const auto& [name, test] : tests) {
    try {
      test();
      std::cout << "PASS " << name << "\n";
    } catch (const Failure& f) {
      std::cout << "FAIL " << name << ": " << f.what << "\n";
      ++failed;
    } catch (const std::exception& e) {
      std::cout << "FAIL " << name << ": " << e.what() << "\n";
      ++failed;
    }
  }
  std::cout << tests.size() - failed << " passed, " << failed << " failed\n";
  return failed == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
