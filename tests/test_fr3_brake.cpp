// Checks the FR3 table of tests/fr3_speed_limits.hpp and the steps of a RateLimiter within 0.8 of it against
// franka/rate_limiting.h of libfranka 0.15.3 (.github/scripts/fetch-libfranka-header.sh fetches it).

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include <franka/rate_limiting.h>

#include "fr3_fixture.hpp"
#include "fr3_speed_limits.hpp"
#include "shared_kinematics/speed_limits.hpp"

namespace {

using Eigen::VectorXd;
using shared_kinematics::RateLimiter;
using shared_kinematics::RateLimits;
using shared_kinematics::RateStep;

constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr double kShare = 0.8;
constexpr double kRounding = 1e-12;  // rad/s
constexpr int kPoints = 20001;

struct Failure {
  std::string what;
};

void check(bool ok, const std::string& what) {
  if (!ok) throw Failure{what};
}

// The libfranka curve: the most speed toward lower (0 or less) and toward upper.
void franka_curve(const VectorXd& q, VectorXd& down, VectorXd& up) {
  std::array<double, 7> at{};
  for (int j = 0; j < 7; ++j) at[j] = q(j);
  const std::array<double, 7> lower = franka::computeLowerLimitsJointVelocity(at);
  const std::array<double, 7> upper = franka::computeUpperLimitsJointVelocity(at);
  for (int j = 0; j < 7; ++j) {
    down(j) = lower[j];
    up(j) = upper[j];
  }
}

VectorXd vector_of(const std::array<double, 7>& values) { return Eigen::Map<const VectorXd>(values.data(), 7); }

// The FR3 reference limits within 0.8 of the table: the URDF range, the table cap, and `max_accel` (+inf: no cap).
RateLimits fr3_reference(const VectorXd& max_accel) {
  RateLimits base;
  base.caps.max_speed = fr3_speed_limits().max_speed;
  base.caps.max_accel = max_accel;
  base.caps.max_dt = 0.01;
  base.lower = vector_of(fr3::kLower);
  base.upper = vector_of(fr3::kUpper);
  return shared_kinematics::within_share(base, fr3_speed_limits(), kShare);
}

// The torque loop limiter (no acceleration cap), and a limiter whose backstop brake holds a fast start.
std::vector<std::pair<std::string, RateLimiter>> limiters() {
  return {{"no acceleration cap", RateLimiter(fr3_reference(VectorXd::Constant(7, kInf)))},
          {"an acceleration cap", RateLimiter(fr3_reference(fr3_speed_limits().brake.accel))}};
}

std::string excess(double x) {
  std::ostringstream out;
  out << std::scientific << x << " rad/s";
  return out.str();
}

// Each joint of a step from q moves toward a side at most 0.8 of the curve at both ends of the step, and stays where
// the curve is at or under 0.
void check_step(const VectorXd& q, const RateStep& step, const std::function<std::string()>& at) {
  VectorXd down(7), up(7);
  for (const VectorXd* point : {&q, &step.q}) {
    franka_curve(*point, down, up);
    for (int j = 0; j < 7; ++j) {
      const double speed = std::abs(step.dq(j));
      const double curve = step.dq(j) > 0 ? up(j) : -down(j);
      if (curve <= 0 ? speed == 0 : speed <= kShare * curve + kRounding) continue;
      throw Failure{at() + " joint " + std::to_string(j) + " at speed " + std::to_string(step.dq(j)) + " is " +
                    excess(speed - kShare * std::max(curve, 0.0)) + " over 0.8 of the curve"};
    }
  }
}

void the_table_curve_is_the_libfranka_curve() {
  const shared_kinematics::JointSpeedLimits fr3 = fr3_speed_limits();
  VectorXd q(7), down(7), up(7), franka_down(7), franka_up(7);
  const VectorXd from = fr3.lower.array() - 0.01, to = fr3.upper.array() + 0.01;
  for (int i = 0; i < kPoints; ++i) {
    q = from + (to - from) * (static_cast<double>(i) / (kPoints - 1));
    shared_kinematics::speed_limits_at(fr3, q, down, up);
    franka_curve(q, franka_down, franka_up);
    check((down - franka_down).cwiseAbs().maxCoeff() <= kRounding, "toward lower at point " + std::to_string(i));
    check((up - franka_up).cwiseAbs().maxCoeff() <= kRounding, "toward upper at point " + std::to_string(i));
  }
}

void the_fr3_envelope_fits_the_libfranka_curve() {
  const RateLimits limits = fr3_reference(VectorXd::Constant(7, kInf));
  const auto out = shared_kinematics::envelope_within_curve(limits, franka_curve, kShare, kPoints);
  check(out.within, "the envelope does not fit the libfranka curve");
  std::cout << "  worst ratio toward lower " << out.worst_down.maxCoeff() << ", toward upper "
            << out.worst_up.maxCoeff() << "\n";
}

// The steps of joint j from q toward each side, from rest and from the speed cap, at each tick length.
void check_steps_toward_the_sides(const std::string& name, const RateLimiter& limiter, int j, const VectorXd& q) {
  const RateLimits& limits = limiter.limits();
  for (const double dt : {0.0005, 0.001, 0.002, 0.01}) {
    for (const double side : {-1.0, 1.0}) {
      VectorXd goal = q;
      goal(j) = side > 0 ? limits.upper(j) : limits.lower(j);
      for (const double start : {0.0, side * limits.caps.max_speed(j)}) {
        VectorXd dq = VectorXd::Zero(7);
        dq(j) = start;
        check_step(q, limiter.step(q, dq, goal, dt),
                   [&] { return name + ", dt " + std::to_string(dt) + ", q " + std::to_string(q(j)) + ","; });
      }
    }
  }
}

void each_step_toward_a_side_keeps_0_8_of_the_curve_at_both_ends() {
  for (const auto& [name, limiter] : limiters()) {
    const RateLimits& limits = limiter.limits();
    for (int j = 0; j < 7; ++j) {
      for (int i = 0; i < kPoints; ++i) {
        VectorXd q = VectorXd::Zero(7).cwiseMax(limits.lower).cwiseMin(limits.upper);
        q(j) = limits.lower(j) + (limits.upper(j) - limits.lower(j)) * (static_cast<double>(i) / (kPoints - 1));
        check_steps_toward_the_sides(name, limiter, j, q);
      }
    }
  }
}

void random_steps_keep_0_8_of_the_curve_at_both_ends() {
  std::mt19937 rng(2518);
  std::uniform_real_distribution<double> unit(0.0, 1.0);
  for (const auto& [name, limiter] : limiters()) {
    const RateLimits& limits = limiter.limits();
    for (int n = 0; n < 200000; ++n) {
      VectorXd q(7), dq(7), goal(7);
      for (int j = 0; j < 7; ++j) {
        // 5 mrad past each side of the range: on some joints past the curve limit too.
        const double low = limits.lower(j) - 0.005, high = limits.upper(j) + 0.005;
        q(j) = low + (high - low) * unit(rng);
        goal(j) = low + (high - low) * unit(rng);
        dq(j) = limits.caps.max_speed(j) * (2 * unit(rng) - 1);
      }
      // From 0.5 ms: at a shorter tick, the rounding of q in a step passes 1e-12 rad/s of speed.
      const double dt = 0.0005 + 0.0115 * unit(rng);
      check_step(q, limiter.step(q, dq, goal, dt),
                 [&] { return name + ", case " + std::to_string(n) + ", dt " + std::to_string(dt) + ","; });
    }
  }
}

}  // namespace

int main() {
  const std::vector<std::pair<std::string, std::function<void()>>> tests = {
      {"the_table_curve_is_the_libfranka_curve", the_table_curve_is_the_libfranka_curve},
      {"the_fr3_envelope_fits_the_libfranka_curve", the_fr3_envelope_fits_the_libfranka_curve},
      {"each_step_toward_a_side_keeps_0_8_of_the_curve_at_both_ends",
       each_step_toward_a_side_keeps_0_8_of_the_curve_at_both_ends},
      {"random_steps_keep_0_8_of_the_curve_at_both_ends", random_steps_keep_0_8_of_the_curve_at_both_ends},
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
