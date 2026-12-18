// Checks that RateLimiter::step_into and goal_within_range_into take no heap memory after the first call, as a
// control loop of 1 kHz needs. Needs only Eigen.

#include <algorithm>
#include <cmath>
#include <functional>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "heap_count.hpp"
#include "shared_kinematics/rate_limiter.hpp"

namespace {

using Eigen::VectorXd;
using shared_kinematics::RangeBrake;
using shared_kinematics::RateLimiter;
using shared_kinematics::RateLimits;
using shared_kinematics::RateStep;
using Vector7d = Eigen::Matrix<double, 7, 1>;

constexpr double kInf = std::numeric_limits<double>::infinity();

struct Failure {
  std::string what;
};

void check(bool ok, const std::string& what) {
  if (!ok) throw Failure{what};
}

// FR3-like caps with a range brake that binds before the stop at max_accel. With no max_accel, the caps of a torque
// loop reference.
RateLimits fr3_like(double max_accel) {
  RateLimits limits;
  limits.caps.max_speed = VectorXd::Constant(7, 1.0);
  limits.caps.max_accel = VectorXd::Constant(7, max_accel);
  limits.caps.max_dt = 0.01;
  limits.caps.brake = RangeBrake{VectorXd::Constant(7, 2.0), VectorXd::Constant(7, 0.2)};
  limits.lower = (VectorXd(7) << -2.74, -1.78, -2.90, -3.04, -2.80, 0.54, -3.02).finished();
  limits.upper = (VectorXd(7) << 2.74, 1.78, 2.90, -0.15, 2.80, 4.52, 3.02).finished();
  return limits;
}

struct Case {
  std::string name;
  Vector7d q, dq, goal;
  double dt;
  std::function<bool(const RateStep&)> shows;  // the step has the feature that the case names
};

// A step on a line, a brake on the line, a goal cut to the goal range, a backstop after an acceleration cut, a late
// tick and a hold, for a limiter with max_accel `accel`.
std::vector<Case> cases(double accel) {
  const RateLimits l = fr3_like(accel);
  Vector7d mid, near_lower, past_band, fast;
  for (int j = 0; j < 7; ++j) mid(j) = 0.5 * (l.lower(j) + l.upper(j));
  near_lower = mid;
  near_lower(3) = l.lower(3) + 0.05;
  past_band = mid;
  past_band(3) = l.lower(3) - 0.3;
  fast = Vector7d::Zero();
  fast(3) = -1.0;
  const Vector7d rest = Vector7d::Zero(), far = mid + Vector7d::Constant(0.4);
  Vector7d toward_lower = near_lower;
  toward_lower(0) += 0.05;
  toward_lower(3) = l.lower(3) + 0.02;
  const auto sets_joint_3 = [](const RateStep& s) {
    return std::find(s.joint_limit.begin(), s.joint_limit.end(), 3) != s.joint_limit.end();
  };
  std::vector<Case> out = {
      {"a step on the line", mid, rest, far, 0.001, [](const RateStep& s) { return s.joint_limit.empty(); }},
      {"a brake on the line", near_lower, rest, toward_lower, 0.001, sets_joint_3},
      {"a goal cut to the goal range", mid, rest, past_band, 0.001, sets_joint_3},
      {"a late tick", mid, rest, far, 0.05, [](const RateStep& s) { return s.dt == 0.01; }},
      {"a hold", mid, rest, far, 0.0, [](const RateStep& s) { return s.dt == 0.0; }},
  };
  if (std::isfinite(accel)) {
    // The acceleration cap keeps joint 3 too fast for its brake; the backstop brakes it.
    Vector7d away = near_lower;
    away(0) += 0.5;
    out.push_back({"a backstop after an acceleration cut", near_lower, fast, away, 0.001, [](const RateStep& s) {
                     return s.accel_bound && s.joint_limit == std::vector<int>{3};
                   }});
  }
  return out;
}

void step_into_takes_no_heap_memory_after_the_first_call() {
  for (const double accel : {kInf, 20.0}) {
    const RateLimiter limiter(fr3_like(accel));
    const std::vector<Case> all = cases(accel);
    const std::string with = std::isinf(accel) ? " with no acceleration cap" : " with an acceleration cap";
    // A sized RateStep takes no heap memory from the first call on; a default RateStep from the second call on.
    RateStep sized(7), unsized;
    for (RateStep* out : {&sized, &unsized}) {
      if (out == &unsized) limiter.step_into(all.front().q, all.front().dq, all.front().goal, all.front().dt, *out);
      for (const Case& c : all) {
        const long before = heap_allocations;
        limiter.step_into(c.q, c.dq, c.goal, c.dt, *out);
        const long made = heap_allocations - before;
        check(made == 0, c.name + with + " makes " + std::to_string(made) + " heap allocations");
        check(c.shows(*out), c.name + with + " does not show in the step");
      }
    }
  }
}

void goal_within_range_into_takes_no_heap_memory() {
  const RateLimiter limiter(fr3_like(kInf));
  for (const Case& c : cases(kInf)) {
    Vector7d into;
    const long before = heap_allocations;
    limiter.goal_within_range_into(c.q, c.goal, into);
    const long made = heap_allocations - before;
    check(made == 0, c.name + ": goal_within_range_into makes " + std::to_string(made) + " heap allocations");
  }
}

// The count works: step builds a RateStep on the heap.
void step_takes_heap_memory() {
  const RateLimiter limiter(fr3_like(kInf));
  const Case c = cases(kInf).front();
  const VectorXd q = c.q, dq = c.dq, goal = c.goal;
  const long before = heap_allocations;
  const RateStep s = limiter.step(q, dq, goal, c.dt);
  check(heap_allocations - before > 0, "the count does not see the heap memory of step");
}

}  // namespace

int main() {
  const std::vector<std::pair<const char*, std::function<void()>>> tests = {
      {"step_into_takes_no_heap_memory_after_the_first_call", step_into_takes_no_heap_memory_after_the_first_call},
      {"goal_within_range_into_takes_no_heap_memory", goal_within_range_into_takes_no_heap_memory},
      {"step_takes_heap_memory", step_takes_heap_memory},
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
  return failed == 0 ? 0 : 1;
}
