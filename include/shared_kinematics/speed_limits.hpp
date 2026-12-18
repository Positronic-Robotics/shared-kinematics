#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

#include <Eigen/Core>

#include "chain.hpp"
#include "checks.hpp"
#include "rate_limiter.hpp"

namespace shared_kinematics {

// A maker's joint speed limit near its own joint range, per joint: toward a side d rad away,
// |v| <= min(max_speed, max(0, sqrt(2 brake.accel d) - brake.offset)) - tolerance.
struct JointSpeedLimits {
  Eigen::VectorXd max_speed;  // rad/s, above tolerance
  RangeBrake brake;           // accel: half the k of sqrt(k d), rad/s^2, finite; offset: the c of the curve, rad/s
  double tolerance = 0.0;     // rad/s
  Eigen::VectorXd lower;      // the maker's own position limits of the curve, rad, finite
  Eigen::VectorXd upper;

  // Refuses limits that do not have `joints` entries or that have no meaning.
  void check(Eigen::Index joints) const {
    for (const auto* values : {&max_speed, &brake.accel, &brake.offset, &lower, &upper})
      if (values->size() != joints)
        throw std::invalid_argument("JointSpeedLimits do not have " + std::to_string(joints) + " joints");
    require::nonnegative(tolerance, "JointSpeedLimits.tolerance");
    for (Eigen::Index j = 0; j < joints; ++j) {
      const std::string joint = " of joint " + std::to_string(j);
      require::positive(brake.accel(j), "JointSpeedLimits.brake.accel" + joint);
      require::nonnegative(brake.offset(j), "JointSpeedLimits.brake.offset" + joint);
      require::finite(max_speed(j), "JointSpeedLimits.max_speed" + joint);
      if (!(max_speed(j) > tolerance))
        throw std::invalid_argument("JointSpeedLimits.max_speed" + joint + " is not above the tolerance");
      require::finite(lower(j), "JointSpeedLimits.lower" + joint);
      require::finite(upper(j), "JointSpeedLimits.upper" + joint);
      require::joint_range(lower(j), upper(j), "JointSpeedLimits" + joint);
    }
  }
};

// The curve of `limits` at the joints q: the most speed toward lower (down) and toward upper (up), rad/s, per joint.
// It is -tolerance where the curve is at its rest. The one copy of the formula.
inline void speed_limits_at(const JointSpeedLimits& limits, const JointsRef& q, Eigen::Ref<Eigen::VectorXd> down,
                            Eigen::Ref<Eigen::VectorXd> up) {
  limits.check(q.size());
  require::finite(q, "q");
  if (down.size() != q.size() || up.size() != q.size())
    throw std::invalid_argument("down and up do not have the length of q");
  for (Eigen::Index j = 0; j < q.size(); ++j) {
    const double k = 2.0 * limits.brake.accel(j);
    const double c = limits.brake.offset(j);
    const auto speed = [&](double d) {
      return std::min(limits.max_speed(j), std::max(0.0, std::sqrt(std::max(0.0, k * d)) - c));
    };
    up(j) = speed(limits.upper(j) - q(j)) - limits.tolerance;
    down(j) = -speed(q(j) - limits.lower(j)) + limits.tolerance;
  }
}

// `base` capped at `share` of the curve of `limits`: max_speed = min(base max_speed, share (max_speed - tolerance)),
// brake = {share^2 accel, share (offset + tolerance)}. The base range must lie inside the curve range, with no brake.
inline RateLimits within_share(RateLimits base, const JointSpeedLimits& limits, double share) {
  const Eigen::Index n = base.caps.max_speed.size();
  base.caps.check(n, "RateLimits");
  if (base.lower.size() != n || base.upper.size() != n)
    throw std::invalid_argument("RateLimits lower and upper do not have the length of max_speed");
  limits.check(n);
  if (base.caps.brake) throw std::invalid_argument("the base RateLimits have a brake");
  if (!(share > 0 && share <= 1)) throw std::invalid_argument("share is not in (0, 1]");
  RangeBrake brake{Eigen::VectorXd(n), Eigen::VectorXd(n)};
  for (Eigen::Index j = 0; j < n; ++j) {
    if (!(base.lower(j) >= limits.lower(j) && base.upper(j) <= limits.upper(j)))
      throw std::invalid_argument("the RateLimits range of joint " + std::to_string(j) +
                                  " is not inside the JointSpeedLimits range");
    base.caps.max_speed(j) = std::min(base.caps.max_speed(j), share * (limits.max_speed(j) - limits.tolerance));
    brake.accel(j) = share * share * limits.brake.accel(j);
    brake.offset(j) = share * (limits.brake.offset(j) + limits.tolerance);
  }
  base.caps.brake = std::move(brake);
  base.caps.check(n, "RateLimits within share");  // the brake accel must be at most max_accel
  return base;
}

// The worst ratio of speed to curve per joint and side; +inf is a speed above 0 where the curve is at or under 0.
struct EnvelopeCheck {
  bool within = true;  // every speed is at or under share * curve + 1e-12, and 0 where the curve is at or under 0
  Eigen::VectorXd worst_down;
  Eigen::VectorXd worst_up;
};

// Checks that the dt 0 speed of `limits` (speed cap and range brake), which bounds every dt, is at or under `share` of
// `curve` on `points` grid points over [lower, upper]. Between two points, the speed at the point farther from a side
// must fit the curve at the point nearer it. curve(q, down, up) writes the maker's limits as speed_limits_at does.
template <class Curve>
EnvelopeCheck envelope_within_curve(const RateLimits& limits, const Curve& curve, double share, int points) {
  const RateLimiter limiter(limits);
  const int n = limiter.joint_count();
  if (!(share > 0 && share <= 1)) throw std::invalid_argument("share is not in (0, 1]");
  require::at_least(points, 2, "points");
  require::finite(limits.lower, "RateLimits.lower");
  require::finite(limits.upper, "RateLimits.upper");
  constexpr double kRounding = 1e-12;
  const auto fits = [&](double speed, double maker, double& worst) {
    if (maker <= 0) {
      if (speed > 0) worst = std::numeric_limits<double>::infinity();
      return speed == 0;
    }
    worst = std::max(worst, speed / maker);
    return speed <= share * maker + kRounding;
  };
  EnvelopeCheck out{true, Eigen::VectorXd::Zero(n), Eigen::VectorXd::Zero(n)};
  Eigen::VectorXd q(n), down(n), up(n), last_down(n), last_up(n), last_speed_up(n);
  for (int i = 0; i < points; ++i) {
    for (int j = 0; j < n; ++j)
      q(j) = i == points - 1 ? limits.upper(j)
                             : limits.lower(j) + (limits.upper(j) - limits.lower(j)) * i / (points - 1);
    curve(q, down, up);
    require::finite(down, "the curve toward lower");
    require::finite(up, "the curve toward upper");
    for (int j = 0; j < n; ++j) {
      const RateLimiter::RangeSpeeds range = limiter.range_speeds(j, q(j), 0.0);
      const double cap = limits.caps.max_speed(j);
      const double speed_down = std::min(cap, -range.down), speed_up = std::min(cap, range.up);
      if (i > 0) {
        if (down(j) > last_down(j) || up(j) > last_up(j))
          throw std::invalid_argument("the curve of joint " + std::to_string(j) +
                                      " falls with the distance to a side");
        out.within &= fits(speed_down, -last_down(j), out.worst_down(j));
        out.within &= fits(last_speed_up(j), up(j), out.worst_up(j));
      }
      last_speed_up(j) = speed_up;
    }
    last_down = down;
    last_up = up;
  }
  return out;
}

}  // namespace shared_kinematics
