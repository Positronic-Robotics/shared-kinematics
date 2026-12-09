#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <Eigen/Core>

#include "checks.hpp"

namespace shared_kinematics {

// The caps of a RateLimiter, one entry per joint.
struct RateLimits {
  Eigen::VectorXd max_speed;  // rad/s
  Eigen::VectorXd max_accel;  // rad/s^2
  Eigen::VectorXd lower;      // the joint range, rad; an infinite bound is no limit on that side
  Eigen::VectorXd upper;
  // The most time that one step counts, s: the control period, so a late tick does not catch up. 0 is refused.
  double max_dt = 0.0;
};

struct RateStep {
  Eigen::VectorXd q;             // the joints to send
  Eigen::VectorXd dq;            // the joint speeds of the step, rad/s
  bool accel_bound = false;      // the acceleration cap cut the change of the joint speeds
  std::vector<int> joint_limit;  // the joints that the joint range stops: the goal is past it, or the joint brakes
};

// Moves joints toward a goal under a speed cap and an acceleration cap per joint.
class RateLimiter {
 public:
  explicit RateLimiter(RateLimits limits) : limits_(std::move(limits)) {
    const auto n = limits_.max_speed.size();
    if (limits_.max_accel.size() != n || limits_.lower.size() != n || limits_.upper.size() != n)
      throw std::invalid_argument("RateLimits max_speed, max_accel, lower and upper do not have the same length");
    for (Eigen::Index j = 0; j < n; ++j) {
      const std::string joint = " of joint " + std::to_string(j);
      require::positive(limits_.max_speed(j), "RateLimits.max_speed" + joint);
      require::positive(limits_.max_accel(j), "RateLimits.max_accel" + joint);
      require::joint_range(limits_.lower(j), limits_.upper(j), "RateLimits" + joint);
    }
    require::positive(limits_.max_dt, "RateLimits.max_dt");
  }

  const RateLimits& limits() const { return limits_; }
  int joint_count() const { return static_cast<int>(limits_.max_speed.size()); }

  // One step of dt s from the joints `q` at the speeds `dq` (0 at rest) toward `goal`. The README states the rules.
  RateStep step(const Eigen::VectorXd& q, const Eigen::VectorXd& dq, const Eigen::VectorXd& goal, double dt) const {
    check_joints(q, "q");
    check_joints(dq, "dq");
    check_joints(goal, "goal");
    require::positive(dt, "dt");
    const double h = std::min(dt, limits_.max_dt);
    RateStep out;
    const Eigen::VectorXd aim = inside_range(q, goal, out.joint_limit);
    const Eigen::VectorXd wanted = wanted_speeds(q, aim, h);
    Eigen::VectorXd speeds = accel_capped(dq, wanted, h, out.accel_bound);
    const std::vector<int> braked = brake_at_range(q, h, speeds);
    std::vector<int>& limited = out.joint_limit;
    for (int j : braked)
      if (std::find(limited.begin(), limited.end(), j) == limited.end()) limited.push_back(j);
    std::sort(limited.begin(), limited.end());
    out.q = q + speeds * h;
    // The clamps remove rounding only, for example of a fused multiply-add: a step that no cap cuts goes along the
    // line and stops short of the aim, and no step passes the joint range.
    const bool uncut = !out.accel_bound && braked.empty();
    for (int j = 0; j < joint_count(); ++j) {
      if (uncut) out.q(j) = std::clamp(out.q(j), std::min(aim(j), q(j)), std::max(aim(j), q(j)));
      out.q(j) = std::clamp(out.q(j), std::min(limits_.lower(j), q(j)), std::max(limits_.upper(j), q(j)));
    }
    out.dq = (out.q - q) / h;
    return out;
  }

 private:
  // The goal inside the joint range. A joint past its range keeps its place on that side.
  Eigen::VectorXd inside_range(const Eigen::VectorXd& q, const Eigen::VectorXd& goal, std::vector<int>& cut) const {
    Eigen::VectorXd aim = goal;
    for (int j = 0; j < joint_count(); ++j) {
      aim(j) = std::clamp(goal(j), std::min(limits_.lower(j), q(j)), std::max(limits_.upper(j), q(j)));
      if (aim(j) != goal(j)) cut.push_back(j);
    }
    return aim;
  }

  // The speeds along the line from q to aim that keep each speed cap and can stop on aim.
  Eigen::VectorXd wanted_speeds(const Eigen::VectorXd& q, const Eigen::VectorXd& aim, double h) const {
    const Eigen::VectorXd line = aim - q;
    double rate = std::numeric_limits<double>::infinity();  // speed per rad of the line, 1/s
    for (int j = 0; j < joint_count(); ++j) {
      const double distance = std::abs(line(j));
      if (distance > 0) rate = std::min({rate, limits_.max_speed(j) / distance, stop_rate(j, distance, h)});
    }
    return std::isinf(rate) ? Eigen::VectorXd(Eigen::VectorXd::Zero(line.size())) : Eigen::VectorXd(line * rate);
  }

  // One scale on the change of all joint speeds keeps the direction of the change.
  Eigen::VectorXd accel_capped(const Eigen::VectorXd& dq, const Eigen::VectorXd& wanted, double h, bool& bound) const {
    const Eigen::VectorXd change = wanted - dq;
    double scale = 1.0;
    for (int j = 0; j < joint_count(); ++j) {
      const double most = limits_.max_accel(j) * h;
      if (std::abs(change(j)) > most) scale = std::min(scale, most / std::abs(change(j)));
    }
    bound = scale < 1.0;
    // dq + (wanted - dq) loses the low bits of a wanted speed much smaller than dq.
    return bound ? Eigen::VectorXd(dq + scale * change) : wanted;
  }

  // Cuts the speed of each joint that cannot stop inside the joint range, and returns those joints. This brake may
  // pass the acceleration cap only after a goal change that leaves a joint too fast near its limit.
  std::vector<int> brake_at_range(const Eigen::VectorXd& q, double h, Eigen::VectorXd& speeds) const {
    std::vector<int> braked;
    for (int j = 0; j < joint_count(); ++j) {
      const double up = stop_speed(j, limits_.upper(j) - q(j), h);
      const double down = -stop_speed(j, q(j) - limits_.lower(j), h);
      if (speeds(j) <= up && speeds(j) >= down) continue;
      speeds(j) = std::clamp(speeds(j), down, up);
      braked.push_back(j);
    }
    return braked;
  }

  // The highest speed of a step of h s after which joint j can still stop within `distance`. The speed v solves
  // v^2 + 2 a h v = 2 a distance. It leaves v^2 <= 2 a d for the rest d, so the stop speed of a next step of any
  // length h' is v - a h' or more.
  double stop_speed(int j, double distance, double h) const {
    if (std::isinf(distance)) return distance;  // no joint limit on that side
    return distance > 0 ? distance * stop_rate(j, distance, h) : 0.0;
  }

  // stop_speed / distance. This root form does not subtract two near-equal numbers when distance is small.
  double stop_rate(int j, double distance, double h) const {
    const double a = limits_.max_accel(j);
    const double brake = a * h;
    return 2.0 * a / (std::sqrt(brake * brake + 2.0 * a * distance) + brake);
  }

  void check_joints(const Eigen::VectorXd& x, const std::string& what) const {
    if (x.size() != limits_.max_speed.size())
      throw std::invalid_argument(what + " does not have " + std::to_string(joint_count()) + " joints");
    require::finite(x, what);
  }

  RateLimits limits_;
};

}  // namespace shared_kinematics
