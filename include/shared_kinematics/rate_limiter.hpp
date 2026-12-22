#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <Eigen/Core>

#include "chain.hpp"
#include "checks.hpp"

namespace shared_kinematics {

// The range brake: toward a side, a joint moves at most max(0, v), (v + offset)^2 = 2 accel (d - v dt), with d the
// rest to that side. One entry per joint.
struct RangeBrake {
  Eigen::VectorXd accel;   // rad/s^2, above 0, at most max_accel; +inf stops at the side with no taper, needs offset 0
  Eigen::VectorXd offset;  // rad/s, finite, 0 or more
};

struct JointRange {
  double lowest;
  double highest;
};

// The range of one joint at q: [min(lower, q), max(upper, q)]. A joint past the range keeps its place on that side,
// so it can move back in, and cannot move further out.
inline JointRange range_from(double q, double lower, double upper) { return {std::min(lower, q), std::max(upper, q)}; }

// range_from of each joint, into caller storage of the joint count.
inline void range_from(const JointsRef& q, const JointsRef& lower, const JointsRef& upper,
                       Eigen::Ref<Eigen::VectorXd> lowest, Eigen::Ref<Eigen::VectorXd> highest) {
  const Eigen::Index n = q.size();
  if (lower.size() != n || upper.size() != n || lowest.size() != n || highest.size() != n)
    throw std::invalid_argument("range_from takes vectors of the length of q");
  for (Eigen::Index j = 0; j < n; ++j) {
    const JointRange range = range_from(q(j), lower(j), upper(j));
    lowest(j) = range.lowest;
    highest(j) = range.highest;
  }
}

// The caps of a step, one entry per joint.
struct RateCaps {
  Eigen::VectorXd max_speed;  // rad/s
  Eigen::VectorXd max_accel;  // rad/s^2; +inf is no acceleration cap
  // The most time that one step counts, s: the control period, so a late tick does not catch up. 0 is refused.
  double max_dt = 0.0;
  std::optional<RangeBrake> brake = std::nullopt;  // none: the brake at max_accel with offset 0

  // Refuses caps that do not have `joints` entries or that have no meaning. `owner` names the struct in a message.
  void check(Eigen::Index joints, const std::string& owner) const {
    for (const auto& [caps, name] : {std::pair{&max_speed, "max_speed"}, std::pair{&max_accel, "max_accel"}})
      if (caps->size() != joints)
        throw std::invalid_argument(owner + "." + name + " does not have " + std::to_string(joints) + " joints");
    for (Eigen::Index j = 0; j < joints; ++j) {
      const std::string joint = " of joint " + std::to_string(j);
      require::positive(max_speed(j), owner + ".max_speed" + joint);
      require::cap(max_accel(j), owner + ".max_accel" + joint);
    }
    require::positive(max_dt, owner + ".max_dt");
    if (brake) check_brake(joints, owner);
  }

 private:
  void check_brake(Eigen::Index joints, const std::string& owner) const {
    for (const auto& [values, name] : {std::pair{&brake->accel, "accel"}, std::pair{&brake->offset, "offset"}})
      if (values->size() != joints)
        throw std::invalid_argument(owner + ".brake." + name + " does not have " + std::to_string(joints) + " joints");
    for (Eigen::Index j = 0; j < joints; ++j) {
      const std::string joint = " of joint " + std::to_string(j);
      require::cap(brake->accel(j), owner + ".brake.accel" + joint);
      require::nonnegative(brake->offset(j), owner + ".brake.offset" + joint);
      if (brake->accel(j) > max_accel(j))
        throw std::invalid_argument(owner + ".brake.accel" + joint + " is above max_accel");
      if (std::isinf(brake->accel(j)) && brake->offset(j) != 0)
        throw std::invalid_argument(owner + ".brake.offset" + joint + " is not 0 with an infinite brake.accel");
    }
  }
};

// The caps and the joint range of a RateLimiter.
struct RateLimits {
  RateCaps caps;
  Eigen::VectorXd lower;  // the joint range, rad; an infinite bound is no limit on that side
  Eigen::VectorXd upper;
};

struct RateStep {
  RateStep() = default;
  // Storage for a step of n joints, so that step_into takes no heap memory on its first call.
  explicit RateStep(int n) : q(n), dq(n) { joint_limit.reserve(n); }

  Eigen::VectorXd q;             // the joints to send
  Eigen::VectorXd dq;            // the joint speeds of the step, rad/s
  bool accel_bound = false;      // the acceleration cap cut the change of the joint speeds
  std::vector<int> joint_limit;  // the joints that the range stops: a goal past the goal range, or a brake
  double dt = 0.0;               // the time that the step counts, s: min(dt, max_dt)
};

// The least and the most turn of each joint, rad, in one step of a RateLimiter toward any goal.
struct StepBounds {
  Eigen::VectorXd least;
  Eigen::VectorXd most;
};

// Moves joints toward a goal under a speed cap and an acceleration cap per joint.
class RateLimiter {
 public:
  explicit RateLimiter(RateLimits limits) : limits_(std::move(limits)) {
    const auto n = limits_.caps.max_speed.size();
    limits_.caps.check(n, "RateLimits");
    if (limits_.lower.size() != n || limits_.upper.size() != n)
      throw std::invalid_argument("RateLimits lower and upper do not have the length of max_speed");
    for (Eigen::Index j = 0; j < n; ++j)
      require::joint_range(limits_.lower(j), limits_.upper(j), "RateLimits of joint " + std::to_string(j));
    goal_lower_ = limits_.lower;
    goal_upper_ = limits_.upper;
    if (!limits_.caps.brake) return;
    const RangeBrake& brake = *limits_.caps.brake;
    for (Eigen::Index j = 0; j < n; ++j) {
      const double c = brake.offset(j);
      const double band = c * c / (2.0 * brake.accel(j)) + c * limits_.caps.max_dt;
      goal_lower_(j) += band;
      goal_upper_(j) -= band;
      if (!(goal_lower_(j) <= goal_upper_(j)))
        throw std::invalid_argument("RateLimits of joint " + std::to_string(j) +
                                    " have a brake band that leaves no goal range");
    }
  }

  const RateLimits& limits() const { return limits_; }
  // The goal range: [lower + band, upper - band], with band = offset^2 / (2 accel) + offset max_dt of the range
  // brake, and 0 with no brake. A goal at its edge is where the brake speed is above 0, so a step lands on it.
  const Eigen::VectorXd& goal_lower() const { return goal_lower_; }
  const Eigen::VectorXd& goal_upper() const { return goal_upper_; }
  int joint_count() const { return static_cast<int>(limits_.caps.max_speed.size()); }

  // One step of dt s from the joints `q` at the speeds `dq` (0 at rest) toward `goal`. The README states the rules.
  // A step of dt 0 is a hold: q at the speeds dq.
  RateStep step(const Eigen::VectorXd& q, const Eigen::VectorXd& dq, const Eigen::VectorXd& goal, double dt) const {
    RateStep out;
    step_into(q, dq, goal, dt, out);
    return out;
  }

  // step() into the caller storage `out`, which must not share memory with q, dq or goal. After the first call with
  // this joint count, it takes no heap memory.
  void step_into(const JointsRef& q, const JointsRef& dq, const JointsRef& goal, double dt, RateStep& out) const {
    check_joints(q, "q");
    check_joints(dq, "dq");
    check_joints(goal, "goal");
    require::nonnegative(dt, "dt");
    const int n = joint_count();
    for (const double* in : {q.data(), dq.data(), goal.data()})
      if (n > 0 && (in == out.q.data() || in == out.dq.data()))
        throw std::invalid_argument("the RateStep of step_into shares memory with q, dq or goal");
    out.q.resize(n);
    out.dq.resize(n);
    out.accel_bound = false;
    out.joint_limit.clear();
    out.joint_limit.reserve(n);
    out.dt = 0.0;
    if (dt == 0) {
      out.q = q;
      out.dq = dq;
      return;
    }
    const double h = std::min(dt, limits_.caps.max_dt);
    out.dt = h;
    // Until the last pass, out.q holds the line brake of each joint, and out.dq the speeds.
    const double rate = line_rate(q, goal, h, out.q);
    for (int j = 0; j < n; ++j) out.dq(j) = std::isinf(rate) ? 0.0 : (aim_of(j, q(j), goal(j)) - q(j)) * rate;
    // One scale on the change of all joint speeds keeps the direction of the change. With no cut the wanted speeds
    // stay as they are: dq + (wanted - dq) loses the low bits of a wanted speed much smaller than dq.
    const double scale = accel_scale(dq, h, out.dq);
    out.accel_bound = scale < 1.0;
    if (out.accel_bound)
      for (int j = 0; j < n; ++j) out.dq(j) = dq(j) + scale * (out.dq(j) - dq(j));
    bool braked = false;
    for (int j = 0; j < n; ++j) {
      const bool sets_line = out.q(j) == rate;
      bool backstop = false;
      // The backstop: each joint brakes alone. A joint whose brake set the rate keeps its line speed, unless the
      // acceleration cap changed that speed. This brake may pass the acceleration cap only when a joint comes too fast
      // near its limit, for example after a goal change.
      if (out.accel_bound || !sets_line) {
        const RangeSpeeds range = range_speeds(j, q(j), h);
        backstop = out.dq(j) > range.up || out.dq(j) < range.down;
        out.dq(j) = std::clamp(out.dq(j), range.down, range.up);
      }
      braked = braked || backstop;
      if (aim_of(j, q(j), goal(j)) != goal(j) || sets_line || backstop) out.joint_limit.push_back(j);
    }
    // The clamps remove rounding only, for example of a fused multiply-add: a step that no cap cuts goes along the
    // line and stops short of the aim, and no step passes the joint range.
    const bool uncut = !out.accel_bound && !braked;
    for (int j = 0; j < n; ++j) {
      const double aim = aim_of(j, q(j), goal(j));
      double next = uncut && rate >= 1.0 / h ? aim : q(j) + out.dq(j) * h;  // the line ends in this step
      if (uncut) next = std::clamp(next, std::min(aim, q(j)), std::max(aim, q(j)));
      next = std::clamp(next, std::min(limits_.lower(j), q(j)), std::max(limits_.upper(j), q(j)));
      out.q(j) = next;
      out.dq(j) = (next - q(j)) / h;
    }
  }

  // The bounds of step(q, dq, goal, dt).q - q over all goals, per joint. A turn inside them keeps the caps and the
  // range brake of that joint. Both are 0 for dt 0.
  StepBounds step_bounds(const Eigen::VectorXd& q, const Eigen::VectorXd& dq, double dt) const {
    check_joints(q, "q");
    check_joints(dq, "dq");
    require::nonnegative(dt, "dt");
    StepBounds out{Eigen::VectorXd::Zero(joint_count()), Eigen::VectorXd::Zero(joint_count())};
    if (dt == 0) return out;
    const double h = std::min(dt, limits_.caps.max_dt);
    for (int j = 0; j < joint_count(); ++j) {
      // The speed of a step lies between dq and a wanted speed inside the speed cap, within the acceleration cap.
      const double change = limits_.caps.max_accel(j) * h;
      const double cap = limits_.caps.max_speed(j);
      const double low = std::max(dq(j) - change, std::min(dq(j), -cap));
      const double high = std::min(dq(j) + change, std::max(dq(j), cap));
      const RangeSpeeds range = range_speeds(j, q(j), h);
      out.least(j) = std::clamp(low, range.down, range.up) * h;
      out.most(j) = std::clamp(high, range.down, range.up) * h;
    }
    return out;
  }

  // One factor in [0, 1] on a joint step from q at rest, in dt s, that keeps each joint under its speed cap and its
  // range brake. The step can come from outside the limiter. It counts at most max_dt, and takes no heap memory.
  double step_scale(const JointsRef& q, const JointsRef& dq_step, double dt) const {
    check_joints(q, "q");
    check_joints(dq_step, "dq_step");
    require::positive(dt, "dt");
    const double h = std::min(dt, limits_.caps.max_dt);
    double s = 1.0;
    for (int j = 0; j < joint_count(); ++j) {
      if (dq_step(j) == 0.0) continue;
      const RangeSpeeds range = range_speeds(j, q(j), h);
      const double most = std::min(limits_.caps.max_speed(j), dq_step(j) > 0.0 ? range.up : -range.down) * h;
      if (std::abs(dq_step(j)) > most) s = std::min(s, most / std::abs(dq_step(j)));
    }
    return s;
  }

  // The goal inside range_from(q, goal_lower, goal_upper).
  Eigen::VectorXd goal_within_range(const Eigen::VectorXd& q, const Eigen::VectorXd& goal) const {
    Eigen::VectorXd out(q.size());
    goal_within_range_into(q, goal, out);
    return out;
  }

  // goal_within_range into caller storage of the joint count. It takes no heap memory.
  void goal_within_range_into(const JointsRef& q, const JointsRef& goal, Eigen::Ref<Eigen::VectorXd> out) const {
    check_joints(q, "q");
    check_joints(goal, "goal");
    if (out.size() != joint_count())
      throw std::invalid_argument("out does not have " + std::to_string(joint_count()) + " joints");
    for (int j = 0; j < joint_count(); ++j) out(j) = aim_of(j, q(j), goal(j));
  }

  // The time, s, from the joints q at the speeds dq until the steps of dt s toward `goal` rest: on the goal, or at the
  // goal range for a goal past it. With rest_each_step, each step starts from rest, as after a hold. A run that does
  // not rest within `most` s gives infinity. A dt of 0 is refused: a hold never rests.
  double travel_time(const JointsRef& q, const JointsRef& dq, const JointsRef& goal, double dt, double most,
                     bool rest_each_step) const {
    check_joints(q, "q");
    check_joints(dq, "dq");
    check_joints(goal, "goal");
    require::positive(dt, "dt");
    require::positive(most, "most");
    const Eigen::VectorXd rest = Eigen::VectorXd::Zero(joint_count());
    Eigen::VectorXd at = q, speeds = dq;
    RateStep next(joint_count()), from_rest(joint_count());
    for (double t = 0.0; t <= most; t += dt) {
      if (rest_each_step) speeds = rest;
      step_into(at, speeds, goal, dt, next);
      // A step can stop a joint that turns back; the joints rest only where a step from rest keeps them.
      if (next.q == at) {
        step_into(at, rest, goal, dt, from_rest);
        if (from_rest.q == at) return t;
      }
      at = next.q;
      speeds = next.dq;
    }
    return std::numeric_limits<double>::infinity();
  }

  // The part of `move` along its line that the joints, at the speeds dq, can travel before they stop: one step of
  // min(dt, max_dt) s up to the speed cap, then a brake at the acceleration cap. A shorter move is kept whole.
  Eigen::VectorXd within_stop(const Eigen::VectorXd& move, const Eigen::VectorXd& dq, double dt) const {
    check_joints(move, "the move");
    check_joints(dq, "dq");
    require::positive(dt, "dt");
    const double h = std::min(dt, limits_.caps.max_dt);
    double part = 1.0;
    for (int j = 0; j < joint_count(); ++j) {
      const double v = std::min(limits_.caps.max_speed(j), std::abs(dq(j)) + limits_.caps.max_accel(j) * h);
      const double travel = v * v / (2 * limits_.caps.max_accel(j)) + v * h;
      if (std::abs(move(j)) > travel) part = std::min(part, travel / std::abs(move(j)));
    }
    return part < 1.0 ? Eigen::VectorXd(part * move) : move;
  }

  // The highest speed v, rad/s, of a step of `dt` s toward a side `distance` rad away: the root of (v + offset)^2 =
  // 2 accel (distance - v dt). `accel` is in rad/s^2 (+inf is no cap and needs offset 0), `offset` in rad/s. With
  // offset 0, the joint can still stop within the rest after the step. v is 0 in the rest band, distance <= offset^2 /
  // (2 accel), which includes a distance below 0. v is +inf for an infinite distance: no limit on that side. dt 0
  // gives sqrt(2 accel distance) - offset, which bounds v for every dt.
  static double stop_speed(double distance, double dt, double accel, double offset = 0.0) {
    require::not_nan(distance, "distance");
    require::nonnegative(dt, "dt");
    require::cap(accel, "accel");
    require::nonnegative(offset, "offset");
    if (std::isinf(accel) && offset != 0) throw std::invalid_argument("offset is not 0 with an infinite accel");
    if (distance == std::numeric_limits<double>::infinity()) return distance;
    const double rest = distance - offset * offset / (2.0 * accel);
    return rest > 0 ? rest * stop_rate(rest, dt, accel, offset) : 0.0;
  }

  // The most speed toward lower (0 or less) and toward upper (0 or more), rad/s, of a joint at q.
  struct RangeSpeeds {
    double down;
    double up;
  };

  // The range brake of joint j at q for a step of h s; h 0 gives the speed that bounds every h. No check of j or q.
  RangeSpeeds range_speeds(int j, double q, double h) const {
    const RateCaps& caps = limits_.caps;
    const double accel = caps.brake ? caps.brake->accel(j) : caps.max_accel(j);
    const double offset = caps.brake ? caps.brake->offset(j) : 0.0;
    return {-stop_speed(q - limits_.lower(j), h, accel, offset), stop_speed(limits_.upper(j) - q, h, accel, offset)};
  }

 private:
  // stop_speed / rest, for a rest above 0: the v of v^2 + 2 b v = 2 a rest, b = a h + offset, per rad. This root form
  // does not subtract two near-equal numbers when rest is small.
  static double stop_rate(double rest, double h, double a, double offset = 0.0) {
    if (std::isinf(a)) return 1.0 / h;  // the joint stops at once, so it may reach the end of rest in this step
    const double brake = a * h + offset;
    return 2.0 * a / (std::sqrt(brake * brake + 2.0 * a * rest) + brake);
  }

  // The goal of joint j inside range_from(q, goal_lower, goal_upper).
  double aim_of(int j, double q, double goal) const {
    const JointRange range = range_from(q, goal_lower_(j), goal_upper_(j));
    return std::min(std::max(goal, range.lowest), range.highest);
  }

  // The speed per rad of the line from q to the aim of goal, 1/s, that keeps each speed cap, can stop on the aim, and
  // keeps the range brake of each joint that brakes earlier than at max_accel. +inf if q is the aim. `brakes` gets
  // the rate that the brake of each such moving joint allows, and NaN for the other joints: a joint whose entry
  // equals the result sets the rate.
  double line_rate(const JointsRef& q, const JointsRef& goal, double h, Eigen::Ref<Eigen::VectorXd> brakes) const {
    const RateCaps& caps = limits_.caps;
    double rate = std::numeric_limits<double>::infinity();
    for (int j = 0; j < joint_count(); ++j) {
      brakes(j) = std::numeric_limits<double>::quiet_NaN();
      const double aim = aim_of(j, q(j), goal(j));
      const double distance = std::abs(aim - q(j));
      if (!(distance > 0)) continue;
      rate = std::min(rate, std::min(caps.max_speed(j) / distance, stop_rate(distance, h, caps.max_accel(j))));
      if (!brakes_early(j)) continue;
      const RangeSpeeds range = range_speeds(j, q(j), h);
      brakes(j) = (aim > q(j) ? range.up : -range.down) / distance;
      rate = std::min(rate, brakes(j));
    }
    return rate;
  }

  // The range brake of joint j can bind before a stop at max_accel: it has an offset or a lower accel.
  bool brakes_early(int j) const {
    const std::optional<RangeBrake>& brake = limits_.caps.brake;
    return brake && (brake->offset(j) > 0 || brake->accel(j) < limits_.caps.max_accel(j));
  }

  // The scale on the change from dq to the wanted `speeds` that keeps each acceleration cap, at most 1.
  double accel_scale(const JointsRef& dq, double h, const JointsRef& speeds) const {
    double scale = 1.0;
    for (int j = 0; j < joint_count(); ++j) {
      const double most = limits_.caps.max_accel(j) * h;
      const double change = std::abs(speeds(j) - dq(j));
      if (change > most) scale = std::min(scale, most / change);
    }
    return scale;
  }

  void check_joints(const JointsRef& x, std::string_view what) const {
    if (x.size() != limits_.caps.max_speed.size())
      throw std::invalid_argument(std::string(what) + " does not have " + std::to_string(joint_count()) + " joints");
    require::finite(x, what);
  }

  RateLimits limits_;
  Eigen::VectorXd goal_lower_;
  Eigen::VectorXd goal_upper_;
};

}  // namespace shared_kinematics
