#pragma once

#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

#include <Eigen/Core>

#include "checks.hpp"
#include "rate_limiter.hpp"

namespace shared_kinematics {

// The state of one stream of joint goals: the joints sent last, their speeds and the time of that step. Each step
// goes through a RateLimiter, so every step keeps the speed cap, the acceleration cap and the joint range brake.
class JointStream {
 public:
  // `limits.max_dt` is the most time that one step counts. A gap longer than `rest_after` s means that the arm held
  // the joints sent, so the next step starts from rest.
  JointStream(RateLimits limits, double rest_after) : limiter_(std::move(limits)), rest_after_(rest_after) {
    require::positive(rest_after_, "rest_after");
    check_max_dt(limiter_);
  }

  // The stream takes `limits` from the next step on and keeps its state: the joints sent, their speeds and the time.
  void set_limits(RateLimits limits) {
    RateLimiter next(std::move(limits));
    if (next.joint_count() != limiter_.joint_count())
      throw std::invalid_argument("limits do not have " + std::to_string(limiter_.joint_count()) + " joints");
    check_max_dt(next);
    limiter_ = std::move(next);
  }

  const RateLimiter& limiter() const { return limiter_; }
  double rest_after() const { return rest_after_; }
  bool started() const { return started_; }
  const Eigen::VectorXd& sent() const { return sent_; }
  const Eigen::VectorXd& speeds() const { return speeds_; }

  // The arm holds the joints `q` at the time `now`, s, at rest.
  void reset(const Eigen::VectorXd& q, double now) { reset(q, now, Eigen::VectorXd::Zero(q.size())); }

  // The arm is at the joints `q` at the time `now`, s, at the joint `speeds`, rad/s, of a step that another source
  // sent. A step slows speeds above the speed cap toward it within the acceleration cap.
  void reset(const Eigen::VectorXd& q, double now, const Eigen::VectorXd& speeds) {
    check_joints(q, "q");
    check_joints(speeds, "speeds");
    require::finite(now, "now");
    sent_ = q;
    speeds_ = speeds;
    before_ = q;
    at_ = now;
    last_dt_ = 0.0;
    started_ = true;
  }

  // One step toward `goal` at the time `now`. The stream keeps the step as the joints sent.
  RateStep step(const Eigen::VectorXd& goal, double now) {
    const double dt = elapsed(now);
    RateStep out = limiter_.step(sent_, speeds_after(dt), goal, dt);
    before_ = std::exchange(sent_, out.q);
    speeds_ = out.dq;
    at_ = now;
    last_dt_ = out.dt;
    return out;
  }

  // The bounds of step(goal, now).q - sent over all goals, per joint.
  StepBounds step_bounds(double now) const {
    const double dt = elapsed(now);
    return limiter_.step_bounds(sent_, speeds_after(dt), dt);
  }

  // The joints that the driver sent for the last step, when a check cut that step. The next step starts from them,
  // at the speeds that they give.
  void commit(const Eigen::VectorXd& q_sent) {
    if (last_dt_ <= 0) throw std::logic_error("commit needs a step before it");
    check_joints(q_sent, "q_sent");
    speeds_ = (q_sent - before_) / last_dt_;
    sent_ = q_sent;
  }

  // The time, s, that the stream takes from its state now until it rests, with a step each `dt` s toward `goal`: on
  // the goal, or at the joint range for a goal past it. A stream that does not rest within `most` s gives infinity.
  double travel_time(const Eigen::VectorXd& goal, double dt, double most = 600.0) const {
    if (!started_) throw std::logic_error("travel_time needs a reset before it");
    require::positive(dt, "dt");
    require::positive(most, "most");
    const Eigen::VectorXd rest = Eigen::VectorXd::Zero(sent_.size());
    Eigen::VectorXd q = sent_, dq = speeds_;
    for (double t = 0.0; t <= most; t += dt) {
      if (dt > rest_after_) dq = rest;
      const RateStep s = limiter_.step(q, dq, goal, dt);
      // A step can stop a joint that turns back; the joints rest only where a step from rest keeps them.
      if (s.q == q && limiter_.step(q, rest, goal, dt).q == q) return t;
      q = s.q;
      dq = s.dq;
    }
    return std::numeric_limits<double>::infinity();
  }

 private:
  double elapsed(double now) const {
    if (!started_) throw std::logic_error("step needs a reset before it");
    require::finite(now, "now");
    if (!(now > at_)) throw std::invalid_argument("now is not after the time of the last step");
    return now - at_;
  }

  // The speeds that a step after `dt` s starts from: from rest after a hold.
  Eigen::VectorXd speeds_after(double dt) const {
    return dt > rest_after_ ? Eigen::VectorXd::Zero(speeds_.size()) : speeds_;
  }

  void check_max_dt(const RateLimiter& limiter) const {
    if (rest_after_ < limiter.limits().max_dt)
      throw std::invalid_argument("rest_after is less than max_dt, so a step after a hold would count the hold");
  }

  void check_joints(const Eigen::VectorXd& x, const std::string& what) const {
    if (x.size() != limiter_.joint_count())
      throw std::invalid_argument(what + " does not have " + std::to_string(limiter_.joint_count()) + " joints");
    require::finite(x, what);
  }

  RateLimiter limiter_;
  double rest_after_;
  bool started_ = false;
  Eigen::VectorXd sent_, speeds_, before_;
  double at_ = 0.0, last_dt_ = 0.0;
};

}  // namespace shared_kinematics
