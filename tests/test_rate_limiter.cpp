// Checks the RateLimiter in include/shared_kinematics/rate_limiter.hpp, and its result on the steps of
// tests/rate_cases.txt (SK_RATE_CASES). Needs only Eigen.

#include <cmath>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "rate_cases.hpp"
#include "shared_kinematics/rate_limiter.hpp"

#ifndef SK_RATE_CASES
#define SK_RATE_CASES "tests/rate_cases.txt"
#endif

namespace {

using Eigen::VectorXd;
using shared_kinematics::RangeBrake;
using shared_kinematics::RateLimiter;
using shared_kinematics::RateLimits;
using shared_kinematics::RateStep;

constexpr double kInf = std::numeric_limits<double>::infinity();
// The float error of a speed change that the caps allow, rad/s.
constexpr double kRounding = 1e-9;

struct Failure {
  std::string what;
};

void check(bool ok, const std::string& what) {
  if (!ok) throw Failure{what};
}

RateLimits yam_like(double max_dt = 0.01) {
  RateLimits limits;
  limits.caps.max_speed = VectorXd::Constant(6, M_PI);
  limits.caps.max_accel = VectorXd::Constant(6, 12.0);
  limits.lower = (VectorXd(6) << -2.6, 0.0, 0.0, -1.6, -1.6, -2.1).finished();
  limits.upper = (VectorXd(6) << 3.1, 3.6, 3.6, 1.6, 1.6, 2.1).finished();
  limits.caps.max_dt = max_dt;
  return limits;
}

RateLimits mixed() {
  RateLimits limits;
  limits.caps.max_speed = (VectorXd(6) << 2.0, 1.5, 3.0, 0.5, 4.0, 2.5).finished();
  limits.caps.max_accel = (VectorXd(6) << 10.0, 5.0, 20.0, 2.0, 30.0, 8.0).finished();
  limits.lower = (VectorXd(6) << -kInf, -1.0, -2.0, -kInf, -0.5, -3.0).finished();
  limits.upper = (VectorXd(6) << kInf, 1.0, 2.0, kInf, 0.5, 3.0).finished();
  limits.caps.max_dt = 0.002;
  return limits;
}

// YAM-like caps with no acceleration cap: each joint changes its speed at once.
RateLimits no_accel() {
  RateLimits limits = yam_like();
  limits.caps.max_accel = VectorXd::Constant(6, kInf);
  return limits;
}

// `limits` with the same range brake on each joint.
RateLimits with_brake(RateLimits limits, double accel, double offset) {
  const auto n = limits.caps.max_speed.size();
  limits.caps.brake = RangeBrake{VectorXd::Constant(n, accel), VectorXd::Constant(n, offset)};
  return limits;
}

// Steps from `q` at rest toward `goal` until a step does not move, at most `most` steps.
std::vector<RateStep> run(const RateLimiter& limiter, const VectorXd& q, const VectorXd& goal, int most = 20000) {
  std::vector<RateStep> out;
  VectorXd at = q, dq = VectorXd::Zero(q.size());
  const double dt = limiter.limits().caps.max_dt;
  for (int i = 0; i < most; ++i) {
    out.push_back(limiter.step(at, dq, goal, dt));
    if (out.back().q == at && out.back().dq.isZero()) break;
    at = out.back().q;
    dq = out.back().dq;
  }
  check(out.back().dq.isZero(), "the run does not stop in " + std::to_string(most) + " steps");
  return out;
}

void check_caps(const RateLimiter& limiter, const std::vector<RateStep>& r) {
  const RateLimits& l = limiter.limits();
  VectorXd before = VectorXd::Zero(limiter.joint_count());
  for (std::size_t i = 0; i < r.size(); ++i) {
    const VectorXd& dq = r[i].dq;
    for (int j = 0; j < dq.size(); ++j) {
      check(std::abs(dq(j)) <= l.caps.max_speed(j) + kRounding,
            "step " + std::to_string(i) + " joint " + std::to_string(j) + " goes past the speed cap");
      check(std::abs(dq(j) - before(j)) <= l.caps.max_accel(j) * l.caps.max_dt + kRounding,
            "step " + std::to_string(i) + " joint " + std::to_string(j) + " goes past the acceleration cap");
    }
    before = dq;
  }
}

std::vector<std::pair<VectorXd, VectorXd>> random_moves(const RateLimits& l, int count, unsigned seed) {
  std::mt19937_64 rng(seed);
  std::vector<std::pair<VectorXd, VectorXd>> moves;
  for (int i = 0; i < count; ++i) {
    VectorXd a(l.lower.size()), b(l.lower.size());
    for (int j = 0; j < a.size(); ++j) {
      std::uniform_real_distribution<double> in(std::max(l.lower(j), -3.0), std::min(l.upper(j), 3.0));
      a(j) = in(rng);
      b(j) = in(rng);
    }
    moves.emplace_back(a, b);
  }
  return moves;
}

void from_rest_each_joint_keeps_the_speed_and_acceleration_caps() {
  for (const RateLimits& limits : {yam_like(), mixed()}) {
    const RateLimiter limiter(limits);
    for (const auto& [from, goal] : random_moves(limits, 40, 7)) {
      const std::vector<RateStep> r = run(limiter, from, goal);
      check(!r.empty() && r.back().q == goal, "the run does not end on the goal");
      check_caps(limiter, r);
      check(r.front().accel_bound, "the first step from rest does not report the acceleration cap");
    }
  }
}

void the_joints_stop_on_the_goal_with_no_overshoot() {
  for (const RateLimits& limits : {yam_like(), mixed()}) {
    const RateLimiter limiter(limits);
    for (const auto& [from, goal] : random_moves(limits, 40, 11)) {
      const std::vector<RateStep> r = run(limiter, from, goal);
      check(r.back().q == goal && r.back().dq.isZero(), "the run does not rest on the goal");
      for (const RateStep& s : r)
        for (int j = 0; j < goal.size(); ++j)
          check((s.q(j) - goal(j)) * (from(j) - goal(j)) >= 0, "joint " + std::to_string(j) + " passes the goal");
    }
  }
}

void a_shorter_tick_after_a_landing_does_not_pass_the_goal() {
  RateLimits limits;
  limits.caps.max_speed = VectorXd::Constant(1, 1.0);
  limits.caps.max_accel = VectorXd::Constant(1, 1.0);
  limits.lower = VectorXd::Constant(1, -1.0);
  limits.upper = VectorXd::Constant(1, 1.0);
  limits.caps.max_dt = 0.01;
  const RateLimiter limiter(limits);
  const VectorXd goal = VectorXd::Constant(1, 1e-4);
  VectorXd q = VectorXd::Zero(1), dq = VectorXd::Zero(1);
  for (int i = 0; i < 400; ++i) {
    const RateStep s = limiter.step(q, dq, goal, i % 2 == 0 ? 0.01 : 0.005);
    check(s.q(0) <= goal(0), "step " + std::to_string(i) + " passes the goal");
    q = s.q;
    dq = s.dq;
  }
  check(q == goal && dq.isZero(), "the joint does not rest on the goal");
}

void with_any_tick_length_the_joints_keep_the_caps_and_do_not_pass_the_goal_or_range() {
  std::mt19937_64 rng(31);
  std::uniform_real_distribution<double> fraction(0.0, 1.0);
  for (const RateLimits& limits : {yam_like(), mixed()}) {
    const RateLimiter limiter(limits);
    auto moves = random_moves(limits, 40, 17);
    for (auto& [from, goal] : moves) goal(1) = limits.upper(1) + 0.3;  // joint 1 stops on its upper limit
    for (const auto& [from, goal] : moves) {
      const VectorXd aim = goal.cwiseMin(limits.upper);
      VectorXd q = from, dq = VectorXd::Zero(from.size());
      for (int i = 0; i < 20000 && !(q == aim && dq.isZero()); ++i) {
        // Tick lengths from 1e-4 to 1 of max_dt, with a full tick at times
        const double dt = limits.caps.max_dt * (i % 3 == 0 ? 1.0 : std::pow(10.0, -4.0 * fraction(rng)));
        const RateStep s = limiter.step(q, dq, goal, dt);
        for (int j = 0; j < q.size(); ++j) {
          const std::string at = "step " + std::to_string(i) + " joint " + std::to_string(j);
          check((s.q(j) - aim(j)) * (from(j) - aim(j)) >= 0, at + " passes the goal");
          check(s.q(j) <= limits.upper(j) && s.q(j) >= limits.lower(j), at + " leaves the joint range");
          // A speed is a joint step over dt, so its rounding grows as dt shrinks.
          check(std::abs(s.dq(j) - dq(j)) <= limits.caps.max_accel(j) * dt + kRounding + 1e-14 / dt,
                at + " passes the acceleration cap");
        }
        q = s.q;
        dq = s.dq;
      }
      check(q == aim && dq.isZero(), "the run does not rest on the goal");
    }
  }
}

// Runs one joint from `from` at rest toward `goal` with 10 ms ticks, and returns the steps until it rests.
std::vector<RateStep> one_joint_run(double from, double goal, double lower, double upper) {
  RateLimits limits;
  limits.caps.max_speed = VectorXd::Constant(1, M_PI);
  limits.caps.max_accel = VectorXd::Constant(1, 12.0);
  limits.lower = VectorXd::Constant(1, lower);
  limits.upper = VectorXd::Constant(1, upper);
  limits.caps.max_dt = 0.01;
  return run(RateLimiter(limits), VectorXd::Constant(1, from), VectorXd::Constant(1, goal), 200);
}

void a_joint_rests_exactly_on_a_goal_or_a_limit_at_zero() {
  struct Case {
    double from, goal, lower, upper, rest;
  };
  for (const Case& c : {Case{0.8, 0.0, -1.0, 1.0, 0.0}, Case{-0.8, 0.0, -1.0, 1.0, 0.0},
                        Case{1e-30, 0.0, -1.0, 1.0, 0.0}, Case{0.8, 0.5, -1.0, 1.0, 0.5},
                        Case{0.8, -0.5, 0.0, 1.0, 0.0}}) {
    const std::vector<RateStep> r = one_joint_run(c.from, c.goal, c.lower, c.upper);
    const auto text = [](double x) {
      std::ostringstream out;
      out << x;
      return out.str();
    };
    const std::string move = "from " + text(c.from) + " toward " + text(c.goal);
    const std::string rest = text(c.rest);
    check(r.back().q(0) == c.rest && r.back().dq(0) == 0.0, move + " does not rest exactly on " + rest);
    for (const RateStep& s : r) check((s.q(0) - c.rest) * (c.from - c.rest) >= 0, move + " passes " + rest);
  }
}

void a_short_move_rests_on_the_goal_within_five_steps() {
  const RateLimiter limiter(yam_like());
  const VectorXd from = VectorXd::Constant(6, 0.5);
  const VectorXd goal = from + VectorXd::Constant(6, 1e-4);
  const std::vector<RateStep> r = run(limiter, from, goal);
  check(r.size() <= 5 && r.back().q == goal, "a move of 1e-4 rad does not rest on the goal within 5 steps");
}

void all_joints_keep_one_direction() {
  for (const RateLimits& limits : {yam_like(), mixed()}) {
    const RateLimiter limiter(limits);
    for (const auto& [from, goal] : random_moves(limits, 40, 13)) {
      const VectorXd line = goal - from;
      double last = 0.0;
      for (const RateStep& s : run(limiter, from, goal)) {
        const double t = (s.q - from).dot(line) / line.squaredNorm();
        check((s.q - from - t * line).cwiseAbs().maxCoeff() <= 1e-12, "a step leaves the line to the goal");
        check(t >= last, "a step goes back along the line");
        last = t;
      }
    }
  }
}

void a_joint_stops_at_its_limit_when_the_goal_is_past_it() {
  const RateLimiter limiter(yam_like());
  const VectorXd from = (VectorXd(6) << 0.0, 3.0, 1.0, 0.0, 0.0, 0.0).finished();
  VectorXd goal = from;
  goal(0) = 2.0;
  goal(1) = 4.5;  // 0.9 rad past the upper limit of joint 1
  const std::vector<RateStep> r = run(limiter, from, goal);
  bool braked = false;
  for (const RateStep& s : r) {
    check(s.q(1) <= 3.6, "joint 1 passes its upper limit");
    for (int j : s.joint_limit) braked |= j == 1;
  }
  check(braked, "joint 1 does not report the brake at its limit");
  check(r.back().q(1) == 3.6 && r.back().dq(1) == 0.0, "joint 1 does not stop on its limit");
  check(r.back().q(0) == 2.0, "joint 0 does not reach its goal");
  check_caps(limiter, r);
}

void a_fast_joint_brakes_to_stop_on_its_limit() {
  const RateLimiter limiter(yam_like());
  VectorXd q = VectorXd::Constant(6, 0.5);
  q(3) = 1.6 - 0.45;  // the stop distance of pi rad/s at 12 rad/s^2 is 0.41 rad
  VectorXd dq = VectorXd::Zero(6);
  dq(3) = M_PI;
  VectorXd goal = q;
  goal(3) = 3.0;
  for (int i = 0; i < 200; ++i) {
    const RateStep s = limiter.step(q, dq, goal, 0.01);
    check(s.q(3) <= 1.6, "joint 3 passes its upper limit");
    check(std::abs(s.dq(3) - dq(3)) <= 12.0 * 0.01 + kRounding, "joint 3 brakes past the acceleration cap");
    q = s.q;
    dq = s.dq;
  }
  check(q(3) == 1.6 && dq(3) == 0.0, "joint 3 does not stop on its limit");
}

void a_joint_too_fast_near_its_limit_stops_on_it_past_the_acceleration_cap() {
  const RateLimiter limiter(yam_like());
  VectorXd q = VectorXd::Constant(6, 0.5);
  q(3) = 1.6 - 0.2;
  VectorXd dq = VectorXd::Zero(6);
  dq(3) = M_PI;
  // Joint 3 must turn back, and the other joints are far away.
  const VectorXd goal = (VectorXd(6) << -2.0, 3.0, 3.0, -1.0, -1.5, 2.0).finished();
  bool braked = false;
  for (int i = 0; i < 300; ++i) {
    const RateStep s = limiter.step(q, dq, goal, 0.01);
    check(s.q(3) <= 1.6, "joint 3 passes its upper limit");
    for (int j : s.joint_limit) braked |= j == 3;
    q = s.q;
    dq = s.dq;
  }
  check(braked, "joint 3 does not report the brake at its limit");
  check(q == goal && dq.isZero(), "the joints do not rest on the goal after the brake");
}

void a_joint_past_its_limit_can_move_back_in_only() {
  const RateLimiter limiter(yam_like());
  VectorXd q = VectorXd::Constant(6, 0.5);
  q(4) = -1.7;  // 0.1 rad past the lower limit
  const RateStep out = limiter.step(q, VectorXd::Zero(6), q - VectorXd::Constant(6, 0.3), 0.01);
  check(out.q(4) == -1.7, "joint 4 moves further out");
  const RateStep in = limiter.step(q, VectorXd::Zero(6), VectorXd::Constant(6, 0.5), 0.01);
  check(in.q(4) > -1.7, "joint 4 does not move back in");
}

void a_late_tick_counts_one_tick() {
  const RateLimiter limiter(yam_like());
  const VectorXd q = VectorXd::Constant(6, 0.2);
  const VectorXd dq = VectorXd::Constant(6, 0.8);
  const VectorXd goal = VectorXd::Constant(6, 1.4);
  const RateStep on_time = limiter.step(q, dq, goal, 0.01);
  const RateStep late = limiter.step(q, dq, goal, 0.05);
  check(late.q == on_time.q && late.dq == on_time.dq, "a late tick moves further than one tick");
  const RateStep early = limiter.step(q, dq, goal, 0.005);
  check((early.q - q).norm() < (on_time.q - q).norm(), "an early tick moves as far as one tick");
}

void a_stopped_joint_holds() {
  const RateLimiter limiter(mixed());
  const VectorXd q = (VectorXd(6) << 5.0, 0.1, -0.3, -7.0, 0.2, 1.0).finished();
  const RateStep s = limiter.step(q, VectorXd::Zero(6), q, 0.002);
  check(s.q == q && s.dq.isZero() && !s.accel_bound && s.joint_limit.empty(), "a stopped joint on its goal moves");
}

void every_step_turns_each_joint_within_its_step_bounds() {
  std::mt19937_64 rng(7);
  std::uniform_real_distribution<double> unit(-1.0, 1.0);
  for (const RateLimits& limits : {yam_like(), mixed()}) {
    const RateLimiter limiter(limits);
    for (int i = 0; i < 4000; ++i) {
      VectorXd q(6), dq(6), goal(6);
      for (int j = 0; j < 6; ++j) {
        // Some joints start past their range, and some faster than their speed cap.
        q(j) = 3.5 * unit(rng);
        dq(j) = 1.5 * limits.caps.max_speed(j) * unit(rng);
        goal(j) = q(j) + (i % 3 == 0 ? 1e-3 : 2.0) * unit(rng);
      }
      const double dt = limits.caps.max_dt * (i % 4 == 0 ? 3.0 : 0.2 + std::abs(unit(rng)));
      const auto bounds = limiter.step_bounds(q, dq, dt);
      const VectorXd turn = limiter.step(q, dq, goal, dt).q - q;
      for (int j = 0; j < 6; ++j)
        check(turn(j) >= bounds.least(j) - 1e-12 && turn(j) <= bounds.most(j) + 1e-12,
              "case " + std::to_string(i) + " joint " + std::to_string(j) + " turns past its step bounds");
    }
  }
}

void a_far_goal_on_one_joint_turns_it_to_its_bound() {
  const RateLimiter limiter(yam_like());
  const VectorXd q = VectorXd::Constant(6, 0.5);
  for (const double speed : {0.0, 1.0, M_PI}) {
    const VectorXd dq = (VectorXd(6) << speed, 0.0, 0.0, 0.0, 0.0, 0.0).finished();
    const auto bounds = limiter.step_bounds(q, dq, 0.01);
    VectorXd ahead = q, back = q;
    ahead(0) += 2.0;
    back(0) -= 2.0;
    check(std::abs(limiter.step(q, dq, ahead, 0.01).q(0) - q(0) - bounds.most(0)) <= 1e-12,
          "a far goal ahead does not turn joint 0 to its most at speed " + std::to_string(speed));
    check(std::abs(limiter.step(q, dq, back, 0.01).q(0) - q(0) - bounds.least(0)) <= 1e-12,
          "a far goal back does not turn joint 0 to its least at speed " + std::to_string(speed));
  }
}

void the_step_bounds_keep_the_caps_and_the_range_brake() {
  const RateLimiter limiter(yam_like());
  const VectorXd q = (VectorXd(6) << 0.0, 1.0, 3.59, 1.0, -1.0, 0.0).finished();
  const VectorXd dq = (VectorXd(6) << 0.0, 3.1, 0.5, -M_PI, 0.0, 4.0).finished();
  const auto b = limiter.step_bounds(q, dq, 0.01);
  check(std::abs(b.least(0) + 12.0 * 1e-4) <= 1e-15 && std::abs(b.most(0) - 12.0 * 1e-4) <= 1e-15,
        "a joint at rest does not turn by its acceleration cap at most");
  check(std::abs(b.most(1) - M_PI * 0.01) <= 1e-15, "a joint near its speed cap passes it");
  check(b.most(2) <= 0.01 + 1e-15 && b.most(2) < 0.5 * 0.01, "a joint near its limit does not brake");
  check(std::abs(b.least(3) + M_PI * 0.01) <= 1e-15, "a joint at its speed cap passes it");
  check(std::abs(b.most(5) - 4.0 * 0.01) <= 1e-15 && std::abs(b.least(5) - (4.0 - 0.12) * 0.01) <= 1e-15,
        "a joint past its speed cap does not keep its speed or slow by its acceleration cap");
  check(limiter.step_bounds(q, dq, 0.05).most == b.most, "a late tick turns further than one tick");
}

void goal_within_range_moves_a_goal_past_the_range_onto_it() {
  const RateLimiter limiter(yam_like());
  const VectorXd q = (VectorXd(6) << 0.0, 1.0, 3.7, 0.0, 0.0, 0.0).finished();
  const VectorXd goal = (VectorXd(6) << 3.5, -0.2, 3.9, 0.5, -2.0, 0.0).finished();
  const VectorXd want = (VectorXd(6) << 3.1, 0.0, 3.7, 0.5, -1.6, 0.0).finished();
  check(limiter.goal_within_range(q, goal) == want, "a goal past the range, or past a joint past it, is not moved");
}

// range_from widens the range to each joint past it, and refuses vectors of another length.
void range_from_keeps_a_joint_past_the_range_in_its_place() {
  const RateLimits yam = yam_like();
  const VectorXd q = (VectorXd(6) << 0.0, -0.5, 3.7, 0.0, 1.6, -2.2).finished();
  VectorXd lowest(6), highest(6);
  shared_kinematics::range_from(q, yam.lower, yam.upper, lowest, highest);
  check(lowest == (VectorXd(6) << -2.6, -0.5, 0.0, -1.6, -1.6, -2.2).finished() &&
            highest == (VectorXd(6) << 3.1, 3.6, 3.7, 1.6, 1.6, 2.1).finished(),
        "the range from q is not [min(lower, q), max(upper, q)]");
  VectorXd short_out(5);
  bool refused = false;
  try {
    shared_kinematics::range_from(q, yam.lower, yam.upper, lowest, short_out);
  } catch (const std::invalid_argument&) {
    refused = true;
  }
  check(refused, "an output of another length is taken");
}

// goal_within_range clamps the goal into range_from(q, goal_lower, goal_upper), with a brake and with none.
void goal_within_range_clamps_into_the_range_from_q() {
  std::mt19937_64 rng(5);
  std::uniform_real_distribution<double> unit(-0.1, 1.1);
  for (const RateLimits& limits : {yam_like(), with_brake(yam_like(), 6.0, 0.3)}) {
    const RateLimiter limiter(limits);
    for (int i = 0; i < 200; ++i) {
      VectorXd q(6), goal(6);
      for (int j = 0; j < 6; ++j) {
        const double span = limits.upper(j) - limits.lower(j);
        q(j) = limits.lower(j) + span * unit(rng);
        goal(j) = limits.lower(j) + span * unit(rng);
      }
      VectorXd lowest(6), highest(6);
      shared_kinematics::range_from(q, limiter.goal_lower(), limiter.goal_upper(), lowest, highest);
      check(limiter.goal_within_range(q, goal) == goal.cwiseMax(lowest).cwiseMin(highest),
            "goal_within_range is not the clamp into range_from");
      Eigen::Matrix<double, 6, 1> into;
      limiter.goal_within_range_into(q, goal, into);
      check(into == limiter.goal_within_range(q, goal), "goal_within_range_into is not goal_within_range");
      for (int j = 0; j < 6; ++j) {
        const shared_kinematics::JointRange one = shared_kinematics::range_from(q(j), limits.lower(j), limits.upper(j));
        check(one.lowest == std::min(limits.lower(j), q(j)) && one.highest == std::max(limits.upper(j), q(j)),
              "range_from of one joint is not [min(lower, q), max(upper, q)]");
      }
    }
  }
}

// From rest a joint reaches 0.12 rad/s in one tick of 0.01 s and then brakes: it travels 0.0018 rad.
void within_stop_keeps_the_part_of_a_move_that_the_joints_can_stop_in() {
  const RateLimiter limiter(yam_like());
  const VectorXd rest = VectorXd::Zero(6);
  VectorXd move = VectorXd::Zero(6);
  move(0) = 1.0;
  move(1) = -0.5;
  const VectorXd cut = limiter.within_stop(move, rest, 0.01);
  check(std::abs(cut(0) - 0.0018) <= 1e-15 && (cut - 0.0018 * move).norm() <= 1e-15, "a move from rest is cut wrong");
  check(limiter.within_stop(1e-3 * move, rest, 0.01) == 1e-3 * move, "a move shorter than the stop travel is cut");
  check(limiter.within_stop(move, rest, 0.05) == cut, "a late tick travels further than one tick");
  VectorXd fast = rest;
  fast(0) = M_PI;
  const double travel = M_PI * M_PI / 24.0 + M_PI * 0.01;
  check(std::abs(limiter.within_stop(move, fast, 0.01)(0) - 0.0036) <= 1e-15, "joint 1 at rest does not set the part");
  move(1) = 0.0;
  check(std::abs(limiter.within_stop(move, fast, 0.01)(0) - travel) <= 1e-12, "a joint at its speed cap stops short");
}

// The straight step: the farthest joint turns at most its speed cap times the tick, along the line to the goal, and
// a goal within that turn is reached in this step.
void with_no_acceleration_cap_a_step_takes_the_line_at_the_speed_cap_and_lands_on_a_goal_in_reach() {
  RateLimits limits = no_accel();
  limits.lower = VectorXd::Constant(6, -kInf);
  limits.upper = VectorXd::Constant(6, kInf);
  const RateLimiter limiter(limits);
  std::mt19937_64 rng(5);
  std::uniform_real_distribution<double> unit(-1.0, 1.0);
  int landed = 0;
  for (int i = 0; i < 20000; ++i) {
    VectorXd q(6), dq(6), goal(6);
    for (int j = 0; j < 6; ++j) {
      q(j) = 2.0 * unit(rng);
      dq(j) = M_PI * unit(rng);
      goal(j) = q(j) + (i % 2 == 0 ? 0.03 : 0.3) * unit(rng);
    }
    const double dt = 0.01 * (i % 4 == 0 ? 3.0 : 0.2 + std::abs(unit(rng)));
    const double h = std::min(dt, 0.01);
    const RateStep s = limiter.step(q, dq, goal, dt);
    const double farthest = (goal - q).cwiseAbs().maxCoeff();
    check(s.q.allFinite() && s.dq.allFinite(), "case " + std::to_string(i) + " gives a value that is not finite");
    check(!s.accel_bound && s.joint_limit.empty(), "case " + std::to_string(i) + " names a cap that has no part");
    if (farthest <= M_PI * h) {
      check(s.q == goal, "case " + std::to_string(i) + " does not land on a goal within reach");
      ++landed;
    } else {
      const VectorXd straight = q + (goal - q) * (M_PI * h / farthest);
      check((s.q - straight).cwiseAbs().maxCoeff() <= 1e-15,
            "case " + std::to_string(i) + " leaves the line or the speed cap of the straight step");
    }
    check((s.dq - (s.q - q) / h).cwiseAbs().maxCoeff() <= 1e-12, "case " + std::to_string(i) + " gives wrong speeds");
  }
  check(landed > 2000 && landed < 18000, "the cases land " + std::to_string(landed) + " times");
}

void with_no_acceleration_cap_a_joint_stops_on_its_limit_in_one_step() {
  const RateLimiter limiter(no_accel());
  const VectorXd q = (VectorXd(6) << 0.0, 1.0, 3.59, 1.0, -1.0, 0.0).finished();
  const VectorXd dq = VectorXd::Constant(6, M_PI);
  VectorXd goal = q;
  goal(2) = 4.0;
  const RateStep s = limiter.step(q, dq, goal, 0.01);
  check(s.q(2) == 3.6 && s.joint_limit == std::vector<int>{2}, "joint 2 does not stop on its limit");
  check((s.q - q).cwiseAbs().maxCoeff() == std::abs(s.q(2) - q(2)), "another joint moves");
  const RateStep back = limiter.step(q, dq, q - VectorXd::Constant(6, 0.5), 0.01);
  check((back.dq + VectorXd::Constant(6, M_PI)).cwiseAbs().maxCoeff() <= 1e-12,
        "a joint at its speed cap does not turn back at once");
}

void with_no_acceleration_cap_the_bounds_and_the_stop_are_one_step_at_the_speed_cap() {
  const RateLimiter limiter(no_accel());
  const VectorXd q = (VectorXd(6) << 0.0, 1.0, 3.59, 1.0, -1.0, 0.0).finished();
  const VectorXd dq = (VectorXd(6) << 0.0, 3.1, 0.5, -M_PI, 0.0, 1.0).finished();
  const auto b = limiter.step_bounds(q, dq, 0.01);
  check(b.least.allFinite() && b.most.allFinite(), "a bound is not finite");
  check(std::abs(b.least(0) + M_PI * 0.01) <= 1e-15 && std::abs(b.most(0) - M_PI * 0.01) <= 1e-15,
        "a joint at rest does not turn up to its speed cap either way");
  check(std::abs(b.most(2) - 0.01) <= 1e-15, "a joint near its limit turns past it");
  VectorXd move = VectorXd::Zero(6);
  move(0) = 1.0;
  move(1) = -0.5;
  const VectorXd cut = limiter.within_stop(move, VectorXd::Zero(6), 0.01);
  check((cut - M_PI * 0.01 * move).cwiseAbs().maxCoeff() <= 1e-15, "a move does not stop after one step");
}

// A joint with no acceleration cap joins a line that the capped joints set.
void a_run_with_some_joints_capped_keeps_their_caps_and_rests_on_the_goal() {
  RateLimits limits = mixed();
  limits.caps.max_accel(0) = kInf;
  limits.caps.max_accel(4) = kInf;
  const RateLimiter limiter(limits);
  for (const auto& [from, goal] : random_moves(limits, 40, 13)) {
    const std::vector<RateStep> r = run(limiter, from, goal);
    check_caps(limiter, r);
    check(r.back().q == goal, "the run does not rest on the goal");
    for (const RateStep& s : r) check(s.q.allFinite() && s.dq.allFinite(), "a step is not finite");
  }
}

void the_stop_speed_leaves_a_rest_that_the_joint_can_stop_in() {
  std::mt19937 rng(17);
  std::uniform_real_distribution<double> unit(0.0, 1.0);
  for (int i = 0; i < 20000; ++i) {
    const double distance = 1e-6 + 5.0 * unit(rng);
    const double dt = 1e-4 + 0.1 * unit(rng);
    const double accel = 0.5 + 200.0 * unit(rng);
    const double v = RateLimiter::stop_speed(distance, dt, accel);
    const std::string at = " at case " + std::to_string(i);
    check(v > 0 && v * dt <= distance, "the step of the stop speed leaves the rest" + at);
    check(std::abs(v * v + 2 * accel * dt * v - 2 * accel * distance) <= 1e-12 * 2 * accel * distance,
          "the stop speed does not solve v^2 + 2 a dt v = 2 a d" + at);
  }
}

void the_stop_speed_is_zero_at_or_past_the_limit_and_infinite_with_no_limit() {
  for (const double distance : {0.0, -0.3, -kInf})
    check(RateLimiter::stop_speed(distance, 0.01, 12.0) == 0.0, "a joint at or past its limit has a stop speed");
  check(RateLimiter::stop_speed(kInf, 0.01, 12.0) == kInf, "a joint with no limit has a finite stop speed");
  check(RateLimiter::stop_speed(0.2, 0.01, kInf) == 0.2 * (1.0 / 0.01),
        "with no acceleration cap the stop speed does not reach the rest in one step");
}

void the_step_bounds_brake_at_the_stop_speed() {
  const RateLimiter limiter(yam_like());
  VectorXd q = VectorXd::Constant(6, 0.5);
  q(3) = 1.6 - 0.2;
  const VectorXd dq = VectorXd::Constant(6, M_PI);
  check(limiter.step_bounds(q, dq, 0.01).most(3) == RateLimiter::stop_speed(1.6 - q(3), 0.01, 12.0) * 0.01,
        "the range brake of joint 3 is not its stop speed");
}

void each_input_with_no_meaning_is_refused() {
  const auto refused = [](const std::function<void()>& f) {
    try {
      f();
    } catch (const std::invalid_argument&) {
      return true;
    }
    return false;
  };
  const RateLimits good = yam_like();
  std::vector<RateLimits> bad(8, good);
  bad[0].caps.max_speed(2) = 0.0;
  bad[1].caps.max_accel(0) = -1.0;
  bad[2].lower(3) = 2.0;
  bad[3].caps.max_dt = 0.0;
  bad[4].upper = VectorXd::Zero(5);
  bad[5].caps.max_speed(1) = std::nan("");
  bad[6].caps.max_accel(3) = std::nan("");
  bad[7].caps.max_speed(0) = kInf;
  for (std::size_t i = 0; i < bad.size(); ++i)
    check(refused([&] { RateLimiter{bad[i]}; }), "bad limits " + std::to_string(i) + " are taken");
  const RateLimiter limiter(good);
  const VectorXd q = VectorXd::Zero(6);
  check(refused([&] { limiter.step(q, q, q, -0.01); }), "a dt below 0 is taken");
  check(refused([&] { limiter.step(q, q, VectorXd::Zero(7), 0.01); }), "a goal of 7 joints is taken");
  check(refused([&] { limiter.step(q, VectorXd::Constant(6, kInf), q, 0.01); }), "an infinite speed is taken");
  check(refused([&] { limiter.step_bounds(q, q, -0.01); }), "a dt below 0 of step_bounds is taken");
  check(refused([&] { limiter.step_bounds(VectorXd::Zero(5), q, 0.01); }), "step_bounds takes 5 joints");
  check(refused([&] { limiter.within_stop(q, q, 0.0); }), "dt 0 of within_stop is taken");
  check(refused([&] { limiter.goal_within_range(q, VectorXd::Constant(6, std::nan(""))); }), "a NaN goal is taken");
  check(refused([&] { limiter.within_stop(VectorXd::Zero(5), q, 0.01); }), "within_stop takes 5 joints");
  RateStep into;
  check(refused([&] { limiter.step_into(q, q, VectorXd::Zero(7), 0.01, into); }), "step_into takes a goal of 7 joints");
  check(refused([&] { limiter.step_into(q, q, q, -0.01, into); }), "a dt below 0 of step_into is taken");
  VectorXd five(5);
  check(refused([&] { limiter.goal_within_range_into(q, q, five); }), "goal_within_range_into writes 5 joints");
  const double nan = std::nan("");
  check(refused([&] { RateLimiter::stop_speed(nan, 0.01, 12.0); }), "a NaN distance to stop in is taken");
  for (const double dt : {-0.01, kInf, nan})
    check(refused([&] { RateLimiter::stop_speed(0.2, dt, 12.0); }), "the stop speed takes dt " + std::to_string(dt));
  for (const double accel : {0.0, -1.0, nan})
    check(refused([&] { RateLimiter::stop_speed(0.2, 0.01, accel); }),
          "the stop speed takes the acceleration cap " + std::to_string(accel));
  for (const double offset : {-0.1, kInf, nan})
    check(refused([&] { RateLimiter::stop_speed(0.2, 0.01, 12.0, offset); }),
          "the stop speed takes the offset " + std::to_string(offset));
  check(refused([&] { RateLimiter::stop_speed(0.2, 0.01, kInf, 0.1); }), "an offset with an infinite accel is taken");
}

void each_range_brake_with_no_meaning_is_refused() {
  const auto message = [](const RateLimits& limits) -> std::string {
    try {
      RateLimiter{limits};
    } catch (const std::invalid_argument& e) {
      return e.what();
    }
    return "";
  };
  const RateLimits good = with_brake(yam_like(), 6.0, 0.3);
  check(message(good).empty(), "a good range brake is refused");
  check(message(with_brake(yam_like(), 12.0, 0.0)).empty(), "the brake at max_accel with offset 0 is refused");
  RateLimits no_cap = with_brake(no_accel(), kInf, 0.0);
  check(message(no_cap).empty(), "an infinite brake with no acceleration cap is refused");
  no_cap.caps.brake->offset(2) = 0.1;
  check(message(no_cap) == "RateLimits.brake.offset of joint 2 is not 0 with an infinite brake.accel",
        "an offset with an infinite brake accel is taken");
  check(message(with_brake(yam_like(), 12.5, 0.0)) == "RateLimits.brake.accel of joint 0 is above max_accel",
        "a brake accel above max_accel is taken");
  check(message(with_brake(yam_like(), kInf, 0.0)) == "RateLimits.brake.accel of joint 0 is above max_accel",
        "an infinite brake accel with a finite max_accel is taken");
  std::vector<RateLimits> bad(7, good);
  bad[0].caps.brake->accel(1) = 0.0;
  bad[1].caps.brake->accel(1) = std::nan("");
  bad[2].caps.brake->offset(4) = -0.1;
  bad[3].caps.brake->offset(4) = std::nan("");
  bad[4].caps.brake->offset(4) = kInf;
  bad[5].caps.brake->accel = VectorXd::Constant(5, 6.0);
  bad[6].caps.brake->offset = VectorXd::Constant(7, 0.3);
  for (std::size_t i = 0; i < bad.size(); ++i)
    check(message(bad[i]).rfind("RateLimits.brake.", 0) == 0, "bad brake " + std::to_string(i) + " is taken");
}

// The closed form of the stop law with an offset: the root v of (v + c)^2 = 2 a (d - v h), or 0 when it is not
// above 0.
double closed_form(double d, double h, double a, double c) {
  const double b = a * h + c;
  return std::max(0.0, std::sqrt(b * b + 2 * a * d - c * c) - b);
}

void the_stop_speed_with_an_offset_solves_its_law_and_equals_its_closed_form() {
  std::mt19937 rng(23);
  std::uniform_real_distribution<double> unit(0.0, 1.0);
  int moving = 0;
  for (int i = 0; i < 20000; ++i) {
    const double distance = 2.0 * unit(rng) - 0.2;
    const double dt = i % 5 == 0 ? 0.0 : 0.1 * unit(rng);
    const double accel = 0.5 + 30.0 * unit(rng);
    const double offset = i % 7 == 0 ? 0.0 : 0.5 * unit(rng);
    const double v = RateLimiter::stop_speed(distance, dt, accel, offset);
    const double b = accel * dt + offset;
    const double scale = std::sqrt(b * b + std::abs(2 * accel * distance - offset * offset)) + b;
    const std::string at = " at case " + std::to_string(i);
    check(std::abs(v - closed_form(distance, dt, accel, offset)) <= 1e-14 * scale,
          "the stop speed is not the closed form of its law" + at);
    if (v == 0) continue;
    ++moving;
    check(v * dt <= distance, "the step of the stop speed passes the side" + at);
    check(std::abs((v + offset) * (v + offset) - 2 * accel * (distance - v * dt)) <= 1e-12 * 2 * accel * distance,
          "the stop speed does not solve (v + c)^2 = 2 a (d - v dt)" + at);
  }
  check(moving > 10000, "only " + std::to_string(moving) + " cases move");
}

void at_offset_0_the_stop_speed_has_the_bits_of_the_law_with_no_offset() {
  std::mt19937 rng(29);
  std::uniform_real_distribution<double> unit(0.0, 1.0);
  for (int i = 0; i < 20000; ++i) {
    const double d = 1e-6 + 5.0 * unit(rng);
    const double h = 1e-4 + 0.1 * unit(rng);
    const double a = 0.5 + 200.0 * unit(rng);
    // The law of v^2 + 2 a h v = 2 a d before the offset, written out.
    const double brake = a * h;
    const double old = d * (2.0 * a / (std::sqrt(brake * brake + 2.0 * a * d) + brake));
    check(RateLimiter::stop_speed(d, h, a, 0.0) == old && RateLimiter::stop_speed(d, h, a) == old,
          "the stop speed at offset 0 changes its bits at case " + std::to_string(i));
  }
}

void the_stop_speed_is_zero_in_the_rest_band_and_past_the_side_for_every_dt() {
  const double accel = 4.0, offset = 0.3;
  const double band = offset * offset / (2 * accel);
  for (const double dt : {0.0, 1e-4, 1e-3, 0.01, 0.1, 1.0})
    for (const double distance : {band, 0.999 * band, 0.5 * band, 0.0, -1e-3, -1.0, -kInf}) {
      const double v = RateLimiter::stop_speed(distance, dt, accel, offset);
      check(v == 0.0, "a distance of " + std::to_string(distance) + " at dt " + std::to_string(dt) + " gives " +
                          std::to_string(v));
    }
  check(RateLimiter::stop_speed(1.001 * band, 0.01, accel, offset) > 0, "the speed is 0 outside the rest band");
  check(RateLimiter::stop_speed(kInf, 0.0, accel, offset) == kInf, "a side with no limit has a finite speed");
  check(RateLimiter::stop_speed(0.2, 0.0, kInf) == kInf, "with no acceleration cap and dt 0 the speed is finite");
}

void at_dt_0_the_stop_speed_is_the_curve_that_bounds_every_dt() {
  std::mt19937 rng(31);
  std::uniform_real_distribution<double> unit(0.0, 1.0);
  for (int i = 0; i < 20000; ++i) {
    const double accel = 0.5 + 30.0 * unit(rng);
    const double offset = 0.5 * unit(rng);
    const double distance = offset * offset / (2 * accel) + 2.0 * unit(rng);
    const double curve = std::sqrt(2 * accel * distance) - offset;
    const double v0 = RateLimiter::stop_speed(distance, 0.0, accel, offset);
    const std::string at = " at case " + std::to_string(i);
    check(std::abs(v0 - curve) <= 1e-12 * (curve + offset), "dt 0 does not give sqrt(2 a d) - c" + at);
    double last = v0;
    for (const double dt : {1e-4, 1e-3, 0.01, 0.1}) {
      const double v = RateLimiter::stop_speed(distance, dt, accel, offset);
      check(v <= last, "a longer step is faster" + at);
      last = v;
    }
  }
}

void a_step_of_dt_0_is_a_hold() {
  for (const RateLimits& limits : {yam_like(), mixed(), with_brake(yam_like(), 6.0, 0.3), no_accel()}) {
    const RateLimiter limiter(limits);
    const VectorXd q = (VectorXd(6) << 0.0, 1.0, 3.7, 0.0, -0.4, 1.0).finished();
    const VectorXd dq = (VectorXd(6) << 0.5, -1.0, 2.0, 0.0, 4.0, -0.1).finished();
    const RateStep s = limiter.step(q, dq, q + VectorXd::Constant(6, 0.5), 0.0);
    check(s.q == q && s.dq == dq && s.dt == 0.0, "a step of dt 0 moves or changes the speeds");
    check(!s.accel_bound && s.joint_limit.empty(), "a step of dt 0 names a cap");
    const auto bounds = limiter.step_bounds(q, dq, 0.0);
    check(bounds.least == VectorXd::Zero(6) && bounds.most == VectorXd::Zero(6), "the bounds of dt 0 are not 0");
  }
}

// The range brake of each joint of `limiter` at q for a step of h s: {toward lower, toward upper}.
std::pair<VectorXd, VectorXd> range_brake(const RateLimiter& limiter, const VectorXd& q, double h) {
  const RateLimits& l = limiter.limits();
  VectorXd down(q.size()), up(q.size());
  for (int j = 0; j < q.size(); ++j) {
    const double a = l.caps.brake->accel(j), c = l.caps.brake->offset(j);
    down(j) = -RateLimiter::stop_speed(q(j) - l.lower(j), h, a, c);
    up(j) = RateLimiter::stop_speed(l.upper(j) - q(j), h, a, c);
  }
  return {down, up};
}

void each_step_and_its_bounds_keep_the_range_brake() {
  RateLimits mixed_caps = with_brake(mixed(), 0.0, 0.0);
  mixed_caps.caps.max_accel(0) = kInf;
  mixed_caps.caps.max_accel(4) = kInf;
  mixed_caps.caps.brake->accel = (VectorXd(6) << 6.0, 2.5, 10.0, 1.0, 17.0, 4.0).finished();
  mixed_caps.caps.brake->offset = (VectorXd(6) << 0.3, 0.2, 0.0, 0.1, 0.35, 0.5).finished();
  std::mt19937_64 rng(37);
  std::uniform_real_distribution<double> unit(-1.0, 1.0);
  int braked = 0;
  for (const RateLimits& limits : {with_brake(yam_like(), 6.0, 0.3), mixed_caps}) {
    const RateLimiter limiter(limits);
    for (int i = 0; i < 4000; ++i) {
      VectorXd q(6), dq(6), goal(6);
      for (int j = 0; j < 6; ++j) {
        // Some joints start past their range or in the rest band, and some faster than their speed cap or the brake.
        q(j) = 3.5 * unit(rng);
        dq(j) = 1.5 * limits.caps.max_speed(j) * unit(rng);
        goal(j) = q(j) + (i % 3 == 0 ? 1e-3 : 4.0) * unit(rng);
      }
      const double dt = limits.caps.max_dt * (i % 4 == 0 ? 3.0 : 0.2 + std::abs(unit(rng)));
      const double h = std::min(dt, limits.caps.max_dt);
      const RateStep s = limiter.step(q, dq, goal, dt);
      const auto bounds = limiter.step_bounds(q, dq, dt);
      const auto [down, up] = range_brake(limiter, q, h);
      const std::string at = "case " + std::to_string(i);
      check(s.q.allFinite() && s.dq.allFinite() && bounds.least.allFinite() && bounds.most.allFinite(),
            at + " gives a value that is not finite");
      // A speed is a joint step over dt, so its rounding grows as dt shrinks.
      const double rounding = 1e-12 + 1e-14 / h;
      for (int j = 0; j < 6; ++j) {
        const std::string joint = at + " joint " + std::to_string(j);
        check(s.dq(j) <= up(j) + rounding && s.dq(j) >= down(j) - rounding, joint + " passes the range brake");
        check(bounds.most(j) <= up(j) * h && bounds.least(j) >= down(j) * h, joint + " has bounds past the brake");
        const double turn = s.q(j) - q(j);
        check(turn >= bounds.least(j) - 1e-12 && turn <= bounds.most(j) + 1e-12, joint + " turns past its bounds");
      }
      braked += !s.joint_limit.empty();
    }
  }
  check(braked > 1000, "the brake binds in only " + std::to_string(braked) + " cases");
}

// With no acceleration cap, the bounds of one step from rest are the speed cap and the range brake.
void step_scale_takes_a_step_along_its_line_to_the_first_bound() {
  RateLimits limits = with_brake(yam_like(), 6.0, 0.3);
  limits.caps.max_accel = VectorXd::Constant(6, kInf);
  const RateLimiter limiter(limits);
  std::mt19937_64 rng(38);
  std::uniform_real_distribution<double> unit(-1.0, 1.0);
  int cut = 0;
  for (int i = 0; i < 4000; ++i) {
    const VectorXd q = VectorXd::NullaryExpr(6, [&] { return 3.5 * unit(rng); });
    const VectorXd step = VectorXd::NullaryExpr(6, [&] { return (i % 2 ? 0.02 : 0.3) * unit(rng); });
    const double dt = i % 4 ? 0.01 : 0.03;
    const double s = limiter.step_scale(q, step, dt);
    const auto bounds = limiter.step_bounds(q, VectorXd::Zero(6), dt);
    const auto inside = [&](double scale) {
      return (scale * step - bounds.most).maxCoeff() <= 1e-15 && (bounds.least - scale * step).maxCoeff() <= 1e-15;
    };
    const std::string at = "case " + std::to_string(i);
    check(s >= 0.0 && s <= 1.0 && inside(s), at + " passes a bound");
    check(s == 1.0 || !inside(s + 1e-9), at + " is cut below its first bound");
    cut += s > 0.0 && s < 1.0;
  }
  check(cut > 500, "only " + std::to_string(cut) + " steps are cut");
  check(limiter.step_scale(VectorXd::Constant(6, 9.0), VectorXd::Zero(6), 0.01) == 1.0, "a hold is cut");
}

// The counterexample of a backstop that trusts the acceleration cap: the cap cuts the step to 0.9 rad/s, but the
// brake allows 0.1 rad/s.
void the_brake_holds_a_joint_that_comes_too_fast_after_the_acceleration_cap() {
  RateLimits limits;
  limits.caps.max_speed = VectorXd::Constant(1, 2.0);
  limits.caps.max_accel = VectorXd::Constant(1, 1.0);
  limits.caps.max_dt = 0.1;
  limits.caps.brake = RangeBrake{VectorXd::Constant(1, 1.0), VectorXd::Constant(1, 1.0)};
  limits.lower = VectorXd::Constant(1, -1.0);
  limits.upper = VectorXd::Constant(1, 0.615);
  const RateLimiter limiter(limits);
  const VectorXd q = VectorXd::Zero(1);
  for (const double goal : {0.6, 0.0, -0.5}) {
    const RateStep s = limiter.step(q, VectorXd::Ones(1), VectorXd::Constant(1, goal), 0.1);
    check(s.dq(0) <= 0.1 + 1e-15, "the step toward " + std::to_string(goal) + " passes the brake speed 0.1 rad/s");
  }
  const RateStep s = limiter.step(q, VectorXd::Ones(1), VectorXd::Constant(1, 0.6), 0.1);
  check(std::abs(s.dq(0) - 0.1) <= 1e-15 && s.joint_limit == std::vector<int>{0},
        "the brake does not hold the joint at 0.1 rad/s or does not name it");
  check(std::abs(limiter.step_bounds(q, VectorXd::Ones(1), 0.1).most(0) - 0.01) <= 1e-15,
        "the step bounds do not hold the brake");
}

void a_joint_past_its_range_with_a_brake_moves_back_in_only() {
  const RateLimiter limiter(with_brake(yam_like(), 6.0, 0.3));
  VectorXd q = VectorXd::Constant(6, 0.5);
  q(3) = 1.7;  // 0.1 rad past the upper limit
  const VectorXd dq = VectorXd::Constant(6, 1.0);
  const RateStep out = limiter.step(q, dq, q + VectorXd::Constant(6, 0.3), 0.01);
  check(out.q.allFinite() && out.dq.allFinite(), "a joint past its range gives a value that is not finite");
  check(out.q(3) == 1.7 && out.dq(3) == 0.0, "joint 3 moves further out");
  check(limiter.step_bounds(q, dq, 0.01).most(3) == 0.0, "the bounds of joint 3 let it move further out");
  const auto bounds = limiter.step_bounds(q, VectorXd::Zero(6), 0.01);
  check(bounds.most(3) == 0.0 && bounds.least(3) < 0.0, "the bounds of joint 3 at rest do not let it move back in");
  const RateStep in = limiter.step(q, VectorXd::Zero(6), VectorXd::Constant(6, 0.5), 0.01);
  check(in.q(3) < 1.7, "joint 3 does not move back in");
}

void the_step_bounds_brake_at_the_stop_speed_of_the_range_brake() {
  const RateLimiter limiter(with_brake(yam_like(), 6.0, 0.3));
  VectorXd q = VectorXd::Constant(6, 0.5);
  q(3) = 1.6 - 0.2;
  const VectorXd dq = VectorXd::Constant(6, M_PI);
  check(limiter.step_bounds(q, dq, 0.01).most(3) == RateLimiter::stop_speed(1.6 - q(3), 0.01, 6.0, 0.3) * 0.01,
        "the range brake of joint 3 is not its stop speed with the offset");
}

// FR3-like caps: no acceleration cap, and a range brake at 6 rad/s^2 with an offset of 0.3 rad/s.
RateLimits braked_line() { return with_brake(no_accel(), 6.0, 0.3); }

// The goal band of a brake at 6 rad/s^2 with an offset of 0.3 rad/s and a max_dt of 0.01 s: 0.0105 rad. Its rest band
// is 0.0075 rad.
constexpr double kBand = 0.3 * 0.3 / 12.0 + 0.3 * 0.01;

void the_goal_range_is_the_joint_range_less_the_goal_band() {
  const RateLimits yam = yam_like();
  for (const RateLimits& limits : {yam, with_brake(yam, 6.0, 0.0), with_brake(no_accel(), kInf, 0.0)}) {
    const RateLimiter limiter(limits);
    check(limiter.goal_lower() == yam.lower && limiter.goal_upper() == yam.upper,
          "with no brake, or a brake with offset 0, the goal range is not the joint range");
  }
  const RateLimiter braked(with_brake(yam, 6.0, 0.3));
  const VectorXd band = VectorXd::Constant(6, kBand);
  check((braked.goal_lower() - (yam.lower + band)).cwiseAbs().maxCoeff() <= 1e-15 &&
            (braked.goal_upper() - (yam.upper - band)).cwiseAbs().maxCoeff() <= 1e-15,
        "the goal range is not the joint range less offset^2 / (2 accel) + offset max_dt");
  const RateLimiter open(with_brake(mixed(), 2.0, 0.1));
  check(open.goal_lower()(0) == -kInf && open.goal_upper()(3) == kInf, "a side with no limit gets a limit");
  VectorXd q = VectorXd::Constant(6, 0.5);
  q(4) = yam.upper(4) - 0.5 * kBand;  // in the band
  const VectorXd goal = (VectorXd(6) << 9.0, -9.0, 0.6, 1.6, 9.0, 0.5).finished();
  const VectorXd inside = braked.goal_within_range(q, goal);
  check(inside(0) == braked.goal_upper()(0) && inside(1) == braked.goal_lower()(1) && inside(2) == 0.6,
        "goal_within_range does not clamp the goal into the goal range");
  check(inside(3) == braked.goal_upper()(3) && inside(4) == q(4), "a goal in the band does not go to its edge");
  RateLimits narrow = with_brake(yam, 6.0, 0.3);
  narrow.lower(3) = narrow.upper(3) - 0.022;
  RateLimiter{narrow};
  narrow.lower(3) = narrow.upper(3) - 0.02;
  std::string message;
  try {
    RateLimiter{narrow};
  } catch (const std::invalid_argument& e) {
    message = e.what();
  }
  check(message == "RateLimits of joint 3 have a brake band that leaves no goal range",
        "a joint range narrower than two goal bands is taken");
}

// The most distance, rad, of the joints `out` from the line from q to aim.
double off_line(const VectorXd& q, const VectorXd& aim, const VectorXd& out) {
  const VectorXd line = aim - q;
  const VectorXd step = out - q;
  if (line.squaredNorm() == 0) return step.cwiseAbs().maxCoeff();
  return (step - (step.dot(line) / line.squaredNorm()) * line).cwiseAbs().maxCoeff();
}

// Runs from rest toward goals near the sides: each step keeps the brake, a step that the acceleration cap does not
// cut stays on its line, and each run rests on the goal inside the goal range.
void with_a_brake_each_step_keeps_it_and_a_step_with_no_acceleration_cut_stays_on_its_line() {
  std::mt19937_64 rng(41);
  std::uniform_real_distribution<double> unit(0.0, 1.0);
  int line_braked = 0;
  for (const RateLimits& limits : {braked_line(), with_brake(yam_like(), 6.0, 0.3)}) {
    const RateLimiter limiter(limits);
    const double h = limits.caps.max_dt;
    for (int i = 0; i < 100; ++i) {
      VectorXd q(6), goal(6);
      for (int j = 0; j < 6; ++j) {
        const double span = limits.upper(j) - limits.lower(j);
        q(j) = limits.lower(j) + span * (0.2 + 0.6 * unit(rng));
        // Within 0.03 rad of a side: some goals in the band, some past the side.
        const double side = 0.03 - 0.04 * unit(rng);
        goal(j) = unit(rng) < 0.5 ? limits.lower(j) + side : limits.upper(j) - side;
      }
      const VectorXd aim = limiter.goal_within_range(q, goal);
      VectorXd at = q, dq = VectorXd::Zero(6);
      for (int k = 0; k < 3000 && !(k > 0 && dq.isZero()); ++k) {
        const RateStep s = limiter.step(at, dq, goal, h);
        const auto [down, up] = range_brake(limiter, at, h);
        const std::string where = "run " + std::to_string(i) + " step " + std::to_string(k);
        check(((s.dq - up).array() <= 1e-12 + 1e-14 / h).all() && ((down - s.dq).array() <= 1e-12 + 1e-14 / h).all(),
              where + " passes the brake");
        if (!s.accel_bound) check(off_line(at, aim, s.q) <= 1e-12, where + " leaves its line");
        // Toward the aim no goal moves, so a joint that the step names is a joint that brakes.
        line_braked += !s.accel_bound && !limiter.step(at, dq, aim, h).joint_limit.empty();
        at = s.q;
        dq = s.dq;
      }
      check(dq.isZero() && at == aim, "run " + std::to_string(i) + " does not rest on its goal");
    }
  }
  check(line_braked > 1000, "the brake slows the line in only " + std::to_string(line_braked) + " steps");
}

// The goal of a joint in the goal band is at most as deep as the joint, so the joint does not move toward its side.
void a_joint_in_the_goal_band_keeps_its_place_and_rests() {
  for (const RateLimits& limits : {braked_line(), with_brake(yam_like(), 6.0, 0.3)}) {
    const RateLimiter limiter(limits);
    // In the band outside the rest band, in the rest band, and past the range.
    for (const double depth : {0.9 * kBand, 0.2 * kBand, -0.01}) {
      VectorXd q = VectorXd::Constant(6, 0.5);
      q(3) = limits.upper(3) - depth;
      VectorXd goal = q;
      goal(3) = limits.upper(3) + 0.1;
      const RateStep s = limiter.step(q, VectorXd::Zero(6), goal, 0.01);
      const std::string at = " at depth " + std::to_string(depth);
      check(s.q == q && s.dq.isZero() && s.joint_limit == std::vector<int>{3}, "a joint in the band moves" + at);
      goal(3) = q(3) - 0.1;
      check(limiter.step(q, VectorXd::Zero(6), goal, 0.01).q(3) < q(3), "a joint in the band does not move out" + at);
    }
  }
}

// Joint 3 is 0.05 rad from its upper limit, and its brake allows 0.44 rad/s: the whole line slows to that speed.
void joint_limit_names_a_joint_whose_brake_slows_the_line() {
  const RateLimiter limiter(braked_line());
  VectorXd q = VectorXd::Constant(6, 0.5);
  q(3) = 1.6 - 0.05;
  VectorXd goal = q;
  goal(0) += 0.05;
  goal(3) += 0.03;
  const RateStep s = limiter.step(q, VectorXd::Zero(6), goal, 0.01);
  check(s.joint_limit == std::vector<int>{3} && !s.accel_bound, "joint 3 is not the joint that slows the line");
  check(std::abs(s.dq(3) - RateLimiter::stop_speed(0.05, 0.01, 6.0, 0.3)) <= 1e-12,
        "joint 3 does not move at its brake speed");
  check(std::abs(s.dq(0) * 0.03 - s.dq(3) * 0.05) <= 1e-15, "the step leaves its line");
  const RateStep free = RateLimiter(no_accel()).step(q, VectorXd::Zero(6), goal, 0.01);
  check(free.joint_limit.empty() && free.dq(0) > 2 * s.dq(0), "with no brake the line is not faster");
}

// The brake of joint 1 sets the rate of the line, and its line speed d (up / d) can pass up by one ulp. With no
// acceleration cut the step keeps that speed, so it stays on its line, and the backstop does not cut it to up. A step
// of 2^-7 s and q = 0 keep each product exact.
void a_joint_whose_brake_sets_the_line_keeps_its_line_speed() {
  RateLimits limits = braked_line();
  limits.caps.max_dt = 1.0 / 128;
  limits.lower(1) = -1.0;
  limits.upper(1) = 0.05;
  const RateLimiter limiter(limits);
  const double h = limits.caps.max_dt;
  const VectorXd q = VectorXd::Zero(6);
  const double up = limiter.step_bounds(q, q, h).most(1) / h;
  int over = 0;
  for (int k = 0; k < 1000; ++k) {
    VectorXd goal = q;
    goal(1) = 0.01 + k * 1e-6;
    const double line_speed = goal(1) * (up / goal(1));
    if (line_speed == up) continue;
    ++over;
    const RateStep s = limiter.step(q, q, goal, h);
    check(s.dq(1) == line_speed && s.joint_limit == std::vector<int>{1},
          "the backstop cuts the line speed of joint 1 at a goal of " + std::to_string(goal(1)));
  }
  check(over > 10, "the line speed passes the brake in only " + std::to_string(over) + " cases");
}

// A joint near its upper limit moves toward it faster than its brake, and the goal reverses it or keeps its way. The
// acceleration cap cuts the change of speed, so the backstop brakes the joint past the acceleration cap.
void after_an_acceleration_cut_the_backstop_brakes_a_joint_too_fast() {
  RateLimits mixed_caps = with_brake(mixed(), 2.0, 0.1);
  mixed_caps.caps.max_accel(0) = kInf;
  mixed_caps.caps.max_accel(4) = kInf;
  for (const RateLimits& limits : {with_brake(yam_like(), 6.0, 0.3), mixed_caps}) {
    const RateLimiter limiter(limits);
    const double h = limits.caps.max_dt;
    VectorXd q = VectorXd::Constant(6, 0.1);
    q(1) = limits.upper(1) - 0.05;
    VectorXd dq = VectorXd::Zero(6);
    dq(1) = 1.4;
    const auto [down, up] = range_brake(limiter, q, h);
    check(dq(1) > 2 * up(1), "joint 1 is not too fast for its brake");
    for (const double way : {-0.5, 0.02}) {
      VectorXd goal = q;
      goal(0) += 0.3;
      goal(1) += way;
      const RateStep s = limiter.step(q, dq, goal, h);
      const std::string at = " with a move of " + std::to_string(way);
      check(s.accel_bound, "the acceleration cap does not cut the step" + at);
      check(std::abs(s.dq(1) - up(1)) <= 1e-12 + 1e-14 / h && s.joint_limit == std::vector<int>{1},
            "the backstop does not brake joint 1 to its brake speed" + at);
      check(((s.dq - up).array() <= 1e-12).all() && ((down - s.dq).array() <= 1e-12).all(), "a joint passes" + at);
    }
  }
}

// RateStep(n) holds a step of n joints, so that the first step_into takes no heap memory.
void a_sized_rate_step_holds_n_joints() {
  const RateStep s(7);
  check(s.q.size() == 7 && s.dq.size() == 7 && s.joint_limit.empty() && s.joint_limit.capacity() >= 7,
        "RateStep(7) does not hold 7 joints");
  check(RateStep().q.size() == 0, "the default RateStep holds joints");
}

// step_into reads q, dq and goal while it writes out.q and out.dq, so it refuses a RateStep that holds them.
void step_into_refuses_a_rate_step_that_holds_its_input() {
  const RateLimiter limiter(yam_like());
  const VectorXd q = VectorXd::Constant(6, 0.5), rest = VectorXd::Zero(6);
  RateStep s = limiter.step(q, rest, q, 0.01);
  const auto refused = [&](const std::function<void()>& f) {
    try {
      f();
    } catch (const std::invalid_argument&) {
      return true;
    }
    return false;
  };
  check(refused([&] { limiter.step_into(s.q, rest, q, 0.01, s); }), "q in out.q is taken");
  check(refused([&] { limiter.step_into(q, s.dq, q, 0.01, s); }), "dq in out.dq is taken");
  check(refused([&] { limiter.step_into(q, s.q, q, 0.01, s); }), "dq in out.q is taken");
  check(refused([&] { limiter.step_into(q, rest, s.dq, 0.01, s); }), "goal in out.dq is taken");
}

bool same_bits(const RateStep& a, const RateStep& b) {
  return a.q == b.q && a.dq == b.dq && a.accel_bound == b.accel_bound && a.joint_limit == b.joint_limit &&
         a.dt == b.dt;
}

void the_core_gives_the_recorded_result_of_each_case() {
  const auto cases = rate_cases::read_cases(SK_RATE_CASES);
  check(cases.size() >= 80, "the case file holds " + std::to_string(cases.size()) + " cases");
  // One RateStep for all cases: step_into writes each field of it.
  RateStep into;
  for (const auto& c : cases) {
    const RateStep s = RateLimiter(c.limits).step(c.q, c.dq, c.goal, c.dt);
    RateLimiter(c.limits).step_into(c.q, c.dq, c.goal, c.dt, into);
    check(same_bits(into, s), c.label + ": step_into does not give the bits of step");
    check((s.q - c.result.q).cwiseAbs().maxCoeff() <= 1e-12 && (s.dq - c.result.dq).cwiseAbs().maxCoeff() <= 1e-9,
          c.label + ": the joints differ from the recorded result");
    check(s.accel_bound == c.result.accel_bound && s.joint_limit == c.result.joint_limit,
          c.label + ": the caps that bind differ from the recorded result");
    // The brake at max_accel with offset 0 is the brake with none set, bit for bit.
    RateLimits braked = c.limits;
    braked.caps.brake = RangeBrake{c.limits.caps.max_accel, VectorXd::Zero(c.q.size())};
    const RateStep b = RateLimiter(braked).step(c.q, c.dq, c.goal, c.dt);
    check(same_bits(b, s), c.label + ": the brake at max_accel with offset 0 changes the step");
    // A brake that binds early: each step_into has the bits of step.
    const RateLimiter early(with_brake(c.limits, 0.5 * c.limits.caps.max_accel.minCoeff(), 0.2));
    early.step_into(c.q, c.dq, c.goal, c.dt, into);
    check(same_bits(into, early.step(c.q, c.dq, c.goal, c.dt)), c.label + ": step_into with a brake is not step");
  }
}

}  // namespace

int main() {
  const std::vector<std::pair<const char*, std::function<void()>>> tests = {
      {"from_rest_each_joint_keeps_the_speed_and_acceleration_caps",
       from_rest_each_joint_keeps_the_speed_and_acceleration_caps},
      {"the_joints_stop_on_the_goal_with_no_overshoot", the_joints_stop_on_the_goal_with_no_overshoot},
      {"a_shorter_tick_after_a_landing_does_not_pass_the_goal", a_shorter_tick_after_a_landing_does_not_pass_the_goal},
      {"with_any_tick_length_the_joints_keep_the_caps_and_do_not_pass_the_goal_or_range",
       with_any_tick_length_the_joints_keep_the_caps_and_do_not_pass_the_goal_or_range},
      {"a_short_move_rests_on_the_goal_within_five_steps", a_short_move_rests_on_the_goal_within_five_steps},
      {"a_joint_rests_exactly_on_a_goal_or_a_limit_at_zero", a_joint_rests_exactly_on_a_goal_or_a_limit_at_zero},
      {"all_joints_keep_one_direction", all_joints_keep_one_direction},
      {"a_joint_stops_at_its_limit_when_the_goal_is_past_it", a_joint_stops_at_its_limit_when_the_goal_is_past_it},
      {"a_fast_joint_brakes_to_stop_on_its_limit", a_fast_joint_brakes_to_stop_on_its_limit},
      {"a_joint_too_fast_near_its_limit_stops_on_it_past_the_acceleration_cap",
       a_joint_too_fast_near_its_limit_stops_on_it_past_the_acceleration_cap},
      {"a_joint_past_its_limit_can_move_back_in_only", a_joint_past_its_limit_can_move_back_in_only},
      {"a_late_tick_counts_one_tick", a_late_tick_counts_one_tick},
      {"a_stopped_joint_holds", a_stopped_joint_holds},
      {"every_step_turns_each_joint_within_its_step_bounds", every_step_turns_each_joint_within_its_step_bounds},
      {"a_far_goal_on_one_joint_turns_it_to_its_bound", a_far_goal_on_one_joint_turns_it_to_its_bound},
      {"the_step_bounds_keep_the_caps_and_the_range_brake", the_step_bounds_keep_the_caps_and_the_range_brake},
      {"goal_within_range_moves_a_goal_past_the_range_onto_it", goal_within_range_moves_a_goal_past_the_range_onto_it},
      {"range_from_keeps_a_joint_past_the_range_in_its_place", range_from_keeps_a_joint_past_the_range_in_its_place},
      {"goal_within_range_clamps_into_the_range_from_q", goal_within_range_clamps_into_the_range_from_q},
      {"within_stop_keeps_the_part_of_a_move_that_the_joints_can_stop_in",
       within_stop_keeps_the_part_of_a_move_that_the_joints_can_stop_in},
      {"with_no_acceleration_cap_a_step_takes_the_line_at_the_speed_cap_and_lands_on_a_goal_in_reach",
       with_no_acceleration_cap_a_step_takes_the_line_at_the_speed_cap_and_lands_on_a_goal_in_reach},
      {"with_no_acceleration_cap_a_joint_stops_on_its_limit_in_one_step",
       with_no_acceleration_cap_a_joint_stops_on_its_limit_in_one_step},
      {"with_no_acceleration_cap_the_bounds_and_the_stop_are_one_step_at_the_speed_cap",
       with_no_acceleration_cap_the_bounds_and_the_stop_are_one_step_at_the_speed_cap},
      {"a_run_with_some_joints_capped_keeps_their_caps_and_rests_on_the_goal",
       a_run_with_some_joints_capped_keeps_their_caps_and_rests_on_the_goal},
      {"the_stop_speed_leaves_a_rest_that_the_joint_can_stop_in",
       the_stop_speed_leaves_a_rest_that_the_joint_can_stop_in},
      {"the_stop_speed_is_zero_at_or_past_the_limit_and_infinite_with_no_limit",
       the_stop_speed_is_zero_at_or_past_the_limit_and_infinite_with_no_limit},
      {"the_step_bounds_brake_at_the_stop_speed", the_step_bounds_brake_at_the_stop_speed},
      {"each_input_with_no_meaning_is_refused", each_input_with_no_meaning_is_refused},
      {"each_range_brake_with_no_meaning_is_refused", each_range_brake_with_no_meaning_is_refused},
      {"the_stop_speed_with_an_offset_solves_its_law_and_equals_its_closed_form",
       the_stop_speed_with_an_offset_solves_its_law_and_equals_its_closed_form},
      {"at_offset_0_the_stop_speed_has_the_bits_of_the_law_with_no_offset",
       at_offset_0_the_stop_speed_has_the_bits_of_the_law_with_no_offset},
      {"the_stop_speed_is_zero_in_the_rest_band_and_past_the_side_for_every_dt",
       the_stop_speed_is_zero_in_the_rest_band_and_past_the_side_for_every_dt},
      {"at_dt_0_the_stop_speed_is_the_curve_that_bounds_every_dt",
       at_dt_0_the_stop_speed_is_the_curve_that_bounds_every_dt},
      {"a_step_of_dt_0_is_a_hold", a_step_of_dt_0_is_a_hold},
      {"each_step_and_its_bounds_keep_the_range_brake", each_step_and_its_bounds_keep_the_range_brake},
      {"step_scale_takes_a_step_along_its_line_to_the_first_bound",
       step_scale_takes_a_step_along_its_line_to_the_first_bound},
      {"the_brake_holds_a_joint_that_comes_too_fast_after_the_acceleration_cap",
       the_brake_holds_a_joint_that_comes_too_fast_after_the_acceleration_cap},
      {"a_joint_past_its_range_with_a_brake_moves_back_in_only",
       a_joint_past_its_range_with_a_brake_moves_back_in_only},
      {"the_step_bounds_brake_at_the_stop_speed_of_the_range_brake",
       the_step_bounds_brake_at_the_stop_speed_of_the_range_brake},
      {"the_goal_range_is_the_joint_range_less_the_goal_band", the_goal_range_is_the_joint_range_less_the_goal_band},
      {"with_a_brake_each_step_keeps_it_and_a_step_with_no_acceleration_cut_stays_on_its_line",
       with_a_brake_each_step_keeps_it_and_a_step_with_no_acceleration_cut_stays_on_its_line},
      {"a_joint_in_the_goal_band_keeps_its_place_and_rests", a_joint_in_the_goal_band_keeps_its_place_and_rests},
      {"joint_limit_names_a_joint_whose_brake_slows_the_line", joint_limit_names_a_joint_whose_brake_slows_the_line},
      {"a_joint_whose_brake_sets_the_line_keeps_its_line_speed",
       a_joint_whose_brake_sets_the_line_keeps_its_line_speed},
      {"after_an_acceleration_cut_the_backstop_brakes_a_joint_too_fast",
       after_an_acceleration_cut_the_backstop_brakes_a_joint_too_fast},
      {"a_sized_rate_step_holds_n_joints", a_sized_rate_step_holds_n_joints},
      {"step_into_refuses_a_rate_step_that_holds_its_input", step_into_refuses_a_rate_step_that_holds_its_input},
      {"the_core_gives_the_recorded_result_of_each_case", the_core_gives_the_recorded_result_of_each_case},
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
