// Checks the RateLimiter in include/shared_kinematics/rate_limiter.hpp, and its result on the steps of
// tests/rate_cases.txt (SK_RATE_CASES), which the Python tests check too. Needs only Eigen.

#include <cmath>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <limits>
#include <random>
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
  limits.max_speed = VectorXd::Constant(6, M_PI);
  limits.max_accel = VectorXd::Constant(6, 12.0);
  limits.lower = (VectorXd(6) << -2.6, 0.0, 0.0, -1.6, -1.6, -2.1).finished();
  limits.upper = (VectorXd(6) << 3.1, 3.6, 3.6, 1.6, 1.6, 2.1).finished();
  limits.max_dt = max_dt;
  return limits;
}

RateLimits mixed() {
  RateLimits limits;
  limits.max_speed = (VectorXd(6) << 2.0, 1.5, 3.0, 0.5, 4.0, 2.5).finished();
  limits.max_accel = (VectorXd(6) << 10.0, 5.0, 20.0, 2.0, 30.0, 8.0).finished();
  limits.lower = (VectorXd(6) << -kInf, -1.0, -2.0, -kInf, -0.5, -3.0).finished();
  limits.upper = (VectorXd(6) << kInf, 1.0, 2.0, kInf, 0.5, 3.0).finished();
  limits.max_dt = 0.002;
  return limits;
}

struct Run {
  std::vector<RateStep> steps;
  VectorXd q0;
};

// Steps from `q` at rest toward `goal` until a step does not move, at most `most` steps.
Run run(const RateLimiter& limiter, const VectorXd& q, const VectorXd& goal, int most = 20000) {
  Run out{{}, q};
  VectorXd at = q, dq = VectorXd::Zero(q.size());
  const double dt = limiter.limits().max_dt;
  for (int i = 0; i < most; ++i) {
    out.steps.push_back(limiter.step(at, dq, goal, dt));
    if (out.steps.back().q == at && out.steps.back().dq.isZero()) break;
    at = out.steps.back().q;
    dq = out.steps.back().dq;
  }
  check(out.steps.back().dq.isZero(), "the run does not stop in " + std::to_string(most) + " steps");
  return out;
}

void check_caps(const RateLimiter& limiter, const Run& r) {
  const RateLimits& l = limiter.limits();
  VectorXd before = VectorXd::Zero(r.q0.size());
  for (std::size_t i = 0; i < r.steps.size(); ++i) {
    const VectorXd& dq = r.steps[i].dq;
    for (int j = 0; j < dq.size(); ++j) {
      check(std::abs(dq(j)) <= l.max_speed(j) + kRounding,
            "step " + std::to_string(i) + " joint " + std::to_string(j) + " goes past the speed cap");
      check(std::abs(dq(j) - before(j)) <= l.max_accel(j) * l.max_dt + kRounding,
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
      const Run r = run(limiter, from, goal);
      check(!r.steps.empty() && r.steps.back().q == goal, "the run does not end on the goal");
      check_caps(limiter, r);
      check(r.steps.front().accel_bound, "the first step from rest does not report the acceleration cap");
    }
  }
}

void the_joints_stop_on_the_goal_with_no_overshoot() {
  for (const RateLimits& limits : {yam_like(), mixed()}) {
    const RateLimiter limiter(limits);
    for (const auto& [from, goal] : random_moves(limits, 40, 11)) {
      const Run r = run(limiter, from, goal);
      check(r.steps.back().q == goal && r.steps.back().dq.isZero(), "the run does not rest on the goal");
      for (const RateStep& s : r.steps)
        for (int j = 0; j < goal.size(); ++j)
          check((s.q(j) - goal(j)) * (from(j) - goal(j)) >= 0, "joint " + std::to_string(j) + " passes the goal");
    }
  }
}

void a_short_move_lands_on_the_goal_in_one_step() {
  const RateLimiter limiter(yam_like());
  const VectorXd from = VectorXd::Constant(6, 0.5);
  const VectorXd goal = from + VectorXd::Constant(6, 1e-4);
  const RateStep s = limiter.step(from, VectorXd::Zero(6), goal, 0.01);
  check(s.q == goal && !s.accel_bound, "a move of 1e-4 rad does not land in one step");
  check(limiter.step(goal, s.dq, goal, 0.01).dq.isZero(), "the step after the landing does not stop");
}

void all_joints_keep_one_direction() {
  for (const RateLimits& limits : {yam_like(), mixed()}) {
    const RateLimiter limiter(limits);
    for (const auto& [from, goal] : random_moves(limits, 40, 13)) {
      const VectorXd line = goal - from;
      double last = 0.0;
      for (const RateStep& s : run(limiter, from, goal).steps) {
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
  const Run r = run(limiter, from, goal);
  bool braked = false;
  for (const RateStep& s : r.steps) {
    check(s.q(1) <= 3.6, "joint 1 passes its upper limit");
    for (int j : s.joint_limit) braked |= j == 1;
  }
  check(braked, "joint 1 does not report the brake at its limit");
  check(r.steps.back().q(1) == 3.6 && r.steps.back().dq(1) == 0.0, "joint 1 does not stop on its limit");
  check(r.steps.back().q(0) == 2.0, "joint 0 does not reach its goal");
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
  std::vector<RateLimits> bad(6, good);
  bad[0].max_speed(2) = 0.0;
  bad[1].max_accel(0) = kInf;
  bad[2].lower(3) = 2.0;
  bad[3].max_dt = 0.0;
  bad[4].upper = VectorXd::Zero(5);
  bad[5].max_speed(1) = std::nan("");
  for (std::size_t i = 0; i < bad.size(); ++i)
    check(refused([&] { RateLimiter{bad[i]}; }), "bad limits " + std::to_string(i) + " are taken");
  const RateLimiter limiter(good);
  const VectorXd q = VectorXd::Zero(6);
  check(refused([&] { limiter.step(q, q, q, 0.0); }), "dt 0 is taken");
  check(refused([&] { limiter.step(q, q, VectorXd::Zero(7), 0.01); }), "a goal of 7 joints is taken");
  check(refused([&] { limiter.step(q, VectorXd::Constant(6, kInf), q, 0.01); }), "an infinite speed is taken");
}

void the_core_gives_the_recorded_result_of_each_case() {
  const auto cases = rate_cases::read_cases(SK_RATE_CASES);
  check(cases.size() >= 80, "the case file holds " + std::to_string(cases.size()) + " cases");
  for (const auto& c : cases) {
    const RateStep s = RateLimiter(c.limits).step(c.q, c.dq, c.goal, c.dt);
    check((s.q - c.result.q).cwiseAbs().maxCoeff() <= 1e-12 && (s.dq - c.result.dq).cwiseAbs().maxCoeff() <= 1e-9,
          c.label + ": the joints differ from the recorded result");
    check(s.accel_bound == c.result.accel_bound && s.joint_limit == c.result.joint_limit,
          c.label + ": the caps that bind differ from the recorded result");
  }
}

}  // namespace

int main() {
  const std::vector<std::pair<const char*, std::function<void()>>> tests = {
      {"from_rest_each_joint_keeps_the_speed_and_acceleration_caps",
       from_rest_each_joint_keeps_the_speed_and_acceleration_caps},
      {"the_joints_stop_on_the_goal_with_no_overshoot", the_joints_stop_on_the_goal_with_no_overshoot},
      {"a_short_move_lands_on_the_goal_in_one_step", a_short_move_lands_on_the_goal_in_one_step},
      {"all_joints_keep_one_direction", all_joints_keep_one_direction},
      {"a_joint_stops_at_its_limit_when_the_goal_is_past_it", a_joint_stops_at_its_limit_when_the_goal_is_past_it},
      {"a_fast_joint_brakes_to_stop_on_its_limit", a_fast_joint_brakes_to_stop_on_its_limit},
      {"a_joint_too_fast_near_its_limit_stops_on_it_past_the_acceleration_cap",
       a_joint_too_fast_near_its_limit_stops_on_it_past_the_acceleration_cap},
      {"a_joint_past_its_limit_can_move_back_in_only", a_joint_past_its_limit_can_move_back_in_only},
      {"a_late_tick_counts_one_tick", a_late_tick_counts_one_tick},
      {"a_stopped_joint_holds", a_stopped_joint_holds},
      {"each_input_with_no_meaning_is_refused", each_input_with_no_meaning_is_refused},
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
