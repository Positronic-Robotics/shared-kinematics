// Checks the JointStream in include/shared_kinematics/joint_stream.hpp. Needs only Eigen.

#include <cmath>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "shared_kinematics/joint_stream.hpp"

namespace {

using Eigen::VectorXd;
using shared_kinematics::JointStream;
using shared_kinematics::RateLimiter;
using shared_kinematics::RateLimits;
using shared_kinematics::RateStep;

constexpr double kTick = 0.01;
constexpr double kRestAfter = 0.04;

struct Failure {
  std::string what;
};

void check(bool ok, const std::string& what) {
  if (!ok) throw Failure{what};
}

RateLimits yam_like() {
  return RateLimits{{(VectorXd(6) << M_PI, 2.0, 2.0, M_PI, M_PI, M_PI).finished(), VectorXd::Constant(6, 12.0), kTick},
                    (VectorXd(6) << -2.6, 0.0, 0.0, -1.6, -1.6, -2.1).finished(),
                    (VectorXd(6) << 3.1, 3.6, 3.6, 1.6, 1.6, 2.1).finished()};
}

const VectorXd kStart = VectorXd::Constant(6, 0.5);
const VectorXd kGoal = (VectorXd(6) << 1.3, 1.2, 0.2, -0.4, 0.9, 0.5).finished();

void each_step_is_the_limiter_step_from_the_joints_sent() {
  JointStream stream(yam_like(), kRestAfter);
  const RateLimiter limiter(yam_like());
  stream.reset(kStart, 10.0);
  for (int i = 1; i <= 400; ++i) {
    const double now = 10.0 + i * kTick;
    const RateStep want = limiter.step(stream.sent(), stream.speeds(), kGoal, now - (10.0 + (i - 1) * kTick));
    const RateStep s = stream.step(kGoal, now);
    check(s.q == want.q && s.dq == want.dq, "step " + std::to_string(i) + " is not the limiter step");
    check(std::abs(s.dt - kTick) <= 1e-12, "step " + std::to_string(i) + " does not count one tick");
  }
  check(stream.sent() == kGoal && stream.speeds().isZero(), "the stream does not rest on the goal");
}

void a_gap_longer_than_rest_after_starts_from_rest() {
  const RateLimiter limiter(yam_like());
  for (const double gap : {0.03, 0.05}) {
    JointStream stream(yam_like(), kRestAfter);
    stream.reset(kStart, 0.0);
    for (int i = 1; i <= 20; ++i) stream.step(kGoal, i * kTick);
    const VectorXd q = stream.sent(), dq = stream.speeds();
    check(!dq.isZero(), "the stream is not moving before the gap");
    const RateStep s = stream.step(kGoal, 20 * kTick + gap);
    const RateStep want = limiter.step(q, gap > kRestAfter ? VectorXd(VectorXd::Zero(6)) : dq, kGoal, gap);
    check(s.q == want.q && s.dq == want.dq, "a gap of " + std::to_string(gap) + " s starts at wrong speeds");
    check(s.dt == kTick, "a late tick counts more than max_dt");
  }
}

// The next step starts from the speeds of a reset, or from rest after a gap longer than rest_after.
void a_reset_with_speeds_starts_the_next_step_from_them() {
  const RateLimiter limiter(yam_like());
  const VectorXd speeds = (VectorXd(6) << 1.0, -0.5, 0.8, 0.0, 2.0, -1.5).finished();
  for (const double gap : {kTick, 0.05}) {
    JointStream stream(yam_like(), kRestAfter);
    stream.reset(kStart, 1.0, speeds);
    check(stream.sent() == kStart && stream.speeds() == speeds, "the reset does not keep the joints and the speeds");
    const RateStep s = stream.step(kGoal, 1.0 + gap);
    const VectorXd from = gap > kRestAfter ? VectorXd(VectorXd::Zero(6)) : speeds;
    const RateStep want = limiter.step(kStart, from, kGoal, gap);
    check(s.q == want.q && s.dq == want.dq, "a step " + std::to_string(gap) + " s after the reset starts wrong");
  }
}

// Speeds above the speed cap slow toward it within the acceleration cap, and then each step keeps the cap.
void a_reset_above_the_speed_cap_slows_to_the_cap_within_the_acceleration_cap() {
  const RateLimits limits = yam_like();
  JointStream stream(limits, kRestAfter);
  VectorXd before = VectorXd::Zero(6);
  before(1) = 3.0;
  before(2) = -2.5;
  const VectorXd start = VectorXd::Constant(6, 1.5);
  VectorXd goal = start;
  goal(1) = 3.0;
  goal(2) = 0.3;
  stream.reset(start, 0.0, before);
  for (int i = 1; i <= 30; ++i) {
    const RateStep s = stream.step(goal, i * kTick);
    for (int j = 0; j < 6; ++j) {
      const std::string joint = "step " + std::to_string(i) + " joint " + std::to_string(j);
      check(std::abs(s.dq(j) - before(j)) <= limits.caps.max_accel(j) * kTick + 1e-12, joint + " passes the accel cap");
      check(std::abs(s.dq(j)) <= std::max(std::abs(before(j)), limits.caps.max_speed(j)) + 1e-12, joint + " speeds up");
    }
    before = s.dq;
  }
  check((before.cwiseAbs() - limits.caps.max_speed).maxCoeff() <= 1e-12, "the speeds do not reach the speed cap");
}

void commit_takes_the_joints_sent_and_their_speeds() {
  JointStream stream(yam_like(), kRestAfter);
  stream.reset(kStart, 0.0);
  for (int i = 1; i <= 10; ++i) stream.step(kGoal, i * kTick);
  const VectorXd before = stream.sent();
  const RateStep s = stream.step(kGoal, 11 * kTick);
  const VectorXd cut = before + 0.5 * (s.q - before);
  stream.commit(cut);
  check(stream.sent() == cut, "commit does not keep the joints sent");
  check((stream.speeds() - (cut - before) / kTick).cwiseAbs().maxCoeff() <= 1e-12,
        "commit does not give the speeds of the joints sent");
  const RateStep want = RateLimiter(yam_like()).step(cut, stream.speeds(), kGoal, kTick);
  check(stream.step(kGoal, 12 * kTick).q == want.q, "the step after a commit does not start from the joints sent");
}

void travel_time_is_the_time_of_the_run() {
  JointStream stream(yam_like(), kRestAfter);
  stream.reset(kStart, 0.0);
  const double planned = stream.travel_time(kGoal, kTick);
  int steps = 0;
  while (!(stream.sent() == kGoal && stream.speeds().isZero())) stream.step(kGoal, ++steps * kTick);
  // The last step holds the goal at zero speed, so the travel ends one step before it.
  check(std::abs(planned - (steps - 1) * kTick) <= 1e-9,
        "travel_time " + std::to_string(planned) + " s is not the run of " + std::to_string(steps - 1) + " steps");
  check(stream.travel_time(kGoal, kTick) == 0.0, "a stream at rest on its goal plans a travel");
  VectorXd past = kGoal;
  past(1) = 5.0;
  check(std::isfinite(stream.travel_time(past, kTick)), "a goal past the joint range plans no rest at the range");
  JointStream slow(yam_like(), kRestAfter);
  slow.reset(kStart, 0.0);
  check(std::isinf(slow.travel_time(kGoal, kTick, 0.5)), "a travel longer than most is not infinite");
}

// isZero lets a speed of 1e-15 rad/s pass as rest; a stream rests at exactly zero speed.
bool rests_on(const JointStream& stream, const VectorXd& goal) {
  return stream.sent() == goal && (stream.speeds().array() == 0.0).all();
}

void with_no_acceleration_cap_travel_time_is_the_run_at_the_speed_cap() {
  RateLimits limits = yam_like();
  limits.caps.max_accel = VectorXd::Constant(6, std::numeric_limits<double>::infinity());
  JointStream stream(limits, kRestAfter);
  stream.reset(kStart, 0.0);
  const double planned = stream.travel_time(kGoal, kTick);
  int steps = 0;
  while (!(stream.sent() == kGoal && stream.speeds().isZero()) && steps < 100) stream.step(kGoal, ++steps * kTick);
  // Joint 1 sets the line: 0.7 rad at 2 rad/s is 35 steps, and a last step holds the goal at zero speed.
  check(steps == 36, "the run takes " + std::to_string(steps) + " steps, not 36");
  check(std::abs(planned - 35 * kTick) <= 1e-9, "travel_time " + std::to_string(planned) + " s is not 35 steps");
}

// travel_time counts the time between two steps, also past max_dt and past rest_after.
void travel_time_counts_the_time_between_steps() {
  for (const double dt : {0.02, 0.05}) {
    JointStream stream(yam_like(), kRestAfter);
    stream.reset(kStart, 0.0);
    const double planned = stream.travel_time(kGoal, dt);
    int steps = 0;
    while (!rests_on(stream, kGoal)) stream.step(kGoal, ++steps * dt);
    check(std::abs(planned - (steps - 1) * dt) <= 1e-9, "travel_time " + std::to_string(planned) +
                                                            " s is not the run of " + std::to_string(steps - 1) +
                                                            " steps of " + std::to_string(dt) + " s");
  }
}

// A step that stops a joint on its way back to a goal is no rest: the joint goes on toward the goal.
void travel_time_goes_on_after_a_stop_on_the_way_back() {
  const VectorXd one = VectorXd::Ones(1);
  JointStream stream(RateLimits{{one, one, 0.125}, -10.0 * one, 10.0 * one}, 0.25);
  stream.reset(VectorXd::Zero(1), 0.0);
  stream.step(one, 0.125);
  const double planned = stream.travel_time(-one, 0.125);
  int steps = 0;
  while (!rests_on(stream, -one)) stream.step(-one, 0.125 * (1 + ++steps));
  check(steps > 2 && std::abs(planned - (steps - 1) * 0.125) <= 1e-9,
        "travel_time " + std::to_string(planned) + " s is not the run of " + std::to_string(steps - 1) + " steps");
}

// A reference loop: steps toward goal until a step, and a step from rest, keep the joints.
double reference_travel_time(const RateLimiter& limiter, VectorXd q, VectorXd dq, const VectorXd& goal, double dt) {
  const VectorXd rest = VectorXd::Zero(q.size());
  for (double t = 0.0; t <= 600.0; t += dt) {
    if (dt > kRestAfter) dq = rest;
    const RateStep s = limiter.step(q, dq, goal, dt);
    if (s.q == q && limiter.step(q, rest, goal, dt).q == q) return t;
    q = s.q;
    dq = s.dq;
  }
  return std::numeric_limits<double>::infinity();
}

// RateLimiter::travel_time and JointStream::travel_time give the time of the reference loop: from a moving state,
// with a dt on each side of rest_after, with a brake and with none, to a goal in range and to a goal in the goal band.
void travel_time_is_the_time_of_the_reference_loop() {
  RateLimits braked = yam_like();
  braked.caps.brake = shared_kinematics::RangeBrake{VectorXd::Constant(6, 6.0), VectorXd::Constant(6, 0.3)};
  VectorXd in_band = kGoal;
  in_band(2) = 0.001;
  for (const RateLimits& limits : {yam_like(), braked}) {
    const RateLimiter limiter(limits);
    for (const VectorXd& goal : {kGoal, in_band}) {
      JointStream stream(limits, kRestAfter);
      stream.reset(kStart, 0.0);
      for (int i = 1; i <= 15; ++i) stream.step(goal, i * kTick);
      check(stream.speeds().cwiseAbs().maxCoeff() > 0.5, "the stream does not move");
      for (const double dt : {kTick, 0.03, 0.05}) {
        const double reference = reference_travel_time(limiter, stream.sent(), stream.speeds(), goal, dt);
        const std::string at = " at dt " + std::to_string(dt);
        check(std::isfinite(reference) && stream.travel_time(goal, dt) == reference,
              "the stream travel_time is not the reference loop" + at);
        check(limiter.travel_time(stream.sent(), stream.speeds(), goal, dt, 600.0, dt > kRestAfter) == reference,
              "the limiter travel_time is not the reference loop" + at);
      }
      const double from_rest = limiter.travel_time(stream.sent(), stream.speeds(), goal, 0.05, 600.0, true);
      check(limiter.travel_time(stream.sent(), stream.speeds(), goal, 0.05, 600.0, false) != from_rest,
            "rest_each_step does not change the travel");
    }
    bool refused = false;
    try {
      limiter.travel_time(kStart, VectorXd::Zero(6), kGoal, 0.0, 600.0, false);
    } catch (const std::invalid_argument&) {
      refused = true;
    }
    check(refused, "a travel_time in steps of 0 s is taken");
  }
}

void set_limits_keeps_the_state_and_steps_with_the_new_limits() {
  JointStream stream(yam_like(), kRestAfter);
  stream.reset(kStart, 0.0);
  for (int i = 1; i <= 10; ++i) stream.step(kGoal, i * kTick);
  RateLimits capped = yam_like();
  capped.caps.max_accel = VectorXd::Constant(6, 3.0);
  const VectorXd q = stream.sent(), dq = stream.speeds();
  stream.set_limits(capped);
  check(stream.sent() == q && stream.speeds() == dq, "set_limits changes the state of the stream");
  check(stream.limiter().limits().caps.max_accel == capped.caps.max_accel, "set_limits does not keep the new limits");
  const RateStep want = RateLimiter(capped).step(q, dq, kGoal, 11 * kTick - 10 * kTick);
  check(stream.step(kGoal, 11 * kTick).q == want.q, "the step after set_limits does not keep the new limits");
}

// Goals that turn back and gaps past rest_after: each step is inside the bounds that step_bounds gives before it.
void step_bounds_hold_each_step_after_a_tick_or_a_hold() {
  JointStream stream(yam_like(), kRestAfter);
  stream.reset(kStart, 0.0);
  double now = 0.0;
  int on_a_bound = 0;
  for (int i = 1; i <= 300; ++i) {
    const VectorXd& goal = (i / 20) % 2 ? kStart : kGoal;
    now += i % 50 == 0 ? 0.06 : kTick;
    const shared_kinematics::StepBounds bounds = stream.step_bounds(now);
    const VectorXd q = stream.sent();
    const VectorXd turn = stream.step(goal, now).q - q;
    check(((turn - bounds.least).array() >= -1e-12).all() && ((bounds.most - turn).array() >= -1e-12).all(),
          "step " + std::to_string(i) + " leaves its bounds");
    on_a_bound += ((turn - bounds.least).cwiseAbs().minCoeff() <= 1e-12) ||
                  ((bounds.most - turn).cwiseAbs().minCoeff() <= 1e-12);
  }
  check(on_a_bound >= 20, "only " + std::to_string(on_a_bound) + " steps meet a bound: the caps do not bind");
}

void each_call_with_no_meaning_is_refused() {
  const auto refused = [](const std::function<void()>& f) {
    try {
      f();
    } catch (const std::logic_error&) {  // std::invalid_argument too
      return true;
    }
    return false;
  };
  check(refused([] { JointStream(yam_like(), 0.005); }), "rest_after under max_dt is taken");
  check(refused([] { JointStream(yam_like(), std::nan("")); }), "a NaN rest_after is taken");
  RateLimits slow_tick = yam_like();
  slow_tick.caps.max_dt = 0.1;
  check(refused([&] { JointStream(yam_like(), kRestAfter).set_limits(slow_tick); }), "max_dt over rest_after is taken");
  RateLimits five = yam_like();
  for (VectorXd* v : {&five.caps.max_speed, &five.caps.max_accel, &five.lower, &five.upper}) v->conservativeResize(5);
  check(refused([&] { JointStream(yam_like(), kRestAfter).set_limits(five); }), "limits of 5 joints are taken");
  JointStream stream(yam_like(), kRestAfter);
  check(refused([&] { stream.step(kGoal, 1.0); }), "a step before a reset is taken");
  check(refused([&] { stream.travel_time(kGoal, kTick); }), "a travel_time before a reset is taken");
  check(refused([&] { stream.step_bounds(1.0); }), "a step_bounds before a reset is taken");
  check(refused([&] { stream.reset(VectorXd::Zero(5), 0.0); }), "a reset to 5 joints is taken");
  check(refused([&] { stream.reset(kStart, 0.0, VectorXd::Zero(5)); }), "a reset at 5 speeds is taken");
  check(refused([&] { stream.reset(kStart, 0.0, VectorXd::Constant(6, std::nan(""))); }), "NaN speeds are taken");
  check(!stream.started(), "a refused reset starts the stream");
  stream.reset(kStart, 1.0);
  check(refused([&] { stream.commit(kStart); }), "a commit before a step is taken");
  check(refused([&] { stream.travel_time(kGoal, 0.0); }), "a travel_time in steps of 0 s is taken");
  check(refused([&] { stream.step(kGoal, 1.0); }), "a step at the time of the reset is taken");
  check(refused([&] { stream.step_bounds(1.0); }), "the step_bounds at the time of the reset are taken");
  check(refused([&] { stream.step(kGoal, std::nan("")); }), "a step at no time is taken");
  stream.step(kGoal, 1.01);
  check(refused([&] { stream.commit(VectorXd::Constant(6, std::nan(""))); }), "a commit of NaN joints is taken");
}

}  // namespace

int main() {
  const std::vector<std::pair<const char*, std::function<void()>>> tests = {
      {"each_step_is_the_limiter_step_from_the_joints_sent", each_step_is_the_limiter_step_from_the_joints_sent},
      {"a_gap_longer_than_rest_after_starts_from_rest", a_gap_longer_than_rest_after_starts_from_rest},
      {"a_reset_with_speeds_starts_the_next_step_from_them", a_reset_with_speeds_starts_the_next_step_from_them},
      {"a_reset_above_the_speed_cap_slows_to_the_cap_within_the_acceleration_cap",
       a_reset_above_the_speed_cap_slows_to_the_cap_within_the_acceleration_cap},
      {"commit_takes_the_joints_sent_and_their_speeds", commit_takes_the_joints_sent_and_their_speeds},
      {"travel_time_is_the_time_of_the_run", travel_time_is_the_time_of_the_run},
      {"with_no_acceleration_cap_travel_time_is_the_run_at_the_speed_cap",
       with_no_acceleration_cap_travel_time_is_the_run_at_the_speed_cap},
      {"travel_time_counts_the_time_between_steps", travel_time_counts_the_time_between_steps},
      {"travel_time_goes_on_after_a_stop_on_the_way_back", travel_time_goes_on_after_a_stop_on_the_way_back},
      {"travel_time_is_the_time_of_the_reference_loop", travel_time_is_the_time_of_the_reference_loop},
      {"set_limits_keeps_the_state_and_steps_with_the_new_limits",
       set_limits_keeps_the_state_and_steps_with_the_new_limits},
      {"step_bounds_hold_each_step_after_a_tick_or_a_hold", step_bounds_hold_each_step_after_a_tick_or_a_hold},
      {"each_call_with_no_meaning_is_refused", each_call_with_no_meaning_is_refused},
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
