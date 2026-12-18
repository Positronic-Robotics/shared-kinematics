// Writes tests/rate_cases.txt: RateLimiter steps from rest, in cruise, at a landing, at a joint limit, past a joint
// limit, after a goal change and after a late tick, each with the result of the C++ core.

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include "rate_cases.hpp"

namespace {

using Eigen::VectorXd;
using rate_cases::RateCase;
using shared_kinematics::RateLimiter;
using shared_kinematics::RateLimits;

constexpr double kInf = std::numeric_limits<double>::infinity();

RateLimits even_limits() {
  RateLimits limits;
  limits.caps.max_speed = VectorXd::Constant(6, M_PI);
  limits.caps.max_accel = VectorXd::Constant(6, 12.0);
  limits.lower = (VectorXd(6) << -2.6, 0.0, 0.0, -1.6, -1.6, -2.1).finished();
  limits.upper = (VectorXd(6) << 3.1, 3.6, 3.6, 1.6, 1.6, 2.1).finished();
  limits.caps.max_dt = 0.01;
  return limits;
}

RateLimits mixed_limits() {
  RateLimits limits;
  limits.caps.max_speed = (VectorXd(6) << 2.0, 1.5, 3.0, 0.5, 4.0, 2.5).finished();
  limits.caps.max_accel = (VectorXd(6) << 10.0, 5.0, 20.0, 2.0, 30.0, 8.0).finished();
  limits.lower = (VectorXd(6) << -kInf, -1.0, -2.0, -kInf, -0.5, -3.0).finished();
  limits.upper = (VectorXd(6) << kInf, 1.0, 2.0, kInf, 0.5, 3.0).finished();
  limits.caps.max_dt = 0.002;
  return limits;
}

struct Writer {
  std::ofstream out;
  int written = 0;

  void add(const std::string& label, const RateLimits& limits, const VectorXd& q, const VectorXd& dq,
           const VectorXd& goal, double dt) {
    const RateCase c{label, limits, q, dq, goal, dt, RateLimiter(limits).step(q, dq, goal, dt)};
    rate_cases::write_case(out, c);
    ++written;
  }

  // Runs from `q` at `dq` toward `goal` until a step does not move, and writes 8 steps spread over the run and the
  // last three steps.
  void add_run(const std::string& label, const RateLimits& limits, VectorXd q, VectorXd dq, const VectorXd& goal) {
    const RateLimiter limiter(limits);
    const double dt = limits.caps.max_dt;
    std::vector<RateCase> steps;
    for (int i = 0; i < 100000; ++i) {
      steps.push_back(RateCase{label, limits, q, dq, goal, dt, limiter.step(q, dq, goal, dt)});
      if (steps.back().result.q == q && steps.back().result.dq.isZero()) break;
      q = steps.back().result.q;
      dq = steps.back().result.dq;
    }
    const std::size_t every = std::max<std::size_t>(1, steps.size() / 8);
    for (std::size_t i = 0; i < steps.size(); ++i)
      if (i % every == 0 || i + 3 >= steps.size()) {
        steps[i].label = label + "-" + std::to_string(i);
        rate_cases::write_case(out, steps[i]);
        ++written;
      }
  }
};

VectorXd uniform_in(std::mt19937_64& rng, const RateLimits& limits, double span) {
  VectorXd x(limits.lower.size());
  for (int j = 0; j < x.size(); ++j) {
    const double lo = std::isfinite(limits.lower(j)) ? limits.lower(j) : -span;
    const double hi = std::isfinite(limits.upper(j)) ? limits.upper(j) : span;
    x(j) = std::uniform_real_distribution<double>(lo, hi)(rng);
  }
  return x;
}

VectorXd uniform_speeds(std::mt19937_64& rng, const RateLimits& limits) {
  VectorXd x(limits.caps.max_speed.size());
  for (int j = 0; j < x.size(); ++j)
    x(j) = std::uniform_real_distribution<double>(-limits.caps.max_speed(j), limits.caps.max_speed(j))(rng);
  return x;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::cerr << "usage: make_rate_cases <file>\n";
    return 2;
  }
  Writer writer{std::ofstream(argv[1]), 0};
  std::mt19937_64 rng(2526);
  for (const auto& [name, limits] : {std::pair{"even", even_limits()}, std::pair{"mixed", mixed_limits()}}) {
    const std::string set = name;
    const VectorXd rest = VectorXd::Zero(6);
    const VectorXd home = (limits.lower.cwiseMax(-1.0) + limits.upper.cwiseMin(1.0)) / 2;
    writer.add_run(set + "-from-rest", limits, home, rest, uniform_in(rng, limits, 3.0));
    writer.add_run(set + "-short-move", limits, home, rest, home + VectorXd::Constant(6, 1e-4));

    VectorXd past_upper = uniform_in(rng, limits, 3.0);
    past_upper(1) = limits.upper(1) + 0.4;
    writer.add_run(set + "-goal-past-a-limit", limits, home, rest, past_upper);

    for (int i = 0; i < 8; ++i) {
      const VectorXd q = uniform_in(rng, limits, 3.0);
      const VectorXd goal = uniform_in(rng, limits, 3.0);
      const VectorXd dq = uniform_speeds(rng, limits);
      writer.add(set + "-moving-" + std::to_string(i), limits, q, dq, goal, limits.caps.max_dt);
      writer.add(set + "-late-" + std::to_string(i), limits, q, dq, goal, 3.5 * limits.caps.max_dt);
      writer.add(set + "-early-" + std::to_string(i), limits, q, dq, goal, limits.caps.max_dt / 3);
    }

    VectorXd at_limit = home;
    at_limit(2) = limits.upper(2) - 0.01;
    VectorXd toward = VectorXd::Zero(6);
    toward(2) = limits.caps.max_speed(2);
    writer.add(set + "-fast-at-a-limit", limits, at_limit, toward, past_upper, limits.caps.max_dt);

    VectorXd outside = home;
    outside(4) = limits.lower(4) - 0.05;
    writer.add(set + "-past-a-limit-goal-further-out", limits, outside, rest, outside - VectorXd::Constant(6, 0.3),
               limits.caps.max_dt);
    writer.add(set + "-past-a-limit-goal-inside", limits, outside, rest, home, limits.caps.max_dt);
  }
  std::cout << writer.written << " cases\n";
  return 0;
}
