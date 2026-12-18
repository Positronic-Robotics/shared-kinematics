// Times Tracker::step on the FR3 of tests/fr3_fixture.hpp, with seven joints and with six, in the box of the fixture
// with the desk below the arm base. Times RateLimiter::step and step_into at 1 kHz on the FR3 joint range.

#include <algorithm>
#include <chrono>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include "fr3_fixture.hpp"
#include "shared_kinematics/shared_kinematics.hpp"

namespace {

using Eigen::Isometry3d;
using Eigen::VectorXd;
using shared_kinematics::Guard;
using shared_kinematics::JointTarget;
using shared_kinematics::PoseTarget;
using shared_kinematics::RangeBrake;
using shared_kinematics::RateLimiter;
using shared_kinematics::RateLimits;
using shared_kinematics::RateStep;
using shared_kinematics::Tracker;
using shared_kinematics::TrackParams;

constexpr double kDt = 0.01;

void report(const std::string& what, std::vector<double> us, int digits = 1) {
  std::sort(us.begin(), us.end());
  const auto at = [&](double p) { return us[static_cast<std::size_t>(p * (us.size() - 1))]; };
  std::cout << std::left << std::setw(56) << what << std::right << std::fixed << std::setprecision(digits) << " median "
            << std::setw(8) << at(0.5) << " us, p99 " << std::setw(8) << at(0.99) << " us, max " << std::setw(8)
            << us.back() << " us (" << us.size() << " ticks)\n";
}

// One stream of `ticks` ticks at 100 Hz; `step` runs tick i from the joints read, which follow the joints sent.
std::vector<double> time_stream(Tracker& k, const VectorXd& start, int ticks,
                                const std::function<void(Tracker&, int, const VectorXd&)>& step) {
  k.reset(start);
  VectorXd read = start;
  std::vector<double> us;
  for (int i = 0; i < ticks; ++i) {
    const auto t0 = std::chrono::steady_clock::now();
    step(k, i, read);
    us.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
    read += 0.5 * (*k.sent() - read);
  }
  return us;
}

void time_tracker(const std::string& arm, const shared_kinematics::ArmModel& model, const VectorXd& home) {
  std::vector<shared_kinematics::Plane> box = fr3::box();
  box[0] = fr3::side("desk", shared_kinematics::SideKind::kSurface, {0, 0, 1}, {0, 0, -0.08}, 0.01);
  const int n = model.chain.joint_count();
  TrackParams params;
  params.caps.max_speed = VectorXd::Constant(n, M_PI);
  params.caps.max_accel = VectorXd::Constant(n, 12.0);
  params.caps.max_dt = kDt;
  Tracker k(Guard(model, box), fr3::kFlange, Isometry3d::Identity(), params);
  TrackParams following = params;
  following.on_miss = shared_kinematics::OnMiss::kFollow;
  Tracker follow(Guard(model, box), fr3::kFlange, Isometry3d::Identity(), following);
  // The reach-return case: in reach for 2 s, 0.95 m out for 3 s, back in reach 0.8 rad of joint 1 away for 2 s.
  VectorXd back = home;
  back(0) += 0.8;
  const Isometry3d held = k.solver().tool_pose(home), returned = k.solver().tool_pose(back);
  Isometry3d far = held;
  far.translation().x() += 0.95;
  const auto reach_return = [&](Tracker& t, int i, const VectorXd& read) {
    t.step(PoseTarget{i < 200 ? held : i < 500 ? far : returned}, read, kDt);
  };
  report(arm + ", reach-return case, on_miss follow", time_stream(follow, home, 700, reach_return));
  report(arm + ", reach-return case, on_miss hold", time_stream(k, home, 700, reach_return));
  // A new random target every 0.1 s: a pose of joints about 0.5 rad away, moved up to 0.3 m, or joints 0.8 rad away.
  std::mt19937 rng(7);
  std::normal_distribution<double> g(0.0, 1.0);
  const auto noise = [&](double sigma) { return VectorXd(sigma * VectorXd::NullaryExpr(n, [&] { return g(rng); })); };
  std::vector<Isometry3d> poses;
  std::vector<VectorXd> joints;
  for (int i = 0; i < 300; ++i) {
    Isometry3d t = k.solver().tool_pose(home + noise(0.5));
    t.translation() += 0.3 * noise(1.0).head<3>() / std::sqrt(3.0);
    poses.push_back(t);
    joints.push_back(home + noise(0.8));
  }
  report(arm + ", random pose targets", time_stream(k, home, 3000, [&](Tracker& t, int i, const VectorXd& read) {
           t.step(PoseTarget{poses[i / 10]}, read, kDt);
         }));
  report(arm + ", random joint targets", time_stream(k, home, 3000, [&](Tracker& t, int i, const VectorXd& read) {
           t.step(JointTarget{joints[i / 10]}, read, kDt);
         }));
}

// A reference of a torque loop: steps of 1 ms with a range brake and no acceleration cap, toward goals that change
// each 0.5 s between the two sides of the joint range, past the goal band.
void time_rate_limiter() {
  const shared_kinematics::ArmModel model = fr3::model();
  RateLimits limits;
  limits.caps.max_speed = VectorXd::Constant(7, 1.0);
  limits.caps.max_accel = VectorXd::Constant(7, std::numeric_limits<double>::infinity());
  limits.caps.max_dt = 0.01;
  limits.caps.brake = RangeBrake{VectorXd::Constant(7, 2.0), VectorXd::Constant(7, 0.2)};
  limits.lower = model.chain.lower_limits();
  limits.upper = model.chain.upper_limits();
  const RateLimiter limiter(limits);
  const VectorXd rest = VectorXd::Zero(7);
  const std::vector<VectorXd> goals = {limits.lower, limits.upper};
  const auto run = [&](const std::function<void(const VectorXd&, const VectorXd&, VectorXd&)>& tick) {
    VectorXd q = fr3::low();
    std::vector<double> us;
    for (int i = 0; i < 20000; ++i) {
      const auto t0 = std::chrono::steady_clock::now();
      tick(q, goals[(i / 500) % 2], q);
      us.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
    }
    return us;
  };
  report("7 joints, RateLimiter::step at 1 kHz", run([&](const VectorXd& q, const VectorXd& goal, VectorXd& next) {
           next = limiter.step(q, rest, goal, 0.001).q;
         }),
         3);
  RateStep step(7);
  report("7 joints, RateLimiter::step_into at 1 kHz",
         run([&](const VectorXd& q, const VectorXd& goal, VectorXd& next) {
           limiter.step_into(q, rest, goal, 0.001, step);
           next = step.q;
         }),
         3);
}

}  // namespace

int main() {
  time_tracker("6 joints", fr3::six_joint_model(), fr3::six_of(fr3::low()));
  time_tracker("7 joints", fr3::model(), fr3::low());
  time_rate_limiter();
  return 0;
}
