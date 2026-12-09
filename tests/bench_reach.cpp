// Times ReachSolver::solve on the FR3 of tests/fr3_fixture.hpp, with seven joints and with six, in the box of the
// fixture.

#include <algorithm>
#include <chrono>
#include <functional>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "fr3_fixture.hpp"
#include "shared_kinematics/shared_kinematics.hpp"

namespace {

using Eigen::Isometry3d;
using Eigen::Vector3d;
using Eigen::VectorXd;
using shared_kinematics::Guard;
using shared_kinematics::ReachParams;
using shared_kinematics::ReachSolver;

void report(const std::string& what, std::vector<double> us) {
  std::sort(us.begin(), us.end());
  const auto at = [&](double p) { return us[static_cast<std::size_t>(p * (us.size() - 1))]; };
  std::cout << std::left << std::setw(62) << what << std::right << std::fixed << std::setprecision(1)
            << " median " << std::setw(8) << at(0.5) << " us, p99 " << std::setw(8) << at(0.99) << " us, max "
            << std::setw(8) << us.back() << " us (" << us.size() << " calls)\n";
}

std::vector<double> time_each(int n, const std::function<void(int)>& call) {
  std::vector<double> us;
  for (int i = 0; i < n; ++i) {
    const auto t0 = std::chrono::steady_clock::now();
    call(i);
    us.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
  }
  return us;
}

struct Load {
  std::vector<VectorXd> q_ref;
  std::vector<Isometry3d> target;
};

// From joints around `home`: a target one 100 Hz teleoperation tick away, a target of joints about 1 rad away, and a
// target 0.5 to 1 m out of reach.
std::vector<std::pair<std::string, Load>> loads(const ReachSolver& solver, const VectorXd& home, int calls) {
  std::mt19937 rng(7);
  std::normal_distribution<double> n(0.0, 1.0);
  std::uniform_real_distribution<double> u(0.0, 1.0);
  const auto noise = [&](double sigma) {
    return VectorXd(sigma * VectorXd::NullaryExpr(home.size(), [&] { return n(rng); }));
  };
  Load tick, far, out;
  for (int i = 0; i < calls; ++i) {
    const VectorXd q = home + noise(0.3);
    tick.q_ref.push_back(q);
    tick.target.push_back(solver.tool_pose(q + noise(0.005)));
    far.q_ref.push_back(q);
    far.target.push_back(solver.tool_pose(q + noise(0.8)));
    Isometry3d t = solver.tool_pose(q);
    t.translation() += (0.5 + 0.5 * u(rng)) * Vector3d(n(rng), n(rng), n(rng)).normalized();
    out.q_ref.push_back(q);
    out.target.push_back(t);
  }
  return {{"tick target", tick}, {"joints 1 rad away", far}, {"0.5-1 m out of reach", out}};
}

void time_solver(const std::string& arm, const shared_kinematics::ArmModel& model, const VectorXd& home, int calls) {
  for (int iterations : {60, 8}) {
    ReachParams params;
    params.max_iterations = iterations;
    const ReachSolver solver(Guard(model, fr3::box()), fr3::kFlange, Isometry3d::Identity(), params);
    for (const auto& [what, load] : loads(solver, home, calls)) {
      const Load& cases = load;
      report(arm + ", " + std::to_string(iterations) + " steps, " + what,
             time_each(calls, [&](int i) { solver.solve(cases.target[i], cases.q_ref[i]); }));
    }
  }
}

}  // namespace

int main() {
  time_solver("6 joints", fr3::six_joint_model(), fr3::six_of(fr3::low()), 2000);
  time_solver("7 joints", fr3::model(), fr3::low(), 2000);
  return 0;
}
