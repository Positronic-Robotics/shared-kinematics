// Checks the openings that a guard call takes from a gripper report, in include/shared_kinematics/gripper_report.hpp.
// Needs only Eigen.

#include <cmath>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "shared_kinematics/gripper_report.hpp"

namespace {

using shared_kinematics::GripperReport;
using shared_kinematics::Opening;

struct Failure {
  std::string what;
};

void check(bool ok, const std::string& what) {
  if (!ok) throw Failure{what};
}

bool is(const Opening& o, double start, double end) { return o.start == start && o.end == end; }

constexpr double AT = 100.0;
constexpr double LAST_FRESH = AT + GripperReport::FRESH_S - 1e-6;

void a_fresh_report_gives_the_measured_opening_and_the_move_to_the_commanded_one() {
  const GripperReport report(0.8, 0.1, AT);
  for (const double now : {AT, LAST_FRESH}) {
    check(is(report.measured(now), 0.8, 0.8), "the measured opening is not 0.8");
    check(is(report.to_commanded(now), 0.8, 0.1), "the move is not 0.8 to 0.1");
  }
}

void no_report_and_an_old_report_give_every_opening() {
  const double old = AT + GripperReport::FRESH_S;
  const double unknown = std::numeric_limits<double>::quiet_NaN();
  for (const auto& [report, now] : {std::pair{GripperReport(), AT},
                                    {GripperReport(0.8, 0.1, AT), old},
                                    {GripperReport(0.8, 0.1, AT), unknown}}) {
    check(is(report.measured(now), 0.0, 1.0), "the measured opening is not every opening");
    check(is(report.to_commanded(now), 0.0, 1.0), "the move is not every opening");
  }
}

void an_opening_outside_0_to_1_and_a_time_that_is_not_finite_are_refused() {
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double inf = std::numeric_limits<double>::infinity();
  for (const std::vector<double>& bad : std::vector<std::vector<double>>{
           {-0.01, 0.5, AT}, {1.01, 0.5, AT}, {nan, 0.5, AT}, {0.5, 1.01, AT}, {0.5, nan, AT}, {0.5, 0.5, inf}}) {
    bool refused = false;
    try {
      GripperReport(bad[0], bad[1], bad[2]);
    } catch (const std::invalid_argument&) {
      refused = true;
    }
    check(refused, "a report takes " + std::to_string(bad[0]) + ", " + std::to_string(bad[1]) + ", " +
                       std::to_string(bad[2]));
  }
}

}  // namespace

int main() {
  const std::vector<std::pair<std::string, std::function<void()>>> tests = {
      {"a_fresh_report_gives_the_measured_opening_and_the_move_to_the_commanded_one",
       a_fresh_report_gives_the_measured_opening_and_the_move_to_the_commanded_one},
      {"no_report_and_an_old_report_give_every_opening", no_report_and_an_old_report_give_every_opening},
      {"an_opening_outside_0_to_1_and_a_time_that_is_not_finite_are_refused",
       an_opening_outside_0_to_1_and_a_time_that_is_not_finite_are_refused},
  };
  int failed = 0;
  for (const auto& [name, test] : tests) {
    try {
      test();
      std::cout << "PASS " << name << "\n";
    } catch (const Failure& f) {
      std::cout << "FAIL " << name << ": " << f.what << "\n";
      ++failed;
    }
  }
  return failed == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
