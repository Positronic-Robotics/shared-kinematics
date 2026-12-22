// Checks NearestStep of include/shared_kinematics/nearest_step.hpp against a search over every set of held rows.
// Needs only Eigen.

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <limits>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <Eigen/Core>
#include <Eigen/QR>

#include "heap_count.hpp"
#include "shared_kinematics/nearest_step.hpp"

namespace {

using Eigen::MatrixXd;
using Eigen::VectorXd;
using shared_kinematics::NearestStep;
using Hold = NearestStep::Hold;

struct Failure {
  std::string what;
};

void check(bool ok, const std::string& what) {
  if (!ok) throw Failure{what};
}

struct Case {
  MatrixXd metric, rows;  // a row of `rows` per constraint
  VectorXd wish, need;
};

Case random_case(std::mt19937& rng, int joints, int count, bool past_need) {
  std::normal_distribution<double> n(0.0, 1.0);
  const auto draw = [&] { return n(rng); };
  const MatrixXd root = MatrixXd::NullaryExpr(joints, joints, draw);
  Case c;
  c.metric = root * root.transpose() + 0.01 * MatrixXd::Identity(joints, joints);
  c.rows = MatrixXd::NullaryExpr(count, joints, draw);
  c.wish = VectorXd::NullaryExpr(joints, draw);
  // A need of 0 or less keeps the zero step a solution.
  c.need = VectorXd::NullaryExpr(count, [&] { return past_need ? 0.3 * n(rng) : -std::abs(0.5 * n(rng)); });
  return c;
}

double cost(const Case& c, const VectorXd& x) { return (x - c.wish).dot(c.metric * (x - c.wish)); }

// The least cost over each set of rows held with equality; none when no such step keeps every row.
std::optional<double> least_cost(const Case& c) {
  std::optional<double> least;
  const MatrixXd inverse = c.metric.inverse();
  for (int set = 0; set < 1 << c.rows.rows(); ++set) {
    std::vector<int> held;
    for (int r = 0; r < c.rows.rows(); ++r)
      if (set & (1 << r)) held.push_back(r);
    VectorXd x = c.wish;
    if (!held.empty()) {
      const MatrixXd g = c.rows(held, Eigen::all);
      x += inverse * g.transpose() *
           (g * inverse * g.transpose()).completeOrthogonalDecomposition().solve(c.need(held) - g * c.wish);
    }
    if ((c.rows * x - c.need).minCoeff() < -1e-9) continue;
    if (!least || cost(c, x) < *least) least = cost(c, x);
  }
  return least;
}

// Holds the row that the step breaks most until it breaks none, as a caller does. None when a row cannot be held.
std::optional<VectorXd> solve(const Case& c, NearestStep& nearest) {
  nearest.start(c.metric, c.wish);
  for (int hold = 0; hold < 200; ++hold) {
    const VectorXd x = nearest.step();
    Eigen::Index worst = 0;
    if (!((c.need - c.rows * x).maxCoeff(&worst) > 1e-10)) return x;
    if (nearest.hold(c.rows.row(worst).transpose(), c.need(worst)) == Hold::kNoStep) return std::nullopt;
  }
  throw Failure{"200 holds do not settle"};
}

void the_step_is_the_nearest_that_keeps_every_row() {
  std::mt19937 rng(1);
  NearestStep nearest;
  for (int trial = 0; trial < 3000; ++trial) {
    const Case c = random_case(rng, 2 + trial % 7, 1 + trial % 6, false);
    const std::optional<VectorXd> x = solve(c, nearest);
    check(x.has_value(), "no step for rows that the zero step keeps");
    const double least = least_cost(c).value();
    check(cost(c, *x) < least + 1e-7 * (1.0 + least),
          "trial " + std::to_string(trial) + " costs " + std::to_string(cost(c, *x)) + ", not " +
              std::to_string(least));
  }
}

void rows_that_no_step_keeps_are_refused() {
  std::mt19937 rng(2);
  NearestStep nearest;
  int refused = 0;
  for (int trial = 0; trial < 1000; ++trial) {
    const Case c = random_case(rng, 2, 4, true);
    const std::optional<double> least = least_cost(c);
    const std::optional<VectorXd> x = solve(c, nearest);
    check(x.has_value() == least.has_value(), "trial " + std::to_string(trial) + ": the search does not agree");
    if (x) check(cost(c, *x) < *least + 1e-7 * (1.0 + *least), "trial " + std::to_string(trial) + " is not nearest");
    refused += !x;
  }
  check(refused > 50, "only " + std::to_string(refused) + " trials have no step");
}

// The zero step keeps two rows that are nearly opposite. The solve finds the nearest step, or refuses when they are so
// near to opposite that rounding would spoil it.
void nearly_opposite_rows_give_the_nearest_step_or_none() {
  std::mt19937 rng(4);
  NearestStep nearest;
  for (const double off : {1e-3, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9, 1e-10}) {
    int refused = 0;
    for (int trial = 0; trial < 500; ++trial) {
      Case c = random_case(rng, 7, 3, false);
      c.rows.rowwise().normalize();
      c.rows.row(1) = -c.rows.row(0) + off * c.rows.row(1);
      c.need.setZero();
      const std::optional<VectorXd> x = solve(c, nearest);
      refused += !x;
      if (x) check(cost(c, *x) <= cost(c, VectorXd::Zero(7)) + 1e-7, "the zero step is nearer than the step found");
    }
    check(off < 1e-5 || refused == 0, std::to_string(refused) + " solves refused at " + std::to_string(off) + " rad");
  }
}

void two_copies_of_a_row_hold_as_the_tighter_one() {
  NearestStep nearest;
  nearest.start(MatrixXd::Identity(3, 3), Eigen::Vector3d(1, 0, -2));
  const VectorXd up = Eigen::Vector3d(0, 0, 1);
  for (const double need : {-1.0, -0.5, -1.5})
    check(nearest.hold(up, need) == Hold::kKept, "a copy of a row is refused");
  check((nearest.step() - Eigen::Vector3d(1, 0, -0.5)).norm() < 1e-12, "the step does not keep the tighter copy");
}

void a_solve_takes_no_heap_memory() {
  std::mt19937 rng(3);
  std::vector<Case> cases;
  std::vector<NearestStep::Matrix> metrics;
  for (int i = 0; i < 200; ++i) {
    cases.push_back(random_case(rng, 7, 5, false));
    metrics.push_back(cases.back().metric);
  }
  NearestStep nearest;
  VectorXd row(7);
  double sum = 0.0;
  const long before = heap_allocations;
  for (std::size_t i = 0; i < cases.size(); ++i) {
    nearest.start(metrics[i], cases[i].wish);
    for (int r = 0; r < 5; ++r) {
      row = cases[i].rows.row(r);
      nearest.hold(row, cases[i].need(r));
    }
    sum += nearest.step().sum();
  }
  const long made = heap_allocations - before;
  check(std::isfinite(sum), "a step is not finite");
  check(made == 0, "200 solves make " + std::to_string(made) + " heap allocations");
}

void a_start_with_no_meaning_is_refused() {
  const auto refused = [](const std::function<void()>& call) {
    try {
      call();
    } catch (const std::invalid_argument&) {
      return true;
    }
    return false;
  };
  NearestStep nearest;
  const NearestStep::Matrix two = NearestStep::Matrix::Identity(2, 2);
  check(refused([&] { nearest.start(two, VectorXd::Zero(9)); }), "a step of 9 joints is taken");
  check(refused([&] { nearest.start(two, VectorXd::Zero(3)); }), "a metric of another size is taken");
  check(refused([&] { nearest.start(-two, VectorXd::Zero(2)); }), "a metric below 0 is taken");
}

}  // namespace

int main() {
  const std::vector<std::pair<const char*, std::function<void()>>> tests = {
      {"the_step_is_the_nearest_that_keeps_every_row", the_step_is_the_nearest_that_keeps_every_row},
      {"rows_that_no_step_keeps_are_refused", rows_that_no_step_keeps_are_refused},
      {"nearly_opposite_rows_give_the_nearest_step_or_none", nearly_opposite_rows_give_the_nearest_step_or_none},
      {"two_copies_of_a_row_hold_as_the_tighter_one", two_copies_of_a_row_hold_as_the_tighter_one},
      {"a_solve_takes_no_heap_memory", a_solve_takes_no_heap_memory},
      {"a_start_with_no_meaning_is_refused", a_start_with_no_meaning_is_refused},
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
