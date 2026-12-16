// Checks ObstacleCheck in include/shared_kinematics/obstacle_check.hpp on a small arm over a table and a wall.

#include <cmath>
#include <cstdio>
#include <functional>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "shared_kinematics/obstacle_check.hpp"

namespace {

using Eigen::Vector3d;
using Eigen::VectorXd;
namespace sk = shared_kinematics;

constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr double kRate = 0.02;  // the approach rate times the time of one step

struct Failure {
  std::string what;
};

void check(bool ok, const std::string& what) {
  if (!ok) throw Failure{what};
}

Eigen::Isometry3d at(double x, double y, double z) {
  Eigen::Isometry3d t = Eigen::Isometry3d::Identity();
  t.translation() = Vector3d(x, y, z);
  return t;
}

// A base that turns about z, a shoulder and an elbow that turn about y, and a fixed hand.
sk::Chain arm() {
  return sk::Chain({
      {"base", -1, Eigen::Isometry3d::Identity(), -1},
      {"turn", 0, at(0, 0, 0.1), 0, Vector3d::UnitZ()},
      {"shoulder", 1, at(0, 0, 0.1), 1, Vector3d::UnitY()},
      {"elbow", 2, at(0.3, 0, 0), 2, Vector3d::UnitY()},
      {"hand", 3, at(0.25, 0, 0) * Eigen::AngleAxisd(0.3, Vector3d::UnitX()), -1},
  });
}

// Points along each moving link, with the cover of half of their spacing.
std::vector<sk::LinkPoints> points() {
  std::vector<sk::LinkPoints> out;
  for (const auto& [link, length, clearance] :
       {std::tuple{2, 0.3, 0.01}, std::tuple{3, 0.25, 0.01}, std::tuple{4, 0.08, -0.002}}) {
    const int n = 12;
    sk::LinkPoints lp{link, Eigen::Matrix3Xd(3, n), VectorXd::Constant(n, 0.5 * length / (n - 1)), clearance};
    for (int i = 0; i < n; ++i) lp.points.col(i) = Vector3d(length * i / (n - 1), 0.02 * std::sin(i), 0.01);
    out.push_back(lp);
  }
  return out;
}

std::vector<sk::Obstacle> table_and_wall() {
  return {{Vector3d(-1, -1, -0.5), Vector3d(1, 1, 0.0)}, {Vector3d(0.66, -1, -0.5), Vector3d(0.8, 1, 1.0)}};
}

sk::ObstacleCheck make_check(std::vector<sk::Obstacle> obstacles = table_and_wall()) {
  return sk::ObstacleCheck(arm(), points(), std::move(obstacles), at(0.05, 0.0, 0.02));
}

// The joints near the table and the wall, and a step of each joint up to `size`.
std::vector<std::pair<VectorXd, VectorXd>> cases(int count, double size, unsigned seed) {
  std::mt19937_64 rng(seed);
  std::uniform_real_distribution<double> turn(-0.6, 0.6), shoulder(-0.5, 0.3), elbow(-0.3, 0.9), step(-size, size);
  std::vector<std::pair<VectorXd, VectorXd>> out;
  for (int i = 0; i < count; ++i) {
    VectorXd q(3), dq(3);
    q << turn(rng), shoulder(rng), elbow(rng);
    dq << step(rng), step(rng), step(rng);
    out.emplace_back(q, dq);
  }
  return out;
}

// The least gap of each point to each obstacle at joints q, from the frames of Chain.
double brute_least_gap(const sk::ObstacleCheck& c, const VectorXd& q) {
  const sk::Frames f = c.chain().frames(q);
  double least = kInf;
  for (const sk::LinkPoints& lp : c.links())
    for (int i = 0; i < lp.points.cols(); ++i) {
      const Vector3d w = c.base_pose() * (f[lp.link] * Vector3d(lp.points.col(i)));
      for (const sk::Obstacle& o : c.obstacles())
        least = std::min(least, sk::box_distance(w.data(), o.lower.data(), o.upper.data(), nullptr) - lp.cover(i) -
                                    lp.clearance);
    }
  return least;
}

void the_least_gap_is_the_least_of_every_point() {
  sk::ObstacleCheck c = make_check();
  for (const auto& [q, dq] : cases(200, 0.0, 1)) {
    const double least = c.least_gap(q), brute = brute_least_gap(c, q);
    check(std::abs(least - brute) <= 1e-12, "least_gap is " + std::to_string(least) + ", not " + std::to_string(brute));
  }
}

void each_sphere_limit_is_below_each_point_of_its_link() {
  sk::ObstacleCheck c = make_check();
  for (const auto& [q, dq] : cases(200, 0.05, 2)) {
    const VectorXd measured = q + VectorXd::Constant(3, 0.01);
    const auto [least, least_moves] = c.sphere_limits(q, measured, dq);
    const auto [gaps, moves] = c.point_gaps(q, measured, dq);
    int first = 0;
    for (std::size_t b = 0; b < c.links().size(); ++b) {
      const int n = static_cast<int>(c.links()[b].points.cols());
      for (int k = 0; k < static_cast<int>(c.obstacles().size()); ++k)
        for (int p = 0; p < 2; ++p) {
          check(least(b, k) <= gaps[p].block(first, k, n, 1).minCoeff() + 1e-12,
                "the sphere gap of link " + std::to_string(b) + " is above a point gap");
          check(least_moves(b, k) <= moves[p].block(first, k, n, 1).minCoeff() + 1e-12,
                "the sphere approach of link " + std::to_string(b) + " is above a point approach");
        }
      first += n;
    }
  }
}

void a_step_far_from_each_obstacle_is_kept_bit_for_bit() {
  sk::ObstacleCheck c = make_check({{Vector3d(-1, -1, -0.9), Vector3d(1, 1, -0.8)}});
  for (const auto& [q, dq] : cases(100, 0.02, 3)) {
    const VectorXd out = c.clear_step(q, q, dq, kRate, VectorXd::Constant(3, -kInf), VectorXd::Constant(3, kInf), true);
    check(out == dq, "a step far from each obstacle changes");
  }
}

// To first order, no point comes nearer than kRate times its gap; the joints reached hold no point deeper.
void each_step_keeps_the_approach_rate_and_enters_no_clearance() {
  sk::ObstacleCheck c = make_check();
  int cut = 0, kept = 0;
  for (const auto& [q, dq] : cases(400, 0.08, 4)) {
    const VectorXd measured = q + VectorXd::Constant(3, 0.005);
    const VectorXd out =
        c.clear_step(q, measured, dq, kRate, VectorXd::Constant(3, -kInf), VectorXd::Constant(3, kInf), true);
    check(out.cwiseAbs().maxCoeff() <= dq.cwiseAbs().maxCoeff() + 1e-15, "a joint turns farther than the step");
    (out == dq ? kept : cut) += 1;
    const auto [gaps, moves] = c.point_gaps(q, measured, out);
    const auto [after, unused] = c.point_gaps(q + out, measured + out, VectorXd::Zero(3));
    for (int p = 0; p < 2; ++p)
      for (int i = 0; i < gaps[p].rows(); ++i)
        for (int k = 0; k < gaps[p].cols(); ++k) {
          check(moves[p](i, k) >= -kRate * std::max(gaps[p](i, k), 0.0) - 1e-12, "a point comes too near");
          check(after[p](i, k) >= std::min(gaps[p](i, k), 0.0) - 1e-9, "a point goes deeper into its clearance");
        }
  }
  check(cut >= 40 && kept >= 40, "the cases cut " + std::to_string(cut) + " steps and keep " + std::to_string(kept));
}

void each_step_is_in_its_range() {
  sk::ObstacleCheck c = make_check();
  for (const auto& [q, dq] : cases(200, 0.08, 5)) {
    const VectorXd low = dq.cwiseMin(0.0), high = dq.cwiseMax(0.0);
    const VectorXd out = c.clear_step(q, q, dq, kRate, low, high, false);
    check((out.array() >= low.array()).all() && (out.array() <= high.array()).all(), "a step leaves its range");
  }
}

// The least first-order move of a point toward an obstacle less `rate` times its gap, at joints q and step x.
double least_slack(sk::ObstacleCheck& c, const VectorXd& q, const VectorXd& x, double rate) {
  const auto [gaps, moves] = c.point_gaps(q, q, x);
  double least = kInf;
  for (int p = 0; p < 2; ++p) least = std::min(least, (moves[p] + rate * gaps[p].cwiseMax(0.0)).minCoeff());
  return least;
}

// Where no step in the range keeps the approach rate, the slowest step stays if it keeps the gap law: to first order,
// no point moves toward an obstacle farther than its gap. Where the slowest step breaks the gap law, the step leaves
// the range toward rest and keeps the approach rate.
void the_approach_rate_yields_to_the_step_range_and_the_gap_law_does_not() {
  sk::ObstacleCheck c = make_check({table_and_wall()[0]});
  VectorXd q(3), step(3), low(3), high(3);
  q << 0.0, 0.3, 0.0;  // the arm is 36 mm clear of the table; the gap law lets the shoulder turn 0.059 rad
  step << 0.0, 0.03, 0.0;
  low << 0.0, 0.02, 0.0;
  high << 0.0, 0.04, 0.0;
  const VectorXd slowest = c.clear_step(q, q, step, kRate, low, high, false);
  check(slowest == low, "the slowest step in the range does not stay");
  check(least_slack(c, q, slowest, kRate) < 0, "the slowest step keeps the approach rate");
  check(least_slack(c, q, slowest, 1.0) >= 0, "the slowest step breaks the gap law");
  check(c.least_gap(q + slowest) > 0, "the slowest step enters the clearance");
  step(1) = 0.08;
  low(1) = 0.07;
  high(1) = 0.09;
  const VectorXd out = c.clear_step(q, q, step, kRate, low, high, false);
  check(out(1) > 0 && out(1) < low(1), "a step that breaks the gap law stays in its range");
  check(least_slack(c, q, out, kRate) >= -1e-12, "a step toward rest breaks the approach rate");
}

void a_point_inside_an_obstacle_can_move_out() {
  sk::ObstacleCheck c = make_check();
  VectorXd q(3), up(3), down(3);
  q << 1.2, 0.5, -0.25;  // the hand is 3.6 mm into its clearance over the table, far from the wall
  check(c.least_gap(q) < 0, "the case does not start in the table");
  up << 0.0, -0.02, 0.0;
  down << 0.0, 0.02, 0.0;
  const VectorXd range = VectorXd::Constant(3, kInf);
  check(c.clear_step(q, q, up, kRate, -range, range, true) == up, "a step out of the table is cut");
  const VectorXd deeper = c.clear_step(q, q, down, kRate, -range, range, true);
  check(c.least_gap(q + deeper) >= c.least_gap(q) - 1e-9, "a step goes deeper into the table");
}

void a_chain_with_no_joints_keeps_its_empty_step() {
  const sk::Chain fixed({{"base", -1, Eigen::Isometry3d::Identity(), -1}, {"hand", 0, at(0, 0, 0), -1}});
  sk::ObstacleCheck c(fixed, {{1, Eigen::Matrix3Xd(Vector3d(0, 0, -0.1)), VectorXd::Constant(1, 0.01), 0.01}},
                      table_and_wall());
  const VectorXd none(0);
  check(c.least_gap(none) < 0, "the hand does not start in the table");
  check(c.clear_step(none, none, none, kRate, none, none, true).size() == 0, "the step of no joints is not empty");
}

void a_check_with_no_point_or_no_obstacle_keeps_each_step() {
  VectorXd q(3), dq(3);
  q << 1.2, 0.5, -0.25;  // the hand is in its clearance over the table
  dq << 0.0, 0.02, 0.0;
  const VectorXd range = VectorXd::Constant(3, kInf);
  sk::ObstacleCheck no_point(arm(), {}, table_and_wall());
  check(no_point.clear_step(q, q, dq, kRate, -range, range, true) == dq, "a check with no point cuts a step");
  check(std::isinf(no_point.least_gap(q)), "a check with no point gives a gap");
  sk::ObstacleCheck no_obstacle(arm(), points(), {});
  check(no_obstacle.clear_step(q, q, dq, kRate, -range, range, true) == dq, "a check with no obstacle cuts a step");
  check(std::isinf(no_obstacle.least_gap(q)), "a check with no obstacle gives a gap");
}

void each_input_with_no_meaning_is_refused() {
  const auto refuses = [](const std::function<void()>& f, const std::string& what) {
    try {
      f();
    } catch (const std::invalid_argument&) {
      return;
    }
    throw Failure{"no refusal of " + what};
  };
  sk::ObstacleCheck c = make_check();
  const VectorXd q = VectorXd::Zero(3), range = VectorXd::Ones(3);
  refuses([&] { c.clear_step(q, q, VectorXd::Zero(2), kRate, -range, range, true); }, "a step of 2 joints");
  refuses([&] { c.clear_step(q, q, q, -1.0, -range, range, true); }, "a negative rate");
  refuses([&] { c.clear_step(q, q, q, kRate, range, -range, true); }, "a range with low above high");
  refuses([&] { c.least_gap(VectorXd::Constant(3, NAN)); }, "joints that are not finite");
  refuses([&] { make_check({{Vector3d(0, 0, 0), Vector3d(1, 0, 1)}}); }, "a flat box");
  refuses([&] { sk::ObstacleCheck(arm(), {{9, Eigen::Matrix3Xd::Zero(3, 1), VectorXd::Zero(1), 0.0}}, {}); },
          "a link out of the chain");
  refuses([&] { sk::ObstacleCheck(arm(), {{2, Eigen::Matrix3Xd::Zero(3, 1), VectorXd::Constant(1, -1), 0.0}}, {}); },
          "a negative cover");
  refuses([&] { sk::ObstacleCheck(arm(), points(), {}, Eigen::Isometry3d::Identity(), {1e-9, 0.2}); },
          "a reach below the farthest point");
}

// Prints the step and the least gap of each case in hex, so that two builds can be compared bit for bit.
void print_steps() {
  sk::ObstacleCheck c = make_check();
  for (const auto& [q, dq] : cases(2000, 0.08, 9)) {
    const VectorXd range = VectorXd::Constant(3, kInf);
    const VectorXd out = c.clear_step(q, q + VectorXd::Constant(3, 0.005), dq, kRate, -range, range, true);
    std::printf("%a %a %a %a\n", out(0), out(1), out(2), c.least_gap(q));
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (argc == 2 && std::string(argv[1]) == "--steps") {
    print_steps();
    return 0;
  }
  const std::vector<std::pair<const char*, std::function<void()>>> tests = {
      {"the_least_gap_is_the_least_of_every_point", the_least_gap_is_the_least_of_every_point},
      {"each_sphere_limit_is_below_each_point_of_its_link", each_sphere_limit_is_below_each_point_of_its_link},
      {"a_step_far_from_each_obstacle_is_kept_bit_for_bit", a_step_far_from_each_obstacle_is_kept_bit_for_bit},
      {"each_step_keeps_the_approach_rate_and_enters_no_clearance",
       each_step_keeps_the_approach_rate_and_enters_no_clearance},
      {"each_step_is_in_its_range", each_step_is_in_its_range},
      {"the_approach_rate_yields_to_the_step_range_and_the_gap_law_does_not",
       the_approach_rate_yields_to_the_step_range_and_the_gap_law_does_not},
      {"a_point_inside_an_obstacle_can_move_out", a_point_inside_an_obstacle_can_move_out},
      {"a_chain_with_no_joints_keeps_its_empty_step", a_chain_with_no_joints_keeps_its_empty_step},
      {"a_check_with_no_point_or_no_obstacle_keeps_each_step", a_check_with_no_point_or_no_obstacle_keeps_each_step},
      {"each_input_with_no_meaning_is_refused", each_input_with_no_meaning_is_refused},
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
  return failed == 0 ? 0 : 1;
}
