// Checks the guard in include/shared_kinematics on the FR3 model of tests/fr3_fixture.hpp. Needs only Eigen.
// SK_PARITY_TRIPLES names an optional file of recorded walks of positronic-franka#32 (README, "Parity").

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "fr3_fixture.hpp"
#include "heap_count.hpp"
#include "reference/positronic_franka_32.hpp"
#include "shared_kinematics/shared_kinematics.hpp"

namespace {

using Eigen::Vector3d;
using Eigen::VectorXd;
using shared_kinematics::ClipResult;
using shared_kinematics::Guard;
using shared_kinematics::GuardParams;
using shared_kinematics::OtherBody;
using shared_kinematics::Plane;
using shared_kinematics::SideKind;

struct Failure {
  std::string what;
};

struct Skip {};

void check(bool ok, const std::string& what) {
  if (!ok) throw Failure{what};
}

std::string str(double x) {
  std::ostringstream out;
  out << x;
  return out.str();
}

positronic_franka::Vector7d v7(const VectorXd& q) { return q; }

const Guard& bare_guard() {
  static const Guard guard(fr3::model());
  return guard;
}

GuardParams joint_margin(double margin) {
  GuardParams p;
  p.joint_limit_margin = margin;
  return p;
}

// The rig-frame pad point at q.
Vector3d pad_at(const Guard& guard, const VectorXd& q) {
  return guard.model().base_pose * (guard.model().chain.frames(q)[fr3::kFlange] * fr3::kPadPoint);
}

// The least distance past its floor of any bounded part at q, over the planes of the guard.
double least_to_floor(const Guard& guard, const VectorXd& q, const std::string& side = "") {
  double least = std::numeric_limits<double>::infinity();
  for (const auto& row : guard.distances(q).planes)
    if (side.empty() || row.side == side) least = std::min(least, row.distance - row.floor);
  return least;
}

// The least, over the plane checks and the points of the move, of the distance to the floor of the clip: the
// floor of the box, or the distance at `from` when that is less.
double least_to_floor_on_the_move(const Guard& guard, const VectorXd& from, const VectorXd& to) {
  const auto at_from = guard.distances(from).planes;
  double least = std::numeric_limits<double>::infinity();
  for (int i = 0; i <= 2000; ++i) {
    const auto rows = guard.distances(from + i / 2000.0 * (to - from)).planes;
    for (std::size_t k = 0; k < rows.size(); ++k)
      least = std::min(least, rows[k].distance - std::min(rows[k].floor, at_from[k].distance));
  }
  return least;
}

// Joints that move the pad by `dx` in the base frame to first order, from q, plus `extra`.
VectorXd move_pad(const Guard& guard, const VectorXd& q, const Vector3d& dx, const VectorXd& extra) {
  const auto f = guard.model().chain.frames(q);
  const Vector3d p = f[fr3::kFlange] * fr3::kPadPoint;
  Eigen::Matrix<double, 3, 7> J;
  for (int j = 0; j < 7; ++j) {
    VectorXd e = VectorXd::Zero(7);
    e(j) = 1.0;
    J.col(j) = guard.model().chain.point_velocity(f, fr3::kFlange, p, e);
  }
  return q + J.transpose() * (J * J.transpose()).ldlt().solve(dx) + extra;
}

Plane plane(const std::string& name, const Vector3d& n, const Vector3d& through, double pad_allowance = 0.0,
            double margin = 0.005, SideKind kind = SideKind::kSurface) {
  return {name, kind, n.normalized(), -n.normalized().dot(through), pad_allowance, -margin};
}

// ---- Kinematics ------------------------------------------------------------------------------------------

void the_chain_frames_match_the_fr3_dh_frames_within_0_5_mm() {
  std::mt19937 rng(1);
  double worst_mm = 0.0, worst_rad = 0.0;
  for (int trial = 0; trial < 1000; ++trial) {
    const VectorXd q = fr3::random_q(rng);
    const auto dh = positronic_franka::fr3_link_frames(v7(q));
    const auto ours = fr3::chain().frames(q);
    for (int k = 0; k < 9; ++k) {
      worst_mm = std::max(worst_mm, (dh[k].translation() - ours[k + 1].translation()).norm() * 1e3);
      worst_rad = std::max(worst_rad, Eigen::AngleAxisd(dh[k].linear().transpose() * ours[k + 1].linear()).angle());
    }
  }
  std::cout << "  FK miss against the DH frames: " << worst_mm << " mm, " << worst_rad << " rad\n";
  check(worst_mm < 0.5 && worst_rad < 1e-6, "the chain misses the DH frames");
}

void the_point_velocity_and_jacobian_are_the_derivative_of_the_point_position() {
  std::mt19937 rng(2);
  const auto chain = fr3::chain();
  for (int trial = 0; trial < 50; ++trial) {
    const VectorXd q = fr3::random_q(rng);
    const auto f = chain.frames(q);
    const Vector3d local(0.01, -0.02, 0.15);
    const Vector3d p = f[fr3::kFlange] * local;
    Eigen::Matrix<double, 6, Eigen::Dynamic> jacobian;
    chain.point_jacobian(f, fr3::kFlange, p, jacobian);
    for (int j = 0; j < 7; ++j) {
      VectorXd e = VectorXd::Zero(7);
      e(j) = 1.0;
      const double h = 1e-6;
      const Vector3d numeric =
          (chain.frames(q + h * e)[fr3::kFlange] * local - chain.frames(q - h * e)[fr3::kFlange] * local) / (2 * h);
      check((chain.point_velocity(f, fr3::kFlange, p, e) - numeric).norm() < 1e-7, "the point velocity is wrong");
      check((jacobian.col(j).head<3>() - numeric).norm() < 1e-7, "the point Jacobian is wrong");
      const Eigen::AngleAxisd turn(chain.frames(q + h * e)[fr3::kFlange].linear() *
                                   chain.frames(q - h * e)[fr3::kFlange].linear().transpose());
      check((jacobian.col(j).tail<3>() - turn.axis() * turn.angle() / (2 * h)).norm() < 1e-7,
            "the turn of the point Jacobian is wrong");
    }
  }
}

void the_self_clearances_and_rate_bounds_equal_those_of_32() {
  const auto reference = positronic_franka::fr3_clearance_rate_bounds();
  check((bare_guard().self_rate_bounds() - VectorXd(reference)).cwiseAbs().maxCoeff() < 1e-12,
        "the self rate bounds differ from #32");
  std::mt19937 rng(3);
  for (int trial = 0; trial < 500; ++trial) {
    const VectorXd q = fr3::random_q(rng);
    const auto ours = bare_guard().distances(q).pairs;
    const auto theirs = positronic_franka::self_collision_clearances(v7(q));
    check(ours.size() == theirs.size(), "the pair count differs from #32");
    for (std::size_t k = 0; k < ours.size(); ++k) {
      check(std::abs(ours[k].clearance - theirs[k].clearance) < 1e-12, "pair " + ours[k].pair + " differs");
      check((ours[k].gradient - VectorXd(theirs[k].gradient)).cwiseAbs().maxCoeff() < 1e-9,
            "the gradient of pair " + ours[k].pair + " differs");
    }
  }
}

// The FR3 with a gripper and a camera on the flange, each in self pairs with two links of the arm.
shared_kinematics::ArmModel model_with_gripper_and_camera_pairs() {
  shared_kinematics::ArmModel m = fr3::model();
  const int gripper = static_cast<int>(m.self.capsules.size()), camera = gripper + 1;
  m.self.capsules.push_back({"gripper", fr3::kFlange, {0, 0, 0.01}, {0, 0, 0.11}, 0.045});
  m.self.capsules.push_back({"camera", fr3::kFlange, {0.05, -0.065, 0}, {0.05, 0.065, 0}, 0.023});
  for (const auto& [link, k] : std::vector<std::pair<int, int>>{{1, 1}, {5, 5}}) {
    shared_kinematics::SelfPair pair{"link" + std::to_string(link) + "-gripper", {k}, {gripper}};
    pair.gripper = true;
    m.self.pairs.push_back(pair);
    pair = {"link" + std::to_string(link) + "-camera", {k}, {camera}};
    pair.clearance = 0.02;
    m.self.pairs.push_back(pair);
  }
  return m;
}

// DueChecks skips a self pair by this bound, at each opening of the gripper.
void a_self_clearance_changes_by_at_most_the_rate_bounds_times_the_joint_motion() {
  const Guard guard(model_with_gripper_and_camera_pairs());
  const std::size_t pairs = guard.model().self.pairs.size();
  std::mt19937 rng(23);
  std::uniform_real_distribution<double> u(0.0, 1.0);
  std::vector<double> most(pairs, 0.0);
  for (int trial = 0; trial < 20000; ++trial) {
    const VectorXd from = fr3::random_q(rng), way = fr3::random_q(rng) - from;
    const VectorXd to = from + std::pow(10.0, -4.0 * u(rng)) * way;
    const double bound = guard.self_rate_bounds().dot((to - from).cwiseAbs());
    const std::vector<double> a = guard.check_values(from), b = guard.check_values(to);
    check(guard.check_values(from, {}, u(rng)) == a, "a self clearance changes with the opening");
    for (std::size_t k = 0; k < pairs; ++k) {
      most[k] = std::max(most[k], std::abs(b[k] - a[k]) / bound);
      check(std::abs(b[k] - a[k]) <= bound + 1e-9, "pair " + guard.model().self.pairs[k].name + " changes faster");
    }
  }
  check(*std::min_element(most.begin(), most.end()) > 0.05, "a pair seldom moves");
}

// A clip looks only at the checks that are due. It ends where the walk that looks at each check of each sample ends.
void a_clip_at_the_self_pairs_ends_where_the_walk_with_every_look_ends() {
  const Guard guard(model_with_gripper_and_camera_pairs(), {}, joint_margin(0.0));
  const GuardParams& p = guard.params();
  const int pairs = static_cast<int>(guard.model().self.pairs.size());
  std::mt19937 rng(29);
  std::normal_distribution<double> n(0.0, 1.0);
  int stopped = 0;
  for (int trial = 0; trial < 3000; ++trial) {
    VectorXd from = fr3::random_q(rng), to = fr3::random_q(rng);
    if (trial % 2) {
      // A short move from a point near the stop of a long one.
      double stop = guard.clip(from, to).fraction;
      while (stop == 1.0) {
        from = fr3::random_q(rng), to = fr3::random_q(rng);
        stop = guard.clip(from, to).fraction;
      }
      from += std::max(0.0, stop - 0.002 * std::abs(n(rng))) * (to - from);
      const VectorXd way = 0.03 * VectorXd::NullaryExpr(7, [&] { return n(rng); });
      to = (from + way).cwiseMax(guard.joint_lower()).cwiseMin(guard.joint_upper());
    }
    std::vector<double> floors = guard.check_values(from);
    for (int k = 0; k < pairs; ++k) floors[k] = std::min(guard.self_pair_limit(k), floors[k] - 1e-9);
    const auto clear = [&](double part) {
      const std::vector<double> values = guard.check_values(from + part * (to - from));
      return std::equal(floors.begin(), floors.end(), values.begin(), std::less_equal<>());
    };
    const double change = guard.self_rate_bounds().dot((to - from).cwiseAbs());
    const int samples = std::max(p.least_samples, static_cast<int>(std::ceil(change / (2 * p.path_tolerance))));
    double safe = 1.0;
    for (int i = 1; i <= samples && safe == 1.0; ++i) {
      if (clear(static_cast<double>(i) / samples)) continue;
      double open = static_cast<double>(i - 1) / samples, blocked = static_cast<double>(i) / samples;
      for (int b = 0; b < p.bisections; ++b) (clear(0.5 * (open + blocked)) ? open : blocked) = 0.5 * (open + blocked);
      safe = open;
    }
    const ClipResult out = guard.clip(from, to);
    stopped += safe < 1.0;
    check(std::abs(out.fraction - safe) < 1e-12,
          "trial " + std::to_string(trial) + " stops at " + str(out.fraction) + ", and the full walk at " + str(safe));
  }
  std::cout << "  " << stopped << " of 3000 moves stop\n";
  check(stopped > 600, "the moves seldom meet a self pair");
}

// The axes of the pair count as parallel at first, so its clearance does not show how near the bar comes. The clearance
// falls at once when the axes turn out of parallel. Franka's test of short capsules has the largest such fall.
void a_self_pair_that_turns_out_of_parallel_still_stops_the_move() {
  shared_kinematics::ArmModel m;
  m.chain = shared_kinematics::Chain({{"base", -1, Eigen::Isometry3d::Identity(), -1, Vector3d::UnitZ()},
                                      {"bar", 0, Eigen::Isometry3d::Identity(), 0, Vector3d::UnitZ()}});
  m.self.capsules = {{"bar", 1, {0, 0, 0}, {0.01, 0, 0}, 0.0}, {"rail", 0, {-0.005, 0.05, 0}, {0.015, 0.05, 0}, 0.0}};
  m.self.pairs = {{"bar-rail", {0}, {1}, shared_kinematics::ParallelTest::kFranka32}};
  m.self.clearance = 0.05 - 4.9e-5;
  const Guard guard(m);
  const VectorXd from = VectorXd::Constant(1, 0.0040), to = VectorXd::Constant(1, 0.0080);
  check(guard.check_values(from)[0] == 0.05, "the axes do not count as parallel at the start");
  const ClipResult out = guard.clip(from, to);
  check(out.self_bound && out.q(0) < 0.0052, "the move goes on to " + str(out.q(0)) + " rad");
}

// ---- Parity with positronic-franka#32 ---------------------------------------------------------------------

struct Parity {
  int moves = 0, stopped = 0, equal = 0;
  double worst = 0.0;
};

// #32 walks to the target that clip keeps inside the joint limits; `from` is inside them.
void compare(Parity& p, const VectorXd& from, const VectorXd& to) {
  const VectorXd target = to.cwiseMax(fr3::chain().lower_limits()).cwiseMin(fr3::chain().upper_limits());
  const VectorXd theirs = positronic_franka::stop_before_self_collision(v7(from), v7(target));
  const ClipResult ours = bare_guard().clip(from, to);
  ++p.moves;
  p.stopped += theirs != v7(target) ? 1 : 0;
  p.equal += ours.q == theirs ? 1 : 0;
  p.worst = std::max(p.worst, (ours.q - theirs).cwiseAbs().maxCoeff());
  check(ours.bound_sides.empty() && ours.others_bound.empty() && !ours.slid, "a move without a box bound a side");
  check(ours.self_bound == (ours.q != target), "self_bound does not say whether the move stopped");
  check(ours.joint_limit.empty() == (target == to), "joint_limit does not say whether the target was past a limit");
}

void with_no_box_clip_equals_the_walk_of_32_on_synthetic_moves() {
  std::mt19937 rng(4);
  std::normal_distribution<double> n(0.0, 1.0);
  Parity p;
  for (double scale : {0.02, 0.1, 0.5}) {
    for (int trial = 0; trial < 400; ++trial) {
      const VectorXd from = fr3::random_q(rng);
      VectorXd step(7);
      for (int i = 0; i < 7; ++i) step(i) = scale * n(rng);
      compare(p, from, from + step);
    }
  }
  for (int trial = 0; trial < 400; ++trial) compare(p, fr3::random_q(rng), fr3::random_q(rng));
  // The moves of the #32 tests.
  VectorXd a(7), b(7), folded(7), out(7), seven_to_two(7);
  a << -2.025573, 1.055818, 2.246552, -2.790485, 2.673202, 2.095729, -1.071398;
  b << 1.167132, 0.990198, -2.123749, -2.129653, 0.255810, 1.355959, 2.292034;
  folded << 0.98877418, -1.15661502, -0.96312511, -2.93868756, -0.990777671, 2.05664039, 1.14565432;
  out << 1.173, -1.186, -1.034, -2.834, -0.818, 2.141, 1.153;
  seven_to_two << 1.384, -1.477, -0.791, -3.032, -0.499, 1.563, 1.542;
  for (const auto& [from, to] : std::vector<std::pair<VectorXd, VectorXd>>{
           {a, b}, {folded, out}, {folded, VectorXd(folded - (out - folded))}, {folded, seven_to_two}})
    compare(p, from, to);
  // A move where a self pair has nearly parallel axes.
  VectorXd parallel(7), tiny(7);
  parallel << 1.19661823, 0.94124111, 0.37852392, -2.79532372, 0.53269886, 0.62879133, -2.68434704;
  tiny << -0.383727e-6, 0.192388e-6, 0.247284e-6, 0.236382e-6, -0.647457e-6, -0.144146e-6, -0.212936e-6;
  compare(p, parallel, parallel + tiny);
  // Moves around the folded elbow, where pairs start inside the clearance.
  for (int trial = 0; trial < 400; ++trial) {
    VectorXd step(7);
    for (int i = 0; i < 7; ++i) step(i) = 0.2 * n(rng);
    compare(p, folded, folded + step);
  }
  std::cout << "  " << p.moves << " moves, " << p.stopped << " stopped by #32, " << p.equal
            << " bit-equal, worst joint difference " << p.worst << " rad\n";
  check(p.stopped > 100, "too few moves stop to test the stop");
  check(p.worst < 1e-9, "a clip differs from the walk of #32 by " + str(p.worst) + " rad");
}

// Each line: a label, then from[7], to[7], and the result of #32's walk[7] in a recorded replay.
void with_no_box_clip_equals_the_walk_of_32_on_the_recorded_replay() {
  const char* path = std::getenv("SK_PARITY_TRIPLES");
  if (path == nullptr) throw Skip{};
  std::ifstream in(path);
  check(in.good(), std::string("cannot read ") + path);
  Parity p;
  int recorded_equal = 0;
  double recorded_worst = 0.0;
  std::string line;
  while (std::getline(in, line)) {
    std::istringstream row(line);
    std::string label;
    row >> label;
    VectorXd from(7), to(7), result(7);
    for (VectorXd* v : {&from, &to, &result})
      for (int i = 0; i < 7; ++i) row >> (*v)(i);
    check(!row.fail(), "a bad line in " + std::string(path));
    const VectorXd ours = bare_guard().clip(from, to).q;
    recorded_equal += ours == result ? 1 : 0;
    recorded_worst = std::max(recorded_worst, (ours - result).cwiseAbs().maxCoeff());
    compare(p, from, to);
  }
  std::cout << "  " << p.moves << " recorded moves, " << p.stopped << " stopped by #32; against the recorded result: "
            << recorded_equal << " bit-equal, worst " << recorded_worst << " rad; against the reference: " << p.equal
            << " bit-equal, worst " << p.worst << " rad\n";
  check(p.moves > 0, "the file holds no moves");
  check(recorded_worst < 1e-9 && p.worst < 1e-9, "a clip differs from #32 on the replay");
}

// ---- No-op ------------------------------------------------------------------------------------------------

void with_no_box_and_no_other_body_speed_scale_is_one_and_clip_keeps_the_self_pairs_only() {
  std::mt19937 rng(5);
  std::normal_distribution<double> n(0.0, 0.01);
  for (int trial = 0; trial < 200; ++trial) {
    const VectorXd q = fr3::random_q(rng);
    VectorXd dq(7);
    for (int i = 0; i < 7; ++i) dq(i) = n(rng);
    const auto scale = bare_guard().speed_scale(q, dq, 0.001);
    check(scale.s == 1.0 && !scale.slowest, "speed_scale is not 1 without a box");
    check(bare_guard().distances(q).planes.empty(), "a guard without a box reports a plane");
  }
  shared_kinematics::ArmModel bare = fr3::model();
  bare.self.pairs.clear();
  const Guard nothing(bare);
  for (int trial = 0; trial < 200; ++trial) {
    const VectorXd from = fr3::random_q(rng), to = fr3::random_q(rng);
    const ClipResult r = nothing.clip(from, to);
    check(r.q == to && r.fraction == 1.0 && !r.self_bound && r.joint_limit.empty(),
          "a guard with nothing to check changed a target inside the joint limits");
  }
}

// ---- Planes -----------------------------------------------------------------------------------------------

// A wall 8 cm in front of the pad, and a target that takes the pad 6 cm through it.
void a_target_past_a_wall_stops_within_1_mm_of_the_floor_in_true_fk() {
  const VectorXd low = fr3::low();
  const Vector3d pad = pad_at(bare_guard(), low);
  const Guard guard(fr3::model(), {plane("front", Vector3d(-1, 0, 0), pad + Vector3d(0.08, 0, 0))});
  const VectorXd to = move_pad(guard, low, Vector3d(0.14, 0, 0), VectorXd::Zero(7));
  check(least_to_floor(guard, to) < -0.05, "the target is not past the wall");
  const ClipResult r = guard.clip(low, to);
  check(r.bound_sides == std::vector<std::string>{"front"}, "the front wall does not bind");
  const VectorXd stop = low + r.fraction * (to - low);
  const double at_stop = least_to_floor(guard, stop, "front");
  const double on_path = least_to_floor_on_the_move(guard, low, r.q);
  std::cout << "  at the stop " << at_stop * 1e3 << " mm from the floor; least on the committed move "
            << on_path * 1e3 << " mm\n";
  check(at_stop >= 0 && at_stop <= 0.001, "the stop is more than 1 mm from the floor");
  check(on_path >= -0.001, "the committed move goes more than 1 mm past the floor");
  check(r.fraction > 0.1 && r.fraction < 0.5, "the move stops at " + str(r.fraction) + ", not near 0.25");
}

// The pad starts 2 cm below a desk: a move further down stops at once, a move up plays to its end.
void a_point_past_a_floor_can_move_back_in_only() {
  const VectorXd low = fr3::low();
  const Vector3d pad = pad_at(bare_guard(), low);
  const Guard guard(fr3::model(), {plane("desk", Vector3d(0, 0, 1), pad + Vector3d(0, 0, 0.02))});
  check(least_to_floor(guard, low, "desk") < -0.015, "the pad does not start past the desk");
  const VectorXd down = move_pad(guard, low, Vector3d(0, 0, -0.05), VectorXd::Zero(7));
  const ClipResult r = guard.clip(low, down);
  check(least_to_floor_on_the_move(guard, low, r.q) >= least_to_floor(guard, low) - 0.001,
        "the pad goes further past the desk");
  check(pad_at(guard, r.q).z() >= pad_at(guard, low).z() - 0.001, "the pad moves down");
  const VectorXd up = move_pad(guard, low, Vector3d(0, 0, 0.05), VectorXd::Zero(7));
  check(guard.clip(low, up).q == up, "the move back in stops");
}

// The desk row of link1 is past its floor, and no move changes it: link1 turns about the vertical axis of joint 1.
// Rounding still moves the row by about 5e-17 m with joint 1. That dip does not stop a move.
void a_check_past_its_floor_that_no_move_changes_does_not_stop_a_move() {
  const Guard guard(fr3::model(), {fr3::box()[0]});
  for (const auto& row : guard.distances(fr3::low()).planes)
    if (row.body == "link1")
      check(row.distance < row.floor && row.gradient.squaredNorm() == 0, "link1 is not past the desk, or can move");
  int stopped = 0;
  for (double from = -2.6; from <= 2.6; from += 0.05)
    for (double to = -2.6; to <= 2.6; to += 0.25) {
      VectorXd a = fr3::low(), b = fr3::low();
      a(0) = from;
      b(0) = to;
      if (guard.clip(a, b).q != b) ++stopped;
    }
  check(stopped == 0, std::to_string(stopped) + " moves of joint 1 stop at the desk");
}

// A target down through the desk and to the side: the move stops at the desk and slides along it.
void the_slide_keeps_the_motion_along_a_side() {
  const VectorXd low = fr3::low();
  const Vector3d pad = pad_at(bare_guard(), low);
  const Guard guard(fr3::model(), {plane("desk", Vector3d(0, 0, 1), pad - Vector3d(0, 0, 0.03))});
  const VectorXd to = move_pad(guard, low, Vector3d(0, 0.10, -0.08), VectorXd::Zero(7));
  const ClipResult r = guard.clip(low, to);
  check(r.bound_sides == std::vector<std::string>{"desk"} && r.slid, "the move does not slide along the desk");
  const Vector3d stop = pad_at(guard, low + r.fraction * (to - low)), end = pad_at(guard, r.q);
  std::cout << "  the pad stops after " << (stop - pad).y() * 1e3 << " mm to the side and slides to "
            << (end - pad).y() * 1e3 << " mm; height above the desk " << (end.z() - pad.z() + 0.03) * 1e3 << " mm\n";
  check((end - pad).y() > 0.08, "the slide does not take the pad most of the way to the side");
  check((end - pad).y() > (stop - pad).y() + 0.04, "the slide adds little to the stop");
  check(least_to_floor_on_the_move(guard, low, r.q) >= -0.001, "the committed move goes past the desk");
}

void a_corner_of_two_sides_binds_both() {
  const VectorXd low = fr3::low();
  const Vector3d pad = pad_at(bare_guard(), low);
  const Guard guard(fr3::model(), {plane("desk", Vector3d(0, 0, 1), pad - Vector3d(0, 0, 0.03)),
                                   plane("front", Vector3d(-1, 0, 0), pad + Vector3d(0.03, 0, 0))});
  const VectorXd to = move_pad(guard, low, Vector3d(0.08, 0, -0.08), VectorXd::Zero(7));
  const ClipResult r = guard.clip(low, to);
  std::vector<std::string> sides = r.bound_sides;
  std::sort(sides.begin(), sides.end());
  check(sides == std::vector<std::string>{"desk", "front"}, "the corner does not bind both sides");
  check(least_to_floor_on_the_move(guard, low, r.q) >= -0.001, "the committed move goes past a side");
}

// ---- Joint limits -----------------------------------------------------------------------------------------

// Joint 4 of the low pose turns toward a target 0.1 rad past its upper limit, with the default margin of 0 and
// with 0.05 rad.
void a_target_past_a_joint_limit_stops_the_margin_inside_it() {
  shared_kinematics::ArmModel bare = fr3::model();
  bare.self.pairs.clear();
  for (const auto& [margin, guard] : {std::pair<double, Guard>{0.0, Guard(bare)}, {0.0, Guard(fr3::model())},
                                      {0.05, Guard(bare, {}, joint_margin(0.05))},
                                      {0.05, Guard(fr3::model(), {}, joint_margin(0.05))}}) {
    const VectorXd from = fr3::low();
    VectorXd to = from;
    to(3) = fr3::kUpper[3] + 0.1;
    const ClipResult r = guard.clip(from, to);
    std::cout << "  joint 4 target " << to(3) << ", committed " << r.q(3) << ", upper limit " << fr3::kUpper[3] << "\n";
    check(std::abs(r.q(3) - (fr3::kUpper[3] - margin)) < 1e-12, "joint 4 does not stop the margin inside its limit");
    check(r.joint_limit == std::vector<int>{3}, "the result does not name joint 4 at its limit");
    check(r.fraction == 1.0 && !r.self_bound && r.bound_sides.empty(), "a check other than the joint limit binds");
  }
}

// Targets at the margin and just inside it, on an upper and a lower limit, are not changed.
void a_target_inside_the_joint_limit_margin_is_not_changed() {
  const double margin = 0.05;
  const Guard guard(fr3::model(), {}, joint_margin(margin));
  const VectorXd from = fr3::low();
  for (double inside : {0.0, 1e-9}) {
    VectorXd to = from;
    to(3) = fr3::kUpper[3] - margin - inside;
    to(5) = fr3::kLower[5] + margin + inside;
    const ClipResult r = guard.clip(from, to);
    check(r.q == to && r.joint_limit.empty(), "clip changed a target " + str(inside) + " rad inside the margin");
  }
}

// Joint 4 starts 0.01 rad past its upper limit (sensor noise): it holds, cannot go further out, and can move back in.
void a_joint_past_its_limit_can_move_back_in_only() {
  const Vector3d below = pad_at(bare_guard(), fr3::low()) - Vector3d(0, 0, 0.3);
  const Guard guard(fr3::model(), {plane("desk", Vector3d(0, 0, 1), below)}, joint_margin(0.05));
  VectorXd from = fr3::low();
  from(3) = fr3::kUpper[3] + 0.01;
  const ClipResult hold = guard.clip(from, from);
  check(hold.q == from && hold.joint_limit.empty(), "clip changed a hold past the limit");
  VectorXd out = from;
  out(3) += 0.05;
  out(0) += 0.1;
  const ClipResult further = guard.clip(from, out);
  check(further.q(3) == from(3) && further.q(0) == out(0), "joint 4 goes further past its limit");
  check(further.joint_limit == std::vector<int>{3}, "the result does not name joint 4 at its limit");
  VectorXd in = from;
  in(3) = fr3::kUpper[3] - 0.2;
  const ClipResult back = guard.clip(from, in);
  check(back.q == in && back.joint_limit.empty() && back.fraction == 1.0, "the move back inside the limit stops");
}

// range_part gives the part of a straight move that stays in the joint range of clip: the margin inside a limit, or
// the joint value at the start where that is past it.
void range_part_is_the_part_of_a_move_inside_the_clip_range() {
  const Guard guard(fr3::model(), {}, joint_margin(0.05));
  const VectorXd from = fr3::low();
  VectorXd to = from;
  to(0) += 0.4;
  to(3) = fr3::kUpper[3];
  const double want = (fr3::kUpper[3] - 0.05 - from(3)) / (to(3) - from(3));
  check(std::abs(guard.range_part(from, to) - want) < 1e-12, "the part is not where joint 4 meets the margin");
  to(3) = fr3::kUpper[3] - 0.05;
  check(guard.range_part(from, to) == 1.0, "a move to the margin is cut");
  VectorXd past = from;
  past(3) = fr3::kUpper[3] + 0.01;
  VectorXd further = past;
  further(3) += 0.05;
  further(0) += 0.1;
  check(guard.range_part(past, further) == 0.0, "a joint past its limit goes further out");
  further(3) = past(3) - 0.1;
  check(guard.range_part(past, further) == 1.0, "a move back inside the limit is cut");
}

// clip and range_part take one joint range from q_from: range_from on the margin-inset range of the guard.
void clip_and_range_part_take_range_from_on_the_inset_range() {
  shared_kinematics::ArmModel bare = fr3::model();
  bare.self.pairs.clear();
  const double margin = 0.05;
  const Guard guard(bare, {}, joint_margin(margin));
  const VectorXd lower = bare.chain.lower_limits(), upper = bare.chain.upper_limits();
  check(guard.joint_lower() == (lower.array() + margin).matrix() &&
            guard.joint_upper() == (upper.array() - margin).matrix(),
        "the inset range is not the margin inside the limits");
  std::mt19937_64 rng(7);
  std::uniform_real_distribution<double> unit(-0.1, 1.1);
  for (int i = 0; i < 200; ++i) {
    VectorXd from(7), to(7);
    for (int j = 0; j < 7; ++j) {
      from(j) = lower(j) + (upper(j) - lower(j)) * unit(rng);
      to(j) = lower(j) + (upper(j) - lower(j)) * unit(rng);
    }
    VectorXd lowest(7), highest(7);
    shared_kinematics::range_from(from, guard.joint_lower(), guard.joint_upper(), lowest, highest);
    const VectorXd inside = to.cwiseMax(lowest).cwiseMin(highest);
    check(guard.clip(from, to).q == inside, "clip does not clamp the target into range_from");
    const double part = guard.range_part(from, to);
    const VectorXd end = from + part * (to - from);
    check(((end - highest).array() <= 1e-12).all() && ((lowest - end).array() <= 1e-12).all(),
          "range_part leaves range_from");
    check((part == 1.0) == (inside == to), "range_part cuts a move inside range_from, or keeps one past it");
  }
}

// check_values gives the values of distances in its order, with a box and another body: arm B 1.4 m away, facing A.
void check_values_are_the_values_of_distances_in_their_order() {
  Eigen::Isometry3d b_pose = Eigen::Isometry3d::Identity();
  b_pose.translation() = Vector3d(1.4, 0, 0);
  b_pose.linear() = Eigen::AngleAxisd(M_PI, Vector3d::UnitZ()).toRotationMatrix();
  const Guard a(fr3::model(), fr3::box()), b(fr3::model(b_pose));
  const OtherBody other = b.capsules_at(fr3::low());
  std::mt19937 rng(11);
  for (int i = 0; i < 200; ++i) {
    const VectorXd q = fr3::random_q(rng);
    const shared_kinematics::Distances rows = a.distances(q, {other});
    std::vector<double> expected;
    for (const auto& row : rows.pairs) expected.push_back(row.clearance);
    for (const auto& row : rows.planes) expected.push_back(row.distance);
    for (const auto& row : rows.others) expected.push_back(row.clearance);
    check(!rows.pairs.empty() && !rows.planes.empty() && !rows.others.empty(), "a kind of check is missing");
    check(a.check_values(q, {other}) == expected, "check_values differs from distances");
  }
}

// Each self pair of check_values and distances is the least clearance of its capsule pairs, with the gradient of
// that capsule pair.
void a_self_pair_check_is_the_least_clearance_of_its_capsule_pairs() {
  const Guard guard(fr3::model(), fr3::box());
  const shared_kinematics::ArmModel& m = guard.model();
  std::mt19937 rng(13);
  int multiple = 0;
  for (int i = 0; i < 300; ++i) {
    const VectorXd q = fr3::random_q(rng);
    const shared_kinematics::Frames f = m.chain.frames(q);
    const std::vector<double> values = guard.check_values(q);
    const shared_kinematics::Distances rows = guard.distances(q);
    for (std::size_t k = 0; k < m.self.pairs.size(); ++k) {
      const shared_kinematics::SelfPair& pair = m.self.pairs[k];
      double least = std::numeric_limits<double>::infinity();
      VectorXd gradient = VectorXd::Zero(7), ga, gb;
      for (int a : pair.a)
        for (int b : pair.b) {
          const shared_kinematics::Capsule &ca = m.self.capsules[a], &cb = m.self.capsules[b];
          const auto [pa, pb] = shared_kinematics::closest_points_of_segments(
              f[ca.link] * ca.a, f[ca.link] * ca.b, f[cb.link] * cb.a, f[cb.link] * cb.b, pair.parallel);
          const double distance = (pa - pb).norm();
          const double clearance = distance - ca.radius - cb.radius;
          if (!(clearance < least)) continue;
          least = clearance;
          const Vector3d n = distance > 1e-9 ? Vector3d((pa - pb) / distance) : Vector3d::Zero();
          m.chain.point_speed_along(f, ca.link, pa, n, ga);
          m.chain.point_speed_along(f, cb.link, pb, n, gb);
          gradient = ga - gb;
        }
      multiple += pair.a.size() * pair.b.size() > 1 ? 1 : 0;
      // A build that fuses multiply and add rounds each copy of the same sum in its own way.
      check(std::abs(values[k] - least) < 1e-12 && std::abs(rows.pairs[k].clearance - least) < 1e-12,
            "a self pair is not its least capsule pair");
      check((rows.pairs[k].gradient - gradient).cwiseAbs().maxCoeff() < 1e-12,
            "a self pair has not the gradient of its least capsule pair");
    }
  }
  check(multiple > 0, "no self pair has more than one capsule pair");
}

// ---- Two arms ---------------------------------------------------------------------------------------------

// Arm B faces arm A 1.4 m away and reaches 10 cm toward it. Arm A reaches 30 cm toward B.
void a_move_that_crosses_the_other_arms_committed_move_stops_before_it() {
  Eigen::Isometry3d b_pose = Eigen::Isometry3d::Identity();
  b_pose.translation() = Vector3d(1.4, 0, 0);
  b_pose.linear() = Eigen::AngleAxisd(M_PI, Vector3d::UnitZ()).toRotationMatrix();
  const Guard a(fr3::model()), b(fr3::model(b_pose));
  const VectorXd low = fr3::low();
  const VectorXd a_to = move_pad(a, low, Vector3d(0.30, 0, 0), VectorXd::Zero(7));
  const VectorXd b_to = move_pad(b, low, Vector3d(0.10, 0, 0), VectorXd::Zero(7));
  const OtherBody b_move = b.swept_capsules(low, b_to);
  const double clearance = a.params().other_clearance;
  const auto least_clearance = [&](const VectorXd& from, const VectorXd& to) {
    double least = std::numeric_limits<double>::infinity();
    for (int i = 0; i <= 200; ++i) {
      const VectorXd q = from + i / 200.0 * (to - from);
      for (int k = 0; k <= 50; ++k) {
        const OtherBody other = b.capsules_at(low + k / 50.0 * (b_to - low));
        for (const auto& row : a.distances(q, {other}).others) least = std::min(least, row.clearance);
      }
    }
    return least;
  };
  check(least_clearance(low, a_to) < clearance - 0.05, "the two moves do not cross");
  const ClipResult r = a.clip(low, a_to, {b_move});
  check(r.others_bound == std::vector<int>{0}, "the other arm does not bind the move");
  const double kept = least_clearance(low, r.q);
  std::cout << "  least clearance to the other arm's move " << kept * 1e3 << " mm; the move stops at "
            << r.fraction << "\n";
  check(kept >= clearance - 0.001, "the move comes inside the clearance to the other arm");
  check(r.fraction > 0.1, "the move stops far before the other arm");
}

// ---- speed_scale ------------------------------------------------------------------------------------------

void speed_scale_is_one_far_from_all_sides() {
  const Guard guard(fr3::model(), {plane("desk", Vector3d(0, 0, 1), Vector3d(0, 0, -0.5)),
                                   plane("front", Vector3d(-1, 0, 0), Vector3d(2.0, 0, 0))});
  std::mt19937 rng(6);
  std::normal_distribution<double> n(0.0, 1e-4);
  for (int trial = 0; trial < 100; ++trial) {
    VectorXd dq(7);
    for (int i = 0; i < 7; ++i) dq(i) = n(rng);
    const auto s = guard.speed_scale(fr3::low(), dq, 0.001);
    check(s.s == 1.0 && !s.slowest, "speed_scale is not 1 far from the sides");
  }
}

// The pad 8 cm from a wall moves toward it at 0.5 m/s: the scale holds it to k times its distance to the floor.
void speed_scale_keeps_the_step_direction_and_obeys_a3() {
  const VectorXd low = fr3::low();
  const Vector3d pad = pad_at(bare_guard(), low);
  const double margin = 0.005;
  const Guard guard(fr3::model(), {plane("front", Vector3d(-1, 0, 0), pad + Vector3d(0.08, 0, 0), 0.0, margin)});
  const double dt = 0.001;
  const VectorXd dq = move_pad(guard, low, Vector3d(0.5 * dt, 0, 0), VectorXd::Zero(7)) - low;
  const auto s = guard.speed_scale(low, dq, dt);
  check(s.slowest == std::optional<std::string>("front") && s.s < 1.0, "the wall does not slow the step");
  // The fastest approach of any part, scaled, against k times its distance to the floor.
  const auto f = guard.model().chain.frames(low);
  double worst = 0.0;
  for (const auto& body : guard.model().bodies) {
    if (!body.in_planes) continue;
    for (const Vector3d& end : {body.capsule.a, body.capsule.b}) {
      const Vector3d p = f[body.capsule.link] * end;
      const double floor = body.role == shared_kinematics::Role::kPad ? 0.0 : margin;
      const double to_floor = 0.08 + pad.x() - p.x() - body.capsule.radius - floor;
      const double approach = s.s * guard.model().chain.point_velocity(f, body.capsule.link, p, dq).x() / dt;
      worst = std::max(worst, approach - guard.params().approach_gain * to_floor);
    }
  }
  check(worst <= 1e-9, "a part approaches faster than k times its distance to the floor");
  check(worst >= -1e-9, "no part moves at its limit");
  // The scaled step is s times the step: the direction stays.
  const VectorXd scaled = s.s * dq;
  check(std::abs(scaled.normalized().dot(dq.normalized()) - 1.0) < 1e-12, "the scale turns the step");
}

// A pad with a 10 mm allowance below the desk top: v_touch at the top, half of it halfway down, 0 at the floor.
void speed_scale_obeys_a3b_for_a_pad_at_the_desk() {
  const VectorXd low = fr3::low();
  const Vector3d pad = pad_at(bare_guard(), low);
  const double b = 0.010, dt = 0.001;
  shared_kinematics::ArmModel only_pad = fr3::model();
  only_pad.bodies = {fr3::bodies().back()};
  const VectorXd dq = move_pad(bare_guard(), low, Vector3d(0, 0, -0.2 * dt), VectorXd::Zero(7)) - low;
  const double down = -bare_guard().model().chain.point_velocity(bare_guard().model().chain.frames(low),
                                                                  fr3::kFlange, pad, dq).z() / dt;
  for (const auto& [height, expected] : std::vector<std::pair<double, double>>{
           {0.0, 0.05}, {-0.005, 0.025}, {-0.010, 0.0}, {-0.012, 0.0}, {0.05, 0.05 + 2.0 * 0.05}}) {
    const Guard guard(only_pad, {plane("desk", Vector3d(0, 0, 1), pad - Vector3d(0, 0, height), b)});
    const auto s = guard.speed_scale(low, dq, dt);
    const double speed = s.s * down;
    check(std::abs(speed - std::min(expected, down)) < 1e-9,
          "at " + str(height) + " m the pad moves down at " + str(speed) + " m/s, not " + str(expected));
    check(guard.speed_scale(low, -dq, dt).s == 1.0, "the desk slows a pad that moves up");
  }
}

void speed_scale_slows_a_part_that_approaches_another_body() {
  const VectorXd low = fr3::low();
  const Vector3d pad = pad_at(bare_guard(), low);
  const OtherBody other = {{pad + Vector3d(0.08, -0.1, 0), pad + Vector3d(0.08, 0.1, 0), 0.0}};
  const double dt = 0.001;
  const VectorXd dq = move_pad(bare_guard(), low, Vector3d(0.5 * dt, 0, 0), VectorXd::Zero(7)) - low;
  const auto s = bare_guard().speed_scale(low, dq, dt, {other});
  check(s.slowest == std::optional<std::string>("other:0") && s.s < 0.5, "the other body does not slow the step");
  check(bare_guard().speed_scale(low, -dq, dt, {other}).s == 1.0, "the other body slows a step away from it");
}

// With the least approach gain, the near end sets a subnormal scale; the end past the side must still set it to 0.
void speed_scale_stops_a_part_past_a_side_at_a_subnormal_scale() {
  shared_kinematics::ArmModel m;
  const Vector3d z = Vector3d::UnitZ();
  m.chain = shared_kinematics::Chain({{"base", -1, Eigen::Isometry3d::Identity(), -1, z},
                                      {"arm", 0, Eigen::Isometry3d::Identity(), 0, z}});
  m.bodies = {{{"arm", 1, Vector3d(1, -1, 0), Vector3d(0.1, 0.5, 0), 0.0}, shared_kinematics::Role::kRigid, true}};
  GuardParams params;
  params.approach_gain = std::numeric_limits<double>::denorm_min();
  const Guard guard(m, {plane("side", Vector3d(0, -1, 0), Vector3d::Zero(), 0.0, 0.0)}, params);
  const auto s = guard.speed_scale(VectorXd::Zero(1), VectorXd::Constant(1, 0.001), 0.001);
  check(s.s == 0.0, "the part past the side moves further out at s = " + str(s.s));
}

// One link that turns about z at the origin and holds one capsule from a to b.
Guard one_joint_guard(const Vector3d& a, const Vector3d& b, double radius) {
  shared_kinematics::ArmModel m;
  const Vector3d z = Vector3d::UnitZ();
  m.chain = shared_kinematics::Chain({{"base", -1, Eigen::Isometry3d::Identity(), -1, z},
                                      {"arm", 0, Eigen::Isometry3d::Identity(), 0, z}});
  m.bodies = {{{"arm", 1, a, b, radius}, shared_kinematics::Role::kRigid, true}};
  return Guard(m);
}

void a_self_pair_outside_the_fr3_table_tests_parallel_axes_by_angle() {
  shared_kinematics::ArmModel m;
  const Vector3d z = Vector3d::UnitZ();
  m.chain = shared_kinematics::Chain({{"base", -1, Eigen::Isometry3d::Identity(), -1, z},
                                      {"arm", 0, Eigen::Isometry3d::Identity(), 0, z}});
  m.self.capsules = {{"long", 0, Vector3d(0, 0, 0), Vector3d(0.2, 0, 0), 0.0},
                     {"short", 1, Vector3d(0.1, -2e-6, 0), Vector3d(0.1, 2e-6, 0), 0.0}};
  m.self.pairs = {{"long-short", {0}, {1}}};
  m.self.clearance = 0.01;
  const auto d = Guard(m).distances(VectorXd::Zero(1));
  check(std::abs(d.pairs.at(0).clearance) < 1e-9, "the crossing pair is " + str(d.pairs.at(0).clearance) + " m apart");
}

void a_joint_axis_that_is_not_finite_is_refused() {
  const Vector3d z = Vector3d::UnitZ();
  for (const Vector3d& axis : {Vector3d(std::numeric_limits<double>::infinity(), 0, 0),
                               Vector3d(std::numeric_limits<double>::quiet_NaN(), 0, 1)}) {
    bool refused = false;
    try {
      shared_kinematics::Chain({{"base", -1, Eigen::Isometry3d::Identity(), -1, z},
                                {"arm", 0, Eigen::Isometry3d::Identity(), 0, axis}});
    } catch (const std::invalid_argument&) {
      refused = true;
    }
    check(refused, "the chain takes the joint axis " + str(axis.x()) + " " + str(axis.z()));
  }
}

void a_negative_least_clearance_is_refused() {
  const auto refused = [](const std::function<void()>& make) {
    try {
      make();
    } catch (const std::invalid_argument&) {
      return true;
    }
    return false;
  };
  shared_kinematics::GuardParams params;
  params.other_clearance = -0.01;
  check(refused([&] { Guard(fr3::model(), {}, params); }), "the guard takes a negative other-body clearance");
  shared_kinematics::ArmModel m = fr3::model();
  m.self.clearance = -0.01;
  check(refused([&] { Guard{m}; }), "the guard takes a negative self-collision clearance");
}

// A gripper pair keeps gripper_clearance and every other self pair the model clearance; an index past the pairs
// is refused.
void self_pair_limit_gives_the_limit_of_each_self_pair() {
  shared_kinematics::ArmModel model = fr3::model();
  model.self.pairs[1].gripper = true;
  GuardParams p;
  p.gripper_clearance = 0.02;
  const Guard guard(model, {}, p);
  const int count = static_cast<int>(model.self.pairs.size());
  for (int k = 0; k < count; ++k)
    check(guard.self_pair_limit(k) == (k == 1 ? 0.02 : 0.09), "self pair " + std::to_string(k) + " has a wrong limit");
  for (int k : {-1, count}) {
    bool refused = false;
    try {
      guard.self_pair_limit(k);
    } catch (const std::invalid_argument&) {
      refused = true;
    }
    check(refused, "self pair index " + std::to_string(k) + " is not refused");
  }
}

// A self pair with its own clearance keeps it, and the pairs with none keep the model clearance. A gripper pair with
// its own clearance is refused: it keeps gripper_clearance.
void a_self_pair_with_its_own_clearance_keeps_it() {
  shared_kinematics::ArmModel model = fr3::model();
  model.self.pairs[2].clearance = 0.02;
  const Guard guard(model);
  const int count = static_cast<int>(model.self.pairs.size());
  for (int k = 0; k < count; ++k)
    check(guard.self_pair_limit(k) == (k == 2 ? 0.02 : 0.09), "self pair " + std::to_string(k) + " has a wrong limit");
  model.self.pairs[2].gripper = true;
  bool refused = false;
  try {
    Guard{model};
  } catch (const std::invalid_argument&) {
    refused = true;
  }
  check(refused, "a gripper pair with its own clearance is not refused");
}

// Each numeric input of the public API refuses each value that has no meaning for it, with an error that names it.
void each_numeric_input_refuses_a_value_with_no_meaning() {
  using shared_kinematics::ArmModel;
  using shared_kinematics::Capsule;
  using shared_kinematics::Link;
  using shared_kinematics::SelfCollision;
  using shared_kinematics::WorldCapsule;
  // A field added to one of these types breaks its binding here, so that it gets its case below.
  { [[maybe_unused]] const auto& [a, b, c, d, e, f, g, h, i, j, rule] = GuardParams{}; }
  { [[maybe_unused]] const auto& [name, kind, n, d, pad, rigid] = Plane{}; }
  { [[maybe_unused]] const auto& [name, parent, origin, joint, axis, lower, upper] = Link{}; }
  { [[maybe_unused]] const auto& [name, link, a, b, radius] = Capsule{}; }
  { [[maybe_unused]] const auto& [capsules, pairs, clearance] = SelfCollision{}; }
  { [[maybe_unused]] const auto& [chain, bodies, self, base_pose] = ArmModel{}; }
  { [[maybe_unused]] const auto& [a, b, radius] = WorldCapsule{}; }
  { [[maybe_unused]] const auto& [name, a, b, parallel, gripper, clearance] = shared_kinematics::SelfPair{}; }
  { [[maybe_unused]] const auto& [capsule, role, in_planes, hull, hull_offsets] = shared_kinematics::Body{}; }

  const double nan = std::numeric_limits<double>::quiet_NaN(), inf = std::numeric_limits<double>::infinity();
  const std::vector<double> not_finite = {nan, inf, -inf};
  const std::vector<double> not_length = {nan, inf, -inf, -0.01};
  const std::vector<double> not_positive = {nan, inf, -inf, -0.01, 0.0};
  const std::vector<double> not_direction = {nan, inf, -inf, 0.0};  // 0 gives the zero vector
  const std::vector<double> not_rotation = {2.0, -1.0};             // a scale, a reflection
  const VectorXd q = VectorXd::Zero(7);
  using Set = std::function<void(double)>;
  const auto params = [](std::function<void(GuardParams&, double)> set) -> Set {
    return [set](double v) {
      GuardParams p;
      set(p, v);
      Guard(fr3::model(), {}, p);
    };
  };
  const auto side = [](std::function<void(Plane&, double)> set) -> Set {
    return [set](double v) {
      Plane s{"front", SideKind::kSurface, Vector3d(-1, 0, 0), 1.0, 0.0, 0.0};
      set(s, v);
      Guard(fr3::model(), {s});
    };
  };
  const auto model = [](std::function<void(ArmModel&, double)> set) -> Set {
    return [set](double v) {
      ArmModel m = fr3::model();
      set(m, v);
      Guard{m};
    };
  };
  const auto link = [](std::function<void(Link&, double)> set) -> Set {
    return [set](double v) {
      Link l{"arm", 0, Eigen::Isometry3d::Identity(), 0, Vector3d::UnitZ(), -1.0, 1.0};
      set(l, v);
      shared_kinematics::Chain({{"base", -1, Eigen::Isometry3d::Identity(), -1, Vector3d::UnitZ()}, l});
    };
  };
  const auto other = [&](std::function<void(WorldCapsule&, double)> set) -> Set {
    return [set, &q](double v) {
      WorldCapsule w{Vector3d(1, 0, 0), Vector3d(1, 0, 1), 0.05};
      set(w, v);
      bare_guard().clip(q, q, {{w}});
    };
  };
  const auto joint0 = [&q](double v) {
    VectorXd bad = q;
    bad(0) = v;
    return bad;
  };
  const auto direction = [](double v) { return v == 0.0 ? Vector3d::Zero().eval() : Vector3d(v, 0, 1); };
  struct Input {
    std::string name;  // the error names it
    std::vector<double> bad;
    Set use;
  };
  const std::vector<Input> inputs = {
      {"GuardParams.path_tolerance", not_positive, params([](GuardParams& p, double v) { p.path_tolerance = v; })},
      {"GuardParams.least_samples", {0}, params([](GuardParams& p, double v) { p.least_samples = int(v); })},
      {"GuardParams.bisections", {-1}, params([](GuardParams& p, double v) { p.bisections = int(v); })},
      {"GuardParams.approach_gain", not_length, params([](GuardParams& p, double v) { p.approach_gain = v; })},
      {"GuardParams.touch_speed", not_length, params([](GuardParams& p, double v) { p.touch_speed = v; })},
      {"GuardParams.other_clearance", not_length, params([](GuardParams& p, double v) { p.other_clearance = v; })},
      {"GuardParams.swept_spacing", not_positive, params([](GuardParams& p, double v) { p.swept_spacing = v; })},
      {"GuardParams.max_swept_samples", {0},
       params([](GuardParams& p, double v) { p.max_swept_samples = int(v); })},
      {"GuardParams.gripper_clearance", not_length,
       params([](GuardParams& p, double v) { p.gripper_clearance = v; })},
      // 1.5 rad is more than half the range of FR3 joint 4.
      {"GuardParams.joint_limit_margin", {nan, inf, -inf, -0.01, 1.5},
       params([](GuardParams& p, double v) { p.joint_limit_margin = v; })},
      {"the normal n of side", not_direction, side([&](Plane& s, double v) { s.n = direction(v); })},
      {"the offset d of side", not_finite, side([](Plane& s, double v) { s.d = v; })},
      {"the pad_allowance of side", not_finite, side([](Plane& s, double v) { s.pad_allowance = v; })},
      {"the rigid_allowance of side", not_finite, side([](Plane& s, double v) { s.rigid_allowance = v; })},
      {"the origin of link", not_finite, link([](Link& l, double v) { l.origin.translation().x() = v; })},
      {"the origin of link", not_rotation, link([](Link& l, double v) { l.origin.matrix()(0, 0) = v; })},
      {"the axis of link", not_direction, link([&](Link& l, double v) { l.axis = direction(v); })},
      {"link arm lower and upper", {nan, inf, 2.0}, link([](Link& l, double v) { l.lower = v; })},
      {"the parent of link", {-1, 1, 5}, link([](Link& l, double v) { l.parent = int(v); })},
      {"the joint of link", {-2, -5}, link([](Link& l, double v) { l.joint = int(v); })},
      {"link arm lower and upper", {nan, -inf, -2.0}, link([](Link& l, double v) { l.upper = v; })},
      {"point a of capsule", not_finite, model([](ArmModel& m, double v) { m.bodies[0].capsule.a.x() = v; })},
      {"point b of capsule", not_finite, model([](ArmModel& m, double v) { m.bodies[0].capsule.b.x() = v; })},
      {"the radius of capsule", not_length, model([](ArmModel& m, double v) { m.bodies[0].capsule.radius = v; })},
      {"the hull of body", not_finite, model([](ArmModel& m, double v) {
         m.bodies[0].hull = shared_kinematics::PointRows::Zero(1, 3);
         m.bodies[0].hull(0, 0) = v;
       })},
      {"the radius of capsule", not_length, model([](ArmModel& m, double v) { m.self.capsules[0].radius = v; })},
      {"the link of capsule", {-1, 99}, model([](ArmModel& m, double v) { m.bodies[0].capsule.link = int(v); })},
      {"the link of capsule", {-1, 99}, model([](ArmModel& m, double v) { m.self.capsules[0].link = int(v); })},
      {"a capsule index of self pair", {-1, 99}, model([](ArmModel& m, double v) { m.self.pairs[0].a[0] = int(v); })},
      {"a capsule index of self pair", {-1, 99}, model([](ArmModel& m, double v) { m.self.pairs[0].b[0] = int(v); })},
      {"the self-collision clearance", not_length, model([](ArmModel& m, double v) { m.self.clearance = v; })},
      {"the clearance of self pair", not_length, model([](ArmModel& m, double v) { m.self.pairs[0].clearance = v; })},
      {"the base_pose", not_finite, model([](ArmModel& m, double v) { m.base_pose.translation().x() = v; })},
      {"the base_pose", not_rotation, model([](ArmModel& m, double v) { m.base_pose.matrix()(0, 0) = v; })},
      {"point a of a capsule of another body", not_finite, other([](WorldCapsule& w, double v) { w.a.x() = v; })},
      {"point b of a capsule of another body", not_finite, other([](WorldCapsule& w, double v) { w.b.x() = v; })},
      {"the radius of a capsule of another body", not_length,
       other([](WorldCapsule& w, double v) { w.radius = v; })},
      {"the joints", not_finite, [&](double v) { bare_guard().clip(joint0(v), q); }},
      {"the joints", not_finite, [&](double v) { bare_guard().clip(q, joint0(v)); }},
      {"the joints", not_finite, [&](double v) { bare_guard().speed_scale(joint0(v), q, 0.001); }},
      {"the joints", not_finite, [&](double v) { bare_guard().speed_scale(q, joint0(v), 0.001); }},
      {"dt", not_positive, [&](double v) { bare_guard().speed_scale(q, q, v); }},
      {"the joints", not_finite, [&](double v) { bare_guard().distances(joint0(v)); }},
      {"the joints", not_finite, [&](double v) { bare_guard().capsules_at(joint0(v)); }},
      {"the joints", not_finite, [&](double v) { bare_guard().swept_capsules(joint0(v), q); }},
      {"the joints", not_finite, [&](double v) { bare_guard().swept_capsules(q, joint0(v)); }},
  };
  for (const Input& input : inputs)
    for (double v : input.bad) {
      std::string error;
      try {
        input.use(v);
      } catch (const std::invalid_argument& e) {
        error = e.what();
      }
      check(error.find(input.name) != std::string::npos,
            input.name + " = " + str(v) + " gives " + (error.empty() ? "no error" : "the error: " + error));
    }
}

void a_large_finite_direction_gives_a_unit_normal_and_axis() {
  for (const Vector3d& big : {Vector3d(1e308, 0, 0), Vector3d(1e308, 1e308, 0)}) {
    const Vector3d unit = big.stableNormalized();
    const Guard guard(fr3::model(), {{"front", SideKind::kSurface, -big, 1.0, 0.0, 0.0}});
    check((guard.planes().at(0).n + unit).norm() < 1e-12, "the normal of " + str(big.x()) + " is not a unit vector");
    const shared_kinematics::Chain chain({{"base", -1, Eigen::Isometry3d::Identity(), -1, Vector3d::UnitZ()},
                                          {"arm", 0, Eigen::Isometry3d::Identity(), 0, big}});
    check((chain.link(1).axis - unit).norm() < 1e-12, "the axis of " + str(big.x()) + " is not a unit vector");
  }
}

// One joint turns a 1 mm sphere at 0.3 m about z, past a fixed point of another body at the angle 1/32.
void a_strict_path_tolerance_never_lets_a_move_through_another_body() {
  shared_kinematics::ArmModel m;
  const Vector3d z = Vector3d::UnitZ();
  m.chain = shared_kinematics::Chain({{"base", -1, Eigen::Isometry3d::Identity(), -1, z},
                                      {"arm", 0, Eigen::Isometry3d::Identity(), 0, z}});
  m.bodies = {{{"tip", 1, Vector3d(0.3, 0, 0), Vector3d(0.3, 0, 0), 0.001}, shared_kinematics::Role::kRigid, true}};
  const Vector3d point(0.3 * std::cos(1.0 / 32), 0.3 * std::sin(1.0 / 32), 0);
  const std::vector<OtherBody> others = {{{point, point, 0.0}}};
  VectorXd from = VectorXd::Zero(1), to = VectorXd::Ones(1);
  for (double tolerance : {0.001, 1e-12}) {
    GuardParams params;
    params.other_clearance = 0.0;
    params.path_tolerance = tolerance;
    std::string error;
    try {
      const ClipResult r = Guard(m, {}, params).clip(from, to, others);
      check(r.fraction < 1.0 / 32, "path_tolerance " + str(tolerance) + " lets the move reach " + str(r.fraction));
    } catch (const std::invalid_argument& e) {
      error = e.what();
    }
    check(tolerance == 0.001 ? error.empty() : error.find("samples") != std::string::npos,
          "path_tolerance " + str(tolerance) + " gives the error: " + error);
  }
}

// A swept_spacing so small that the sample count overflows an int still gives max_swept_samples steps.
void a_small_swept_spacing_gives_the_most_swept_samples() {
  GuardParams params;
  params.swept_spacing = 1e-300;
  const Guard guard(fr3::model(), {}, params);
  const auto capsules = guard.swept_capsules(VectorXd::Zero(7), VectorXd::Ones(7));
  const std::size_t expected = (params.max_swept_samples + 1) * guard.model().bodies.size();
  check(capsules.size() == expected, str(capsules.size()) + " swept capsules, not " + str(expected));
}

void short_crossing_segments_are_not_parallel() {
  const auto [p, o] = shared_kinematics::closest_points_of_segments(Vector3d(0, 0, 0), Vector3d(0.2, 0, 0),
                                                                    Vector3d(0.1, -2e-6, 0), Vector3d(0.1, 2e-6, 0));
  check((p - o).norm() < 1e-9, "the crossing segments are " + str((p - o).norm()) + " m apart");
}

void a_move_away_from_the_nearest_capsule_of_another_body_goes_through() {
  const Guard guard = one_joint_guard(Vector3d(0.3, 0, 0), Vector3d(0.3, 0, 0), 0.01);
  // Clearance 0.04 m to the first capsule and 0.01 m to the second; the move takes the second to 0.02 m.
  const OtherBody other = {{Vector3d(0.3, 0, 0.05), Vector3d(0.3, 0, 0.05), 0.0},
                           {Vector3d(0.3, -0.02, 0), Vector3d(0.3, -0.02, 0), 0.0}};
  const VectorXd from = VectorXd::Zero(1), to = VectorXd::Constant(1, 0.033);
  const ClipResult r = guard.clip(from, to, {other});
  check(r.fraction == 1.0 && r.others_bound.empty(), "the move away stops at " + str(r.fraction));
}

void speed_scale_holds_the_fastest_end_of_a_part_parallel_to_another_body() {
  const Guard guard = one_joint_guard(Vector3d(0, 0, 0), Vector3d(0.1, 0, 0), 0.01);
  const OtherBody other = {{Vector3d(0, 0.071, 0), Vector3d(0.1, 0.071, 0), 0.01}};
  const double dt = 0.001;
  // The far end moves toward the other body at 0.1 m/s; 1 mm to its floor allows 0.002 m/s.
  const auto s = guard.speed_scale(VectorXd::Zero(1), VectorXd::Constant(1, dt), dt, {other});
  check(std::abs(s.s - 0.02) < 1e-6, "the step keeps scale " + str(s.s));
}

void speed_scale_lets_a_part_leave_another_body_whose_axis_it_crosses() {
  const Guard guard = one_joint_guard(Vector3d(0.3, 0, 0), Vector3d(0.3, 0, 0), 0.01);
  const OtherBody other = {{Vector3d(0.3, 0, 0), Vector3d(0.3, 0, 0), 0.01}};
  const double dt = 0.001;
  const auto s = guard.speed_scale(VectorXd::Zero(1), VectorXd::Constant(1, dt), dt, {other});
  check(s.s == 1.0, "the step keeps scale " + str(s.s));
}

void speed_scale_holds_the_fastest_point_where_a_part_overlaps_a_shorter_parallel_body() {
  const Guard guard = one_joint_guard(Vector3d(0, 0, 0), Vector3d(0.3, 0, 0), 0.01);
  const OtherBody other = {{Vector3d(0.06, 0.071, 0), Vector3d(0.24, 0.071, 0), 0.01}};
  const double dt = 0.001;
  // The point at x = 0.24 m moves toward the other body at 0.24 m/s; 1 mm to its floor allows 0.002 m/s.
  const auto s = guard.speed_scale(VectorXd::Zero(1), VectorXd::Constant(1, dt), dt, {other});
  check(std::abs(s.s - 0.002 / 0.24) < 1e-6, "the step keeps scale " + str(s.s));
}

void speed_scale_lets_a_part_inside_the_clearance_of_another_body_move_back_out() {
  const Guard guard = one_joint_guard(Vector3d(0.3, 0, 0), Vector3d(0.3, 0, 0), 0.01);
  // Clearance 0.01 m to the near capsule; a step of +q leaves it and nears the far capsule.
  const OtherBody other = {{Vector3d(0.34, 0.04, 0), Vector3d(0.34, 0.04, 0), 0.0},
                           {Vector3d(0.3, -0.02, 0), Vector3d(0.3, -0.02, 0), 0.0}};
  const VectorXd q = VectorXd::Zero(1);
  const ClipResult r = guard.clip(q, VectorXd::Constant(1, 0.5), {other});
  check(r.fraction == 1.0 && r.others_bound.empty(), "clip stops the move out at " + str(r.fraction));
  const double dt = 0.001;
  // The far capsule is 0.0366 m above the floor of 0.01 m and the part nears it at 0.3 / sqrt(2) m/s.
  const double expected = 2.0 * (0.04 * std::sqrt(2.0) - 0.01 - 0.01) / (0.3 / std::sqrt(2.0));
  const auto out = guard.speed_scale(q, VectorXd::Constant(1, dt), dt, {other});
  check(std::abs(out.s - expected) < 1e-6, "the move out keeps scale " + str(out.s));
  const auto in = guard.speed_scale(q, VectorXd::Constant(1, -dt), dt, {other});
  check(in.s == 0.0 && in.slowest == "other:0", "the move deeper in keeps scale " + str(in.s));
}

// ---- Hulls -------------------------------------------------------------------------------------------------

using fr3::gripper_of;
using fr3::model_with_gripper_hull;

// The least n . x + d over the hull corners of the gripper at q, in the rig frame, and the corner that gives it.
std::pair<double, Vector3d> lowest_corner(const Guard& guard, const VectorXd& q, const Plane& side) {
  const auto& body = gripper_of(guard);
  const Eigen::Isometry3d to_rig = guard.model().base_pose * guard.model().chain.frames(q)[body.capsule.link];
  std::pair<double, Vector3d> lowest{std::numeric_limits<double>::infinity(), Vector3d::Zero()};
  for (Eigen::Index k = 0; k < body.hull.rows(); ++k) {
    const Vector3d p = to_rig * Vector3d(body.hull.row(k).transpose());
    if (side.n.dot(p) + side.d < lowest.first) lowest = {side.n.dot(p) + side.d, p};
  }
  return lowest;
}

// The distance of a gripper row at q is that of the lowest corner, and its gradient the derivative of that distance.
void check_gripper_row(const Guard& guard, const VectorXd& q, const shared_kinematics::PlaneDistance& row) {
  const Plane& side = *std::find_if(guard.planes().begin(), guard.planes().end(),
                                    [&](const Plane& p) { return p.name == row.side; });
  check(std::abs(row.distance - lowest_corner(guard, q, side).first) < 1e-12,
        "the " + side.name + " distance is not that of the lowest corner");
  for (int j = 0; j < 7; ++j) {
    VectorXd e = VectorXd::Zero(7);
    e(j) = 1e-6;
    const double numeric = (lowest_corner(guard, q + e, side).first - lowest_corner(guard, q - e, side).first) / 2e-6;
    check(std::abs(row.gradient(j) - numeric) < 1e-6,
          "the gradient " + str(row.gradient(j)) + " of joint " + std::to_string(j) + " is not " + str(numeric));
  }
}

// distances and check_values give the lowest corner, and the gradient of its distance; with the flange down, the corner
// is 45 mm above the capsule.
void the_plane_distance_of_a_part_with_a_hull_is_that_of_its_lowest_corner() {
  const Guard guard(model_with_gripper_hull(), fr3::box());
  const std::size_t pairs = guard.model().self.pairs.size();
  std::mt19937 rng(11);
  for (int trial = 0; trial < 200; ++trial) {
    const VectorXd q = fr3::random_q(rng);
    const auto rows = guard.distances(q).planes;
    const std::vector<double> values = guard.check_values(q);
    for (std::size_t k = 0; k < rows.size(); ++k) check(values[pairs + k] == rows[k].distance, "check_values differs");
    for (const auto& row : rows)
      if (row.body == "gripper") check_gripper_row(guard, q, row);
  }
  const Guard capsule(fr3::model(), fr3::box());
  const auto gripper_to_desk = [](const Guard& g) {
    for (const auto& row : g.distances(fr3::low()).planes)
      if (row.body == "gripper" && row.side == "desk") return row.distance;
    throw std::logic_error("no gripper row");
  };
  check(std::abs(gripper_to_desk(guard) - gripper_to_desk(capsule) - 0.045) < 1e-9,
        "the hull is not 45 mm above the capsule with the flange down");
}

// A move down from low() stops with the lowest hull corner of the gripper at its floor.
void clip_stops_a_part_with_a_hull_at_its_lowest_corner() {
  const double margin = 0.005;
  const shared_kinematics::ArmModel only_gripper = model_with_gripper_hull(true);
  const Guard at_rest(only_gripper);
  const double below = lowest_corner(at_rest, fr3::low(), plane("z", Vector3d::UnitZ(), Vector3d::Zero())).first;
  const Plane desk = plane("desk", Vector3d::UnitZ(), Vector3d(0, 0, below - 0.03), 0.0, margin);
  const Guard guard(only_gripper, {desk});
  const VectorXd to = move_pad(guard, fr3::low(), Vector3d(0, 0, -0.06), VectorXd::Zero(7));
  const ClipResult r = guard.clip(fr3::low(), to);
  check(r.bound_sides == std::vector<std::string>{"desk"}, "the desk does not bind");
  const double at_stop = lowest_corner(guard, fr3::low() + r.fraction * (to - fr3::low()), desk).first - margin;
  check(at_stop >= 0 && at_stop <= 0.001, "the lowest corner stops " + str(at_stop * 1e3) + " mm from the floor");
}

// Each hull corner of the gripper approaches a wall at most k times its distance to the floor, and one moves at it.
void speed_scale_holds_each_hull_corner_to_its_distance_to_the_floor() {
  const VectorXd low = fr3::low();
  const double margin = 0.005, dt = 0.001;
  const Plane front = plane("front", Vector3d(-1, 0, 0), pad_at(bare_guard(), low) + Vector3d(0.12, 0, 0), 0, margin);
  const Guard guard(model_with_gripper_hull(true), {front});
  const VectorXd dq = move_pad(guard, low, Vector3d(0.5 * dt, 0, 0), VectorXd::Zero(7)) - low;
  const auto s = guard.speed_scale(low, dq, dt);
  check(s.slowest == std::optional<std::string>("front") && s.s < 1.0, "the wall does not slow the step");
  const auto& body = gripper_of(guard);
  const auto f = guard.model().chain.frames(low);
  double worst = -std::numeric_limits<double>::infinity();
  for (Eigen::Index k = 0; k < body.hull.rows(); ++k) {
    const Vector3d p = f[body.capsule.link] * Vector3d(body.hull.row(k).transpose());
    const double to_floor = front.n.dot(p) + front.d - margin;
    const double approach = -s.s * front.n.dot(guard.model().chain.point_velocity(f, body.capsule.link, p, dq)) / dt;
    worst = std::max(worst, approach - guard.params().approach_gain * to_floor);
  }
  check(std::abs(worst) <= 1e-9, "the fastest corner moves " + str(worst) + " m/s past k times its distance");
}

void a_hull_corner_outside_its_capsule_is_refused() {
  for (const Vector3d& corner : {Vector3d(0.05, 0.0, 0.05), Vector3d(0.0, 0.0, 0.16)}) {
    shared_kinematics::ArmModel m = model_with_gripper_hull();
    for (auto& body : m.bodies)
      if (body.capsule.name == "gripper") body.hull.row(0) = corner.transpose();
    bool refused = false;
    try {
      Guard{m};
    } catch (const std::invalid_argument&) {
      refused = true;
    }
    check(refused, "the guard takes the hull corner " + str(corner.x()) + " " + str(corner.z()));
  }
}

}  // namespace

// ---- Scratch calls -----------------------------------------------------------------------------------------

// The guard of fr3::box() with side names too long for the small-string buffer, so a copy of a name allocates.
Guard guard_with_long_side_names() {
  std::vector<Plane> planes = fr3::box();
  for (Plane& plane : planes) plane.name = "the " + plane.name + " side of the workspace box";
  return Guard(fr3::model(), planes);
}

// The poses, steps and other bodies of the Scratch tests: arm B 1.1 m away, facing A, at random poses.
struct ScratchCase {
  positronic_franka::Vector7d q, dq;
  std::vector<OtherBody> others;
};

std::vector<ScratchCase> scratch_cases(int count, int others) {
  Eigen::Isometry3d b_pose = Eigen::Isometry3d::Identity();
  b_pose.translation() = Vector3d(1.1, 0.1, 0);
  b_pose.linear() = Eigen::AngleAxisd(M_PI, Vector3d::UnitZ()).toRotationMatrix();
  const Guard b(fr3::model(b_pose));
  std::mt19937 rng(7);
  std::uniform_real_distribution<double> u(-0.002, 0.002);
  std::vector<ScratchCase> cases(count);
  for (ScratchCase& c : cases) {
    c.q = fr3::random_q(rng);
    for (int j = 0; j < 7; ++j) c.dq(j) = u(rng);
    for (int k = 0; k < others; ++k) c.others.push_back(b.capsules_at(fr3::random_q(rng)));
  }
  return cases;
}

// After a first call, each Scratch call with the same scratch, outputs and count of other bodies takes no heap memory:
// with a fixed-size joint vector, with long side names, and with another body.
void a_scratch_call_after_the_first_takes_no_heap_memory() {
  const Guard guard = guard_with_long_side_names();
  const shared_kinematics::Chain& chain = guard.model().chain;
  for (int others : {0, 1}) {
    const std::vector<ScratchCase> cases = scratch_cases(200, others);
    Guard::Scratch scratch;
    shared_kinematics::Distances rows;
    std::vector<double> values;
    shared_kinematics::Frames frames;
    std::vector<std::pair<Vector3d, Vector3d>> motions;
    const auto call = [&](const ScratchCase& c) {
      guard.distances(c.q, scratch, rows, c.others);
      guard.check_values(c.q, scratch, values, c.others);
      guard.speed_scale(c.q, c.dq, 0.001, scratch, c.others);
      for (int k = 0; k < static_cast<int>(guard.model().self.pairs.size()); ++k) guard.self_pair_limit(k);
      chain.check_joints(c.q);
      chain.frames(c.q, frames);
      chain.link_motions(frames, c.dq, motions);
    };
    call(cases.front());
    const long before = heap_allocations;
    for (const ScratchCase& c : cases) call(c);
    const long made = heap_allocations - before;
    check(made == 0, std::to_string(cases.size()) + " rounds of Scratch calls with " + std::to_string(others) +
                         " other bodies make " + std::to_string(made) + " heap allocations");
  }
}

// After a first call with each guard, a Scratch call takes no heap memory when a count of rows falls and rises again
// to no more than before: the count of other bodies, or the count of plane rows when one scratch and one Distances
// pass from a guard with sides to a guard with none and back.
void a_scratch_call_takes_no_heap_memory_when_a_count_of_rows_falls_and_rises() {
  const Guard boxed = guard_with_long_side_names(), bare(fr3::model());
  struct Call {
    const Guard* guard;
    int others;
  };
  const std::vector<std::vector<Call>> orders = {
      {{&boxed, 1}, {&boxed, 0}, {&boxed, 1}},
      {{&boxed, 2}, {&boxed, 1}, {&boxed, 2}},
      {{&boxed, 2}, {&boxed, 0}, {&boxed, 1}, {&boxed, 2}},
      {{&boxed, 0}, {&bare, 0}, {&boxed, 0}, {&bare, 0}, {&boxed, 0}},
      {{&boxed, 2}, {&bare, 0}, {&boxed, 1}, {&bare, 2}, {&boxed, 2}},
  };
  for (const std::vector<Call>& order : orders) {
    const std::vector<ScratchCase> cases = scratch_cases(order.size(), 2);
    Guard::Scratch scratch;
    shared_kinematics::Distances rows;
    std::vector<double> values;
    const auto call = [&](const ScratchCase& c, const Call& at) {
      const std::vector<OtherBody> some(c.others.begin(), c.others.begin() + at.others);  // made before the count
      const long before = heap_allocations;
      at.guard->distances(c.q, scratch, rows, some);
      at.guard->check_values(c.q, scratch, values, some);
      at.guard->speed_scale(c.q, c.dq, 0.001, scratch, some);
      return heap_allocations - before;
    };
    for (const Guard* guard : {&boxed, &bare})
      for (const Call& at : order)
        if (at.guard == guard) {
          call(cases.front(), at);
          break;
        }
    std::string text;
    long made = 0;
    for (std::size_t n = 0; n < order.size(); ++n) {
      made += call(cases[n], order[n]);
      text += std::string(n ? " -> " : "") + (order[n].guard == &boxed ? "boxed " : "bare ") +
              std::to_string(order[n].others);
    }
    check(made == 0, "Scratch calls with " + text + " other bodies make " + std::to_string(made) + " heap allocations");
  }
}

// Whether the rows of two distances calls are the same to the bit.
bool same_rows(const shared_kinematics::Distances& a, const shared_kinematics::Distances& b) {
  if (a.pairs.size() != b.pairs.size() || a.planes.size() != b.planes.size() || a.others.size() != b.others.size())
    return false;
  for (std::size_t k = 0; k < a.pairs.size(); ++k)
    if (a.pairs[k].pair != b.pairs[k].pair || a.pairs[k].clearance != b.pairs[k].clearance ||
        a.pairs[k].gradient != b.pairs[k].gradient)
      return false;
  for (std::size_t k = 0; k < a.planes.size(); ++k)
    if (a.planes[k].side != b.planes[k].side || a.planes[k].body != b.planes[k].body ||
        a.planes[k].distance != b.planes[k].distance || a.planes[k].floor != b.planes[k].floor ||
        a.planes[k].gradient != b.planes[k].gradient)
      return false;
  for (std::size_t k = 0; k < a.others.size(); ++k)
    if (a.others[k].other != b.others[k].other || a.others[k].body != b.others[k].body ||
        a.others[k].clearance != b.others[k].clearance || a.others[k].gradient != b.others[k].gradient)
      return false;
  return true;
}

// Checks each Scratch call of `guard` at case `c` against its value call.
void check_scratch_calls_at(const Guard& guard, const ScratchCase& c, Guard::Scratch& scratch,
                            shared_kinematics::Distances& rows, std::vector<double>& values) {
  guard.distances(c.q, scratch, rows, c.others);
  check(same_rows(rows, guard.distances(c.q, c.others)), "distances differs");
  guard.check_values(c.q, scratch, values, c.others);
  check(values == guard.check_values(c.q, c.others), "check_values differs");
  const shared_kinematics::ScaleResult scale = guard.speed_scale(c.q, c.dq, 0.001, c.others);
  const shared_kinematics::ScaleBound bound = guard.speed_scale(c.q, c.dq, 0.001, scratch, c.others);
  const std::optional<std::string> slowest =
      bound.slowest ? std::optional<std::string>(guard.name_of(*bound.slowest)) : std::nullopt;
  check(bound.s == scale.s && slowest == scale.slowest, "speed_scale differs");
}

// A Scratch call gives each bit of its value call, with one scratch that passes between guards and other-body counts.
void a_scratch_call_gives_the_bits_of_its_value_call() {
  const Guard boxed = guard_with_long_side_names(), bare(fr3::model());
  Guard::Scratch scratch;
  shared_kinematics::Distances rows;
  std::vector<double> values;
  int round = 0;
  for (int others : {1, 0, 2})
    for (const ScratchCase& c : scratch_cases(100, others))
      check_scratch_calls_at(++round % 3 == 0 ? bare : boxed, c, scratch, rows, values);
}

// After a first call, a Scratch call of a guard with a hull takes no heap memory and gives the bits of its value call.
void a_scratch_call_with_a_hull_takes_no_heap_memory() {
  const Guard guard(model_with_gripper_hull(), fr3::box());
  const std::vector<ScratchCase> cases = scratch_cases(100, 1);
  Guard::Scratch scratch;
  shared_kinematics::Distances rows;
  std::vector<double> values;
  const auto call = [&](const ScratchCase& c) {
    guard.distances(c.q, scratch, rows, c.others);
    guard.check_values(c.q, scratch, values, c.others);
    guard.speed_scale(c.q, c.dq, 0.001, scratch, c.others);
  };
  call(cases.front());
  const long before = heap_allocations;
  for (const ScratchCase& c : cases) call(c);
  const long made = heap_allocations - before;
  check(made == 0, "Scratch calls with a hull make " + std::to_string(made) + " heap allocations");
  for (const ScratchCase& c : cases) check_scratch_calls_at(guard, c, scratch, rows, values);
}

int main() {
  const std::vector<std::pair<const char*, std::function<void()>>> tests = {
      {"the_chain_frames_match_the_fr3_dh_frames_within_0_5_mm", the_chain_frames_match_the_fr3_dh_frames_within_0_5_mm},
      {"the_point_velocity_and_jacobian_are_the_derivative_of_the_point_position",
       the_point_velocity_and_jacobian_are_the_derivative_of_the_point_position},
      {"the_self_clearances_and_rate_bounds_equal_those_of_32", the_self_clearances_and_rate_bounds_equal_those_of_32},
      {"a_self_clearance_changes_by_at_most_the_rate_bounds_times_the_joint_motion",
       a_self_clearance_changes_by_at_most_the_rate_bounds_times_the_joint_motion},
      {"a_clip_at_the_self_pairs_ends_where_the_walk_with_every_look_ends",
       a_clip_at_the_self_pairs_ends_where_the_walk_with_every_look_ends},
      {"a_self_pair_that_turns_out_of_parallel_still_stops_the_move",
       a_self_pair_that_turns_out_of_parallel_still_stops_the_move},
      {"with_no_box_clip_equals_the_walk_of_32_on_synthetic_moves",
       with_no_box_clip_equals_the_walk_of_32_on_synthetic_moves},
      {"with_no_box_clip_equals_the_walk_of_32_on_the_recorded_replay",
       with_no_box_clip_equals_the_walk_of_32_on_the_recorded_replay},
      {"with_no_box_and_no_other_body_speed_scale_is_one_and_clip_keeps_the_self_pairs_only",
       with_no_box_and_no_other_body_speed_scale_is_one_and_clip_keeps_the_self_pairs_only},
      {"a_target_past_a_wall_stops_within_1_mm_of_the_floor_in_true_fk",
       a_target_past_a_wall_stops_within_1_mm_of_the_floor_in_true_fk},
      {"a_point_past_a_floor_can_move_back_in_only", a_point_past_a_floor_can_move_back_in_only},
      {"a_check_past_its_floor_that_no_move_changes_does_not_stop_a_move",
       a_check_past_its_floor_that_no_move_changes_does_not_stop_a_move},
      {"the_slide_keeps_the_motion_along_a_side", the_slide_keeps_the_motion_along_a_side},
      {"a_corner_of_two_sides_binds_both", a_corner_of_two_sides_binds_both},
      {"a_target_past_a_joint_limit_stops_the_margin_inside_it", a_target_past_a_joint_limit_stops_the_margin_inside_it},
      {"a_target_inside_the_joint_limit_margin_is_not_changed", a_target_inside_the_joint_limit_margin_is_not_changed},
      {"a_joint_past_its_limit_can_move_back_in_only", a_joint_past_its_limit_can_move_back_in_only},
      {"range_part_is_the_part_of_a_move_inside_the_clip_range", range_part_is_the_part_of_a_move_inside_the_clip_range},
      {"clip_and_range_part_take_range_from_on_the_inset_range", clip_and_range_part_take_range_from_on_the_inset_range},
      {"a_move_that_crosses_the_other_arms_committed_move_stops_before_it",
       a_move_that_crosses_the_other_arms_committed_move_stops_before_it},
      {"speed_scale_is_one_far_from_all_sides", speed_scale_is_one_far_from_all_sides},
      {"speed_scale_keeps_the_step_direction_and_obeys_a3", speed_scale_keeps_the_step_direction_and_obeys_a3},
      {"speed_scale_obeys_a3b_for_a_pad_at_the_desk", speed_scale_obeys_a3b_for_a_pad_at_the_desk},
      {"a_self_pair_outside_the_fr3_table_tests_parallel_axes_by_angle",
       a_self_pair_outside_the_fr3_table_tests_parallel_axes_by_angle},
      {"short_crossing_segments_are_not_parallel", short_crossing_segments_are_not_parallel},
      {"a_strict_path_tolerance_never_lets_a_move_through_another_body",
       a_strict_path_tolerance_never_lets_a_move_through_another_body},
      {"a_small_swept_spacing_gives_the_most_swept_samples", a_small_swept_spacing_gives_the_most_swept_samples},
      {"a_large_finite_direction_gives_a_unit_normal_and_axis", a_large_finite_direction_gives_a_unit_normal_and_axis},
      {"check_values_are_the_values_of_distances_in_their_order",
       check_values_are_the_values_of_distances_in_their_order},
      {"a_self_pair_check_is_the_least_clearance_of_its_capsule_pairs",
       a_self_pair_check_is_the_least_clearance_of_its_capsule_pairs},
      {"self_pair_limit_gives_the_limit_of_each_self_pair",
       self_pair_limit_gives_the_limit_of_each_self_pair},
      {"a_self_pair_with_its_own_clearance_keeps_it", a_self_pair_with_its_own_clearance_keeps_it},
      {"each_numeric_input_refuses_a_value_with_no_meaning", each_numeric_input_refuses_a_value_with_no_meaning},
      {"a_negative_least_clearance_is_refused", a_negative_least_clearance_is_refused},
      {"a_joint_axis_that_is_not_finite_is_refused", a_joint_axis_that_is_not_finite_is_refused},
      {"a_move_away_from_the_nearest_capsule_of_another_body_goes_through",
       a_move_away_from_the_nearest_capsule_of_another_body_goes_through},
      {"speed_scale_holds_the_fastest_end_of_a_part_parallel_to_another_body",
       speed_scale_holds_the_fastest_end_of_a_part_parallel_to_another_body},
      {"speed_scale_lets_a_part_leave_another_body_whose_axis_it_crosses",
       speed_scale_lets_a_part_leave_another_body_whose_axis_it_crosses},
      {"speed_scale_lets_a_part_inside_the_clearance_of_another_body_move_back_out",
       speed_scale_lets_a_part_inside_the_clearance_of_another_body_move_back_out},
      {"speed_scale_holds_the_fastest_point_where_a_part_overlaps_a_shorter_parallel_body",
       speed_scale_holds_the_fastest_point_where_a_part_overlaps_a_shorter_parallel_body},
      {"speed_scale_slows_a_part_that_approaches_another_body",
       speed_scale_slows_a_part_that_approaches_another_body},
      {"speed_scale_stops_a_part_past_a_side_at_a_subnormal_scale",
       speed_scale_stops_a_part_past_a_side_at_a_subnormal_scale},
      {"a_scratch_call_after_the_first_takes_no_heap_memory", a_scratch_call_after_the_first_takes_no_heap_memory},
      {"a_scratch_call_takes_no_heap_memory_when_a_count_of_rows_falls_and_rises",
       a_scratch_call_takes_no_heap_memory_when_a_count_of_rows_falls_and_rises},
      {"a_scratch_call_gives_the_bits_of_its_value_call", a_scratch_call_gives_the_bits_of_its_value_call},
      {"the_plane_distance_of_a_part_with_a_hull_is_that_of_its_lowest_corner",
       the_plane_distance_of_a_part_with_a_hull_is_that_of_its_lowest_corner},
      {"clip_stops_a_part_with_a_hull_at_its_lowest_corner", clip_stops_a_part_with_a_hull_at_its_lowest_corner},
      {"speed_scale_holds_each_hull_corner_to_its_distance_to_the_floor",
       speed_scale_holds_each_hull_corner_to_its_distance_to_the_floor},
      {"a_hull_corner_outside_its_capsule_is_refused", a_hull_corner_outside_its_capsule_is_refused},
      {"a_scratch_call_with_a_hull_takes_no_heap_memory", a_scratch_call_with_a_hull_takes_no_heap_memory},
  };
  int failed = 0, skipped = 0;
  for (const auto& [name, test] : tests) {
    try {
      test();
      std::cout << "PASS " << name << "\n";
    } catch (const Skip&) {
      std::cout << "SKIP " << name << "\n";
      ++skipped;
    } catch (const Failure& f) {
      std::cout << "FAIL " << name << ": " << f.what << "\n";
      ++failed;
    } catch (const std::exception& e) {
      std::cout << "FAIL " << name << ": " << e.what() << "\n";
      ++failed;
    }
  }
  std::cout << tests.size() - failed - skipped << " passed, " << failed << " failed, " << skipped << " skipped\n";
  return failed == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
