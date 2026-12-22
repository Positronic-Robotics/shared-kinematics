// Checks the ReachSolver of include/shared_kinematics/reach.hpp on the FR3 model of tests/fr3_fixture.hpp, against the
// live-command IK of positronic-franka 0.12.7 (tests/reference/positronic_franka_0_12_7_ik.hpp). Needs only Eigen.

#include <algorithm>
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

#include "fr3_fixture.hpp"
#include "reference/positronic_franka_0_12_7_ik.hpp"
#include "shared_kinematics/shared_kinematics.hpp"

namespace {

namespace pf = positronic_franka_0_12_7;

using Eigen::Isometry3d;
using Eigen::Vector3d;
using Eigen::VectorXd;
using shared_kinematics::ArmModel;
using shared_kinematics::Chain;
using shared_kinematics::Guard;
using shared_kinematics::Link;
using shared_kinematics::Opening;
using shared_kinematics::Plane;
using shared_kinematics::ReachParams;
using shared_kinematics::ReachResult;
using shared_kinematics::ReachSolver;
using shared_kinematics::ToolModel;

struct Failure {
  std::string what;
};

void check(bool ok, const std::string& what) {
  if (!ok) throw Failure{what};
}

std::string str(double x) {
  std::ostringstream out;
  out << x;
  return out.str();
}

constexpr double kInf = std::numeric_limits<double>::infinity();

// The FR3 chain with joint 4 at or below -0.7 rad: the joint box of the live IK of positronic-franka.
Chain ik_chain() {
  std::vector<Link> links = fr3::chain().links();
  for (Link& link : links)
    if (link.joint >= 0) link.upper = pf::IK_JOINT_UPPER_LIMITS[static_cast<std::size_t>(link.joint)];
  return Chain(links);
}

ArmModel ik_model() {
  ArmModel model = fr3::model();
  model.chain = ik_chain();
  return model;
}

VectorXd posture() { return Eigen::Map<const pf::Vector7d>(pf::IK_POSTURE_JOINTS.data()); }

// The parameters of the live IK of positronic-franka 0.12.7.
ReachParams franka_params() {
  ReachParams p;
  p.window = pf::IK_MAX_JOINT_STEP;
  p.posture = posture();
  p.posture_pull = pf::IK_POSTURE_PULL_PER_COMMAND;
  return p;
}

ReachSolver fr3_solver(const std::vector<Plane>& planes = {}, ReachParams params = franka_params()) {
  return ReachSolver(Guard(ik_model(), planes), fr3::kFlange, Isometry3d::Identity(), std::move(params));
}

// The pose (tx, ty, tz, qw, qx, qy, qz) as the solver takes it: the rotation of the normalized quaternion.
Isometry3d pose_of(const pf::Vector7d& wxyz) {
  Isometry3d t = Isometry3d::Identity();
  t.translation() = wxyz.head<3>();
  t.linear() = Eigen::Quaterniond(wxyz(3), wxyz(4), wxyz(5), wxyz(6)).normalized().toRotationMatrix();
  return t;
}

pf::Vector7d flange_wxyz(const VectorXd& q) { return pf::pose_wxyz(pf::fr3_flange(q).pose); }

VectorXd clamp_to(const VectorXd& q, const Chain& chain) {
  return q.cwiseMax(chain.lower_limits()).cwiseMin(chain.upper_limits());
}

Vector3d random_unit(std::mt19937& rng) {
  std::normal_distribution<double> n(0.0, 1.0);
  return Vector3d(n(rng), n(rng), n(rng)).normalized();
}

struct Case {
  VectorXd q_ref;
  pf::Vector7d target;
};

// q_ref near the posture of the live IK, or anywhere in the FR3 limits (joint 4 can start above its IK bound).
// The targets: a pose near q_ref, a pose of joints up to about 2 rad away, and a pose up to 1.2 m out and 1 rad turned.
std::vector<Case> franka_cases(unsigned seed, int count) {
  std::mt19937 rng(seed);
  std::normal_distribution<double> n(0.0, 1.0);
  std::uniform_real_distribution<double> u(0.0, 1.0);
  const Chain chain = ik_chain();
  std::vector<Case> cases;
  for (int i = 0; i < count; ++i) {
    VectorXd q_ref = i % 10 == 0 ? fr3::random_q(rng) : clamp_to(posture() + 0.4 * VectorXd::NullaryExpr(7, [&] {
                                                          return n(rng);
                                                        }),
                                                        chain);
    const VectorXd noise = VectorXd::NullaryExpr(7, [&] { return n(rng); });
    pf::Vector7d target;
    if (i % 3 == 0) {
      target = flange_wxyz(q_ref + 0.15 * noise);
    } else if (i % 3 == 1) {
      target = flange_wxyz(q_ref + 0.8 * noise);
    } else {
      Isometry3d t(pf::fr3_flange(q_ref).pose);
      t.translation() += (0.3 + 0.9 * u(rng)) * random_unit(rng);
      t.linear() = Eigen::AngleAxisd(u(rng), random_unit(rng)).toRotationMatrix() * t.linear();
      target = pf::pose_wxyz(t.matrix());
    }
    cases.push_back({q_ref, target});
  }
  return cases;
}

// Each joint of q stays within `window` of q_ref, and inside the joint range; a joint of q_ref more than `window`
// past its range moves `window` back toward it.
void check_in_window(const VectorXd& q, const VectorXd& q_ref, double window, const Chain& chain,
                     const std::string& label) {
  check(q.allFinite(), label + ": the joints are not finite");
  for (int j = 0; j < q.size(); ++j) {
    const double lo = chain.lower_limits()(j), hi = chain.upper_limits()(j);
    const std::string joint = label + ", joint " + std::to_string(j) + ": " + str(q(j)) + " from " + str(q_ref(j));
    check(q(j) >= q_ref(j) - window && q(j) <= q_ref(j) + window, joint + " leaves the window");
    if (q_ref(j) - window > hi)
      check(q(j) == q_ref(j) - window, joint + " does not move the window back below its upper limit");
    else if (q_ref(j) + window < lo)
      check(q(j) == q_ref(j) + window, joint + " does not move the window back above its lower limit");
    else
      check(q(j) >= lo && q(j) <= hi, joint + " leaves the joint range");
  }
}

struct Parity {
  int cases = 0, equal = 0, near = 0, stopped = 0;
  double worst_free = 0.0;     // rad, where no floor stops the move
  double worst_stopped = 0.0;  // m, the tool distance where a floor stops the move
};

// The two IKs read the FR3 kinematics from different sources, which agree to about 1e-15. 0.12.7 stops a descent at a
// step below 1e-9 rad or after 60 steps, and toward a target out of reach it converges linearly, so a change of one
// ulp in the kinematics moves its own answer by up to about 3e-7 rad.
constexpr double kNear = 1e-9;
constexpr double kFreeSpread = 1e-6;  // rad

// 0.12.7 clips the move from the start to its answer with the guard, so the solve and that clip give its result.
Parity parity_on(const std::vector<Plane>& planes, unsigned seed, int count) {
  const ReachSolver solver = fr3_solver(planes);
  const double w = pf::IK_MAX_JOINT_STEP;
  Parity p;
  for (const Case& c : franka_cases(seed, count)) {
    const ReachResult r = solver.solve(pose_of(c.target), c.q_ref);
    const shared_kinematics::ClipResult ours = solver.guard().clip(r.start, r.q);
    const VectorXd theirs = pf::solve_pose_ik(pf::fr3_flange, c.target, pf::Vector7d(c.q_ref), w, solver.guard());
    ++p.cases;
    const double difference = (ours.q - theirs).cwiseAbs().maxCoeff();
    p.equal += difference == 0.0 ? 1 : 0;
    p.near += difference <= kNear ? 1 : 0;
    if (ours.fraction == 1.0) {
      p.worst_free = std::max(p.worst_free, difference);
      continue;
    }
    // The walk of the clip stops on a sample grid, so where a floor stops the move, the stop is not continuous.
    ++p.stopped;
    const double tool = (solver.tool_pose(ours.q).translation() - solver.tool_pose(theirs).translation()).norm();
    p.worst_stopped = std::max(p.worst_stopped, tool);
  }
  return p;
}

void report(const std::string& what, const Parity& p) {
  std::cout << "  " << what << ": " << p.cases << " cases, " << p.equal << " bit-equal, " << p.near << " within "
            << kNear << " rad; worst " << p.worst_free << " rad where no floor stops the move; " << p.stopped
            << " stopped by a floor, worst tool distance " << p.worst_stopped << " m\n";
}

void check_parity(const Parity& p, const Guard& guard) {
  check(p.near >= 0.9 * p.cases, "only " + std::to_string(p.near) + " results are within 1e-9 rad of the 0.12.7 IK");
  check(p.worst_free < kFreeSpread, "a result differs from the 0.12.7 IK by " + str(p.worst_free) + " rad");
  check(p.worst_stopped < 2 * guard.params().path_tolerance,
        "a stopped result puts the tool " + str(p.worst_stopped) + " m from that of the 0.12.7 IK");
}

void with_no_box_the_result_equals_the_ik_of_franka_0_12_7_on_a_seeded_corpus() {
  const Parity p = parity_on({}, 41, 600);
  report("no box", p);
  check_parity(p, fr3_solver().guard());
}

void with_a_box_the_result_equals_the_ik_of_franka_0_12_7_on_a_seeded_corpus() {
  const Parity p = parity_on(fr3::box(), 43, 600);
  report("box of 5 sides", p);
  check_parity(p, fr3_solver(fr3::box()).guard());
}

// Joints up to 1.5 rad past each joint limit, or all 0 (the elbow and the wrist straight: a singularity), and a
// target on the tool or anywhere within 5 m at any turn.
void check_a_random_case(const ReachSolver& solver, double window, int i, std::mt19937& rng) {
  std::uniform_real_distribution<double> u(0.0, 1.0);
  const Chain& chain = solver.guard().model().chain;
  VectorXd q_ref(7);
  for (int j = 0; j < 7; ++j) {
    const double lo = chain.lower_limits()(j) - 1.5, hi = chain.upper_limits()(j) + 1.5;
    q_ref(j) = lo + u(rng) * (hi - lo);
  }
  if (i % 25 == 0) q_ref.setZero();
  Isometry3d target = solver.tool_pose(q_ref);
  if (i % 5 != 0) {
    target.translation() = 5.0 * u(rng) * random_unit(rng);
    target.linear() = Eigen::AngleAxisd(M_PI * u(rng), random_unit(rng)).toRotationMatrix();
  }
  const std::string label = "window " + str(window) + ", case " + std::to_string(i);
  const ReachResult r = solver.solve(target, q_ref);
  check_in_window(r.q, q_ref, window, chain, label);
  check(std::isfinite(r.miss_m) && std::isfinite(r.miss_rad), label + ": the miss is not finite");
}

void the_solve_keeps_the_joint_box_for_any_finite_joints_and_target() {
  std::mt19937 rng(5);
  for (double window : {0.0, 0.5, 2.0}) {
    ReachParams params = franka_params();
    params.window = window;
    for (const auto& planes : {std::vector<Plane>{}, fr3::box()}) {
      const ReachSolver solver = fr3_solver(planes, params);
      for (int i = 0; i < 150; ++i) check_a_random_case(solver, window, i, rng);
    }
  }
}

void a_nearby_pose_is_reached_within_0_1_mm_and_0_1_deg() {
  std::mt19937 rng(11);
  std::uniform_real_distribution<double> u(-0.15, 0.15);
  const ReachSolver solver = fr3_solver();
  for (int i = 0; i < 300; ++i) {
    const VectorXd q_target = posture() + VectorXd::NullaryExpr(7, [&] { return u(rng); });
    const ReachResult r = solver.solve(solver.tool_pose(q_target), posture());
    check(r.miss_m < 1e-4 && r.miss_rad < 0.1 * M_PI / 180,
          "miss " + str(r.miss_m * 1e3) + " mm, " + str(r.miss_rad * 180 / M_PI) + " deg");
  }
}

void a_target_out_of_reach_brings_the_tool_nearer_and_reports_the_miss() {
  const ReachSolver solver = fr3_solver();
  Isometry3d target = solver.tool_pose(posture());
  target.translation() += Vector3d(1.5, 0.3, 0.2);
  VectorXd q = posture();
  const double first = (solver.tool_pose(q).translation() - target.translation()).norm();
  double last = first;
  for (int i = 0; i < 20; ++i) {
    const ReachResult r = solver.solve(target, q);
    const Isometry3d at = solver.tool_pose(r.q);
    check(std::abs(r.miss_m - (at.translation() - target.translation()).norm()) < 1e-12, "miss_m is the tool miss");
    check(r.miss_m < first, "solve " + std::to_string(i) + " takes the tool farther than the start");
    last = r.miss_m;
    q = r.q;
  }
  check(last < first - 0.1, "the solves do not bring the tool nearer");
  check(last > 0.5, "the target is out of reach, so a miss stays");
}

void a_higher_rotation_weight_trades_position_miss_for_rotation_miss() {
  Isometry3d target = fr3_solver().tool_pose(posture());
  target.translation() += Vector3d(0.9, 0.0, 0.0);
  target.linear() = Eigen::AngleAxisd(1.2, Vector3d::UnitY()).toRotationMatrix() * target.linear();
  std::vector<ReachResult> results;
  for (double weight : {0.1, 1.0, 10.0}) {
    ReachParams params = franka_params();
    params.rotation_weight = weight;
    params.window = kInf;
    const ReachSolver solver = fr3_solver({}, params);
    VectorXd q = posture();
    for (int i = 0; i < 10; ++i) q = solver.solve(target, q).q;
    results.push_back(solver.solve(target, q));
  }
  check(results[0].miss_rad > results[1].miss_rad && results[1].miss_rad > results[2].miss_rad,
        "the rotation miss does not fall as its weight grows");
  check(results[0].miss_m < results[1].miss_m && results[1].miss_m < results[2].miss_m,
        "the position miss does not grow as the rotation weight grows");
}

// The miss of a small turn, with a zero window, so q is q_ref: no cancellation near 0.
void the_rotation_miss_of_a_small_turn_keeps_its_digits() {
  ReachParams params = franka_params();
  params.window = 0.0;
  const ReachSolver solver = fr3_solver({}, params);
  for (double turn : {1e-5, 1e-7, 1e-9}) {
    Isometry3d target = solver.tool_pose(posture());
    target.linear() = target.linear() * Eigen::AngleAxisd(turn, Vector3d(1, 2, 3).normalized()).toRotationMatrix();
    const ReachResult r = solver.solve(target, posture());
    check(r.q == posture(), "a zero window moved a joint");
    check(std::abs(r.miss_rad - turn) < 1e-14, "the miss of a turn of " + str(turn) + " is " + str(r.miss_rad));
  }
}

// The least distance of the gripper and the pads above their floors at the desk.
double above_desk(const Guard& guard, const VectorXd& q) {
  double least = kInf;
  for (const auto& row : guard.distances(q).planes)
    if (row.side == "desk" && (row.body == "pads" || row.body == "gripper"))
      least = std::min(least, row.distance - row.floor);
  return least;
}

// Targets 0.1 to 0.4 m through the desk: the push holds the gripper above its floor; with no push it goes through.
void the_solve_pushes_the_gripper_away_from_the_desk() {
  ReachParams no_push = franka_params();
  no_push.push_weight = 0.0;
  const ReachSolver pushed = fr3_solver(fr3::box()), unpushed = fr3_solver(fr3::box(), no_push);
  std::mt19937 rng(3);
  std::uniform_real_distribution<double> u(0.0, 1.0);
  int through = 0;
  for (int i = 0; i < 100; ++i) {
    const VectorXd q_ref = fr3::low() + 0.1 * VectorXd::NullaryExpr(7, [&] { return 2 * u(rng) - 1; });
    Isometry3d target = pushed.tool_pose(q_ref);
    target.translation().z() -= 0.1 + 0.3 * u(rng);
    const double with_push = above_desk(pushed.guard(), pushed.solve(target, q_ref).q);
    const double without = above_desk(pushed.guard(), unpushed.solve(target, q_ref).q);
    check(with_push > 0.0, "case " + std::to_string(i) + ": the gripper is " + str(-with_push) + " m past the desk");
    through += without < -0.05 ? 1 : 0;
  }
  check(through >= 50, "with no push, only " + std::to_string(through) + " solves take the gripper 5 cm past the desk");
}

using Sides = std::vector<std::string>;

// Solves for `target` from `q` until the answer rests, as a streamed target does.
ReachResult settled(const ReachSolver& solver, const Isometry3d& target, VectorXd q) {
  for (int i = 0; i < 40; ++i) q = solver.solve(target, q).q;
  return solver.solve(target, q);
}

// The tool pose at low(), moved by `by`.
Isometry3d from_low(const ReachSolver& solver, const Vector3d& by) {
  Isometry3d target = solver.tool_pose(fr3::low());
  target.translation() += by;
  return target;
}

void a_side_that_keeps_the_tool_short_is_named_and_a_reached_target_names_none() {
  const ReachSolver solver = fr3_solver(fr3::box());
  const ReachResult free = settled(solver, from_low(solver, Vector3d::Zero()), fr3::low());
  check(free.miss_m < 1e-3 && free.bound_sides.empty() && !free.self_bound, "a reached target is held");
  const ReachResult below = settled(solver, from_low(solver, {0, 0, -0.15}), fr3::low());
  check(below.miss_m > 0.05, "the desk does not keep the tool short");
  check(below.bound_sides == Sides{"desk"} && !below.self_bound, "not only the desk holds a target below it");
  check(solver.guard().clip(below.start, below.q).q == below.q, "the clip cuts the answer, so the push did not hold it");
  Sides both = settled(solver, from_low(solver, {0, 0.65, -0.15}), fr3::low()).bound_sides;
  std::sort(both.begin(), both.end());
  check(both == Sides{"desk", "left"}, "the desk and the left side do not both hold a target past both");
}

void a_solve_that_starts_at_rest_against_a_side_names_it_in_its_first_step() {
  const ReachSolver full = fr3_solver(fr3::box());
  const Isometry3d below = from_low(full, {0, 0, -0.15});
  const VectorXd rest = settled(full, below, fr3::low()).q;
  ReachParams one_step = franka_params();
  one_step.max_iterations = 1;
  check(fr3_solver(fr3::box(), one_step).solve(below, rest).bound_sides == Sides{"desk"}, "the desk is not named");
}

// A bar turns about its middle, on the line of the floor of "y" and in that of "z". A turn either way takes one end past
// "y", so no step lowers the cost and the solve ends with a step left. No turn moves the bar toward or away from "z".
void a_solve_that_no_step_lowers_names_only_the_side_that_blocks_it() {
  ArmModel bar;
  bar.chain = Chain({{"base", -1, Isometry3d::Identity(), -1, Vector3d::UnitZ()},
                     {"arm", 0, Isometry3d::Identity(), 0, Vector3d::UnitZ()}});
  bar.bodies = {{{"bar", 1, -Vector3d::UnitX(), Vector3d::UnitX(), 0.0}}};
  const auto surface = shared_kinematics::SideKind::kSurface;
  const Guard guard(bar, {{"y", surface, Vector3d::UnitY()}, {"z", surface, Vector3d::UnitZ()}});
  const ReachSolver solver(guard, 1, Isometry3d(Eigen::Translation3d(1, 0, 0)));
  const ReachResult r = solver.solve(solver.tool_pose(VectorXd::Constant(1, 0.1)), VectorXd::Zero(1));
  check(r.miss_m > 0.05, "the bar turns to the target");
  check(r.bound_sides == Sides{"y"}, "not only the side that blocks the turn is named");
}

void a_push_that_moves_the_tool_less_than_the_tolerance_is_no_hold() {
  const ReachSolver solver = fr3_solver(fr3::box());
  const VectorXd low = fr3::low();
  const double to_band = above_desk(solver.guard(), low) - solver.params().plane_push_band;
  const auto down_to = [&](double inside) {
    return settled(solver, from_low(solver, {0, 0, -to_band - inside}), low).bound_sides;
  };
  check(down_to(0.0005).empty(), "a target 0.5 mm inside the push band is held");
  check(down_to(0.003) == Sides{"desk"}, "a target 3 mm inside the push band is not held");
}

void a_target_out_of_reach_and_far_from_the_box_is_not_held() {
  const ReachSolver solver = fr3_solver();
  const ReachResult r = settled(solver, from_low(solver, {0.8, 0, 0.6}), posture());
  check(r.miss_m > 0.1, "the target is in reach");
  check(r.bound_sides.empty() && !r.self_bound, "a target out of reach is held");
}

void the_self_pairs_that_keep_the_tool_short_are_named() {
  const ReachSolver solver = fr3_solver();
  Isometry3d folded = solver.tool_pose(fr3::low());
  folded.translation() << 0.05, 0.0, 0.25;
  const ReachResult r = settled(solver, folded, posture());
  check(r.miss_m > 0.02 && r.self_bound && r.bound_sides.empty(), "the self pairs do not hold a folded target");
  ReachParams no_push = franka_params();
  no_push.push_weight = 0.0;
  check(!settled(fr3_solver({}, no_push), folded, posture()).self_bound, "a solve with no push names a hold");
}

// Each target is one that the full solve reaches, so nothing holds it. The arm starts in the push band of the desk.
void a_solve_that_runs_out_of_steps_on_its_way_to_a_free_target_names_none() {
  const ReachSolver full = fr3_solver(fr3::box());
  const VectorXd start = settled(full, from_low(full, {0, 0, -0.15}), fr3::low()).q;
  std::mt19937 rng(17);
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  int stopped_early = 0;
  for (int i = 0; i < 300; ++i) {
    Isometry3d target = full.tool_pose(start);
    target.translation() += Vector3d(0.15 * u(rng), 0.15 * u(rng), 0.012 + 0.02 * (1 + u(rng)));
    const ReachResult reached = full.solve(target, start);
    if (reached.miss_m > 1e-4 || !reached.bound_sides.empty() || reached.self_bound) continue;
    for (int steps = 1; steps <= 4; ++steps) {
      ReachParams few = franka_params();
      few.max_iterations = steps;
      const ReachResult r = fr3_solver(fr3::box(), few).solve(target, start);
      stopped_early += r.miss_m > 1e-3;
      check(r.bound_sides.empty() && !r.self_bound,
            str(steps) + " steps toward free target " + str(i) + " name a hold, " + str(r.miss_m * 1e3) + " mm short");
    }
  }
  check(stopped_early > 50, "only " + str(stopped_early) + " solves run out of steps");
}

// An arm that measures its own tool 0.3 mm from the tool of the chain.
void a_solve_with_the_tool_of_the_arm_reaches_the_target_by_that_tool() {
  Isometry3d measured = Isometry3d::Identity();
  measured.translation() << 0.0002, -0.0001, 0.0002;
  const Guard guard(fr3::model(), fr3::box());
  const ReachSolver by_chain(guard, fr3::kFlange, Isometry3d::Identity(), franka_params());
  const ReachSolver by_arm(guard, fr3::kFlange, measured, franka_params());
  const auto tool = [&](const VectorXd& q) { return by_arm.tool_state(q); };
  const Isometry3d target = from_low(by_chain, {0.02, 0.03, 0.05});
  const ReachResult r = by_chain.solve(target, fr3::low(), tool);
  check(r.q == by_arm.solve(target, fr3::low()).q, "the solve differs from that of a solver with the tool of the arm");
  check(r.miss_m < 1e-4, "the miss is not that of the tool of the arm");
  check((by_chain.tool_pose(r.q).translation() - target.translation()).norm() > 2e-4, "the solve uses the chain");
}

// The open gripper reaches 28 mm nearer to the desk than the closed one. The target leaves the closed one 2 mm above its
// push band.
void a_closed_gripper_reaches_a_target_that_the_desk_holds_at_every_opening() {
  const ArmModel model = fr3::model_with_gripper_hull(true, {{0.0, {0, 0, -0.014}}, {1.0, {0, 0, 0.014}}});
  const ReachSolver solver(Guard(model, {fr3::box().front()}), fr3::kFlange, Isometry3d::Identity(), franka_params());
  const VectorXd low = fr3::low();
  const auto row = solver.guard().distances(low, {}, 0.0).planes.front();
  const double to_band = row.distance - row.floor - solver.params().plane_push_band;
  const Isometry3d near = from_low(solver, {0, 0, 0.002 - to_band}), past = from_low(solver, {0, 0, -0.05 - to_band});
  const ToolModel tool = [&](const VectorXd& q) { return solver.tool_state(q); };
  const auto at = [&](const Isometry3d& target, const Opening& opening) {
    VectorXd q = low;
    for (int i = 0; i < 40; ++i) q = solver.solve(target, q, opening).q;
    const ReachResult r = solver.solve(target, q, opening);
    check(solver.solve(target, q, tool, opening).q == r.q, "the tool of the arm changes the solve at an opening");
    return r;
  };
  const ReachResult closed = at(near, 0.0);
  check(closed.miss_m < 1e-4 && closed.bound_sides.empty(), "the desk holds the closed gripper");
  for (const Opening& opening : {Opening(), Opening(1.0), Opening(0.0, 1.0), Opening(1.0, 0.0)}) {
    const ReachResult held = at(near, opening);
    check(held.miss_m > 0.02 && held.bound_sides == Sides{"desk"}, "the desk does not hold a gripper that opens");
  }
  check(at(near, {}).q == settled(solver, near, low).q, "a solve with no opening does not hold every opening");
  check(at(past, 0.0).bound_sides == Sides{"desk"}, "the desk does not hold the closed gripper at a target past it");
}

// No null space, so no posture pull.
ReachSolver six_joint_solver(const std::vector<Plane>& planes) {
  return ReachSolver(Guard(fr3::six_joint_model(), planes), fr3::kFlange);
}

void a_six_joint_arm_reaches_a_nearby_pose_and_keeps_the_window() {
  const ReachSolver solver = six_joint_solver({}), boxed = six_joint_solver(fr3::box());
  std::mt19937 rng(13);
  std::uniform_real_distribution<double> u(-0.1, 0.1);
  const VectorXd start = fr3::six_of(fr3::low());
  for (int i = 0; i < 200; ++i) {
    const VectorXd q_target = start + VectorXd::NullaryExpr(6, [&] { return u(rng); });
    const ReachResult r = solver.solve(solver.tool_pose(q_target), start);
    check(r.miss_m < 1e-4 && r.miss_rad < 0.1 * M_PI / 180,
          "miss " + str(r.miss_m * 1e3) + " mm, " + str(r.miss_rad * 180 / M_PI) + " deg");
    Isometry3d far = boxed.tool_pose(start);
    far.translation() += Vector3d(1.0, 0.1 * i / 200.0, 0.2);
    check_in_window(boxed.solve(far, start).q, start, 0.5, boxed.guard().model().chain,
                    "far case " + std::to_string(i));
  }
}

// The box solve of each Gauss-Newton step, on random problems of 3 to 9 variables.
void minimize_on_box_meets_the_optimality_conditions() {
  std::mt19937 rng(7);
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  for (int trial = 0; trial < 700; ++trial) {
    const int n = 3 + trial % 7;
    const Eigen::MatrixXd M = Eigen::MatrixXd::NullaryExpr(n, n, [&] { return u(rng); });
    const Eigen::MatrixXd H = M * M.transpose() + 1e-3 * Eigen::MatrixXd::Identity(n, n);
    const VectorXd g = VectorXd::NullaryExpr(n, [&] { return 3.0 * u(rng); });
    const VectorXd lo = VectorXd::NullaryExpr(n, [&] { return -std::abs(u(rng)); });
    const VectorXd hi = VectorXd::NullaryExpr(n, [&] { return trial % 10 == 0 ? 0.0 : std::abs(u(rng)); });
    const VectorXd d = shared_kinematics::minimize_on_box(H, g, lo, hi);
    const VectorXd grad = H * d + g;
    for (int i = 0; i < n; ++i) {
      check(d(i) >= lo(i) - 1e-12 && d(i) <= hi(i) + 1e-12, "the solution is inside the box");
      const bool at_lower = d(i) <= lo(i) + 1e-12, at_upper = d(i) >= hi(i) - 1e-12;
      const bool stationary =
          (at_lower && grad(i) >= -1e-8) || (at_upper && grad(i) <= 1e-8) || std::abs(grad(i)) < 1e-8;
      check(stationary, "no variable can lower the cost by moving inside the box");
    }
  }
}

void expect_invalid(const std::function<void()>& call, const std::string& what) {
  try {
    call();
  } catch (const std::invalid_argument&) {
    return;
  }
  throw Failure{what + " is not refused"};
}

void each_input_with_no_meaning_is_refused() {
  const ReachSolver solver = fr3_solver();
  const Isometry3d target = solver.tool_pose(posture());
  expect_invalid([&] { solver.solve(target, VectorXd::Zero(6)); }, "6 joints for the FR3");
  VectorXd nan = posture();
  nan(2) = std::nan("");
  expect_invalid([&] { solver.solve(target, nan); }, "a NaN joint");
  Isometry3d skewed = target;
  skewed.matrix()(0, 1) += 0.1;
  expect_invalid([&] { solver.solve(skewed, posture()); }, "a target that is not rigid");
  expect_invalid([&] { solver.solve(target, posture(), 1.5); }, "an opening past open");
  const Guard guard(ik_model());
  expect_invalid([&] { ReachSolver(guard, 99); }, "a tool link that does not exist");
  Isometry3d bad_tool = Isometry3d::Identity();
  bad_tool.matrix()(1, 1) = 2.0;
  expect_invalid([&] { ReachSolver(guard, fr3::kFlange, bad_tool); }, "a tool that is not rigid");
  const std::vector<std::pair<std::string, std::function<void(ReachParams&)>>> bad = {
      {"a negative window", [](ReachParams& p) { p.window = -0.1; }},
      {"a NaN window", [](ReachParams& p) { p.window = std::nan(""); }},
      {"no iteration", [](ReachParams& p) { p.max_iterations = 0; }},
      {"a zero rotation weight", [](ReachParams& p) { p.rotation_weight = 0.0; }},
      {"a negative damping singular value", [](ReachParams& p) { p.damping_singular_value = -1.0; }},
      {"a posture of 6 joints", [](ReachParams& p) { p.posture = VectorXd::Zero(6); }},
      {"a NaN posture", [](ReachParams& p) { p.posture = VectorXd::Constant(7, std::nan("")); }},
      {"a negative posture pull", [](ReachParams& p) { p.posture_pull = -0.1; }},
      {"a negative posture weight", [](ReachParams& p) { p.posture_weight = -0.1; }},
      {"a negative self push band", [](ReachParams& p) { p.self_push_band = -0.01; }},
      {"a negative plane push band", [](ReachParams& p) { p.plane_push_band = -0.01; }},
      {"a negative push weight", [](ReachParams& p) { p.push_weight = -1.0; }},
  };
  for (const auto& [what, change] : bad) {
    ReachParams params;
    change(params);
    expect_invalid([&] { ReachSolver(guard, fr3::kFlange, Isometry3d::Identity(), params); }, what);
  }
}

}  // namespace

int main() {
  const std::vector<std::pair<const char*, std::function<void()>>> tests = {
      {"with_no_box_the_result_equals_the_ik_of_franka_0_12_7_on_a_seeded_corpus",
       with_no_box_the_result_equals_the_ik_of_franka_0_12_7_on_a_seeded_corpus},
      {"with_a_box_the_result_equals_the_ik_of_franka_0_12_7_on_a_seeded_corpus",
       with_a_box_the_result_equals_the_ik_of_franka_0_12_7_on_a_seeded_corpus},
      {"the_solve_keeps_the_joint_box_for_any_finite_joints_and_target",
       the_solve_keeps_the_joint_box_for_any_finite_joints_and_target},
      {"a_nearby_pose_is_reached_within_0_1_mm_and_0_1_deg", a_nearby_pose_is_reached_within_0_1_mm_and_0_1_deg},
      {"a_target_out_of_reach_brings_the_tool_nearer_and_reports_the_miss",
       a_target_out_of_reach_brings_the_tool_nearer_and_reports_the_miss},
      {"a_higher_rotation_weight_trades_position_miss_for_rotation_miss",
       a_higher_rotation_weight_trades_position_miss_for_rotation_miss},
      {"the_rotation_miss_of_a_small_turn_keeps_its_digits", the_rotation_miss_of_a_small_turn_keeps_its_digits},
      {"the_solve_pushes_the_gripper_away_from_the_desk", the_solve_pushes_the_gripper_away_from_the_desk},
      {"a_side_that_keeps_the_tool_short_is_named_and_a_reached_target_names_none",
       a_side_that_keeps_the_tool_short_is_named_and_a_reached_target_names_none},
      {"a_push_that_moves_the_tool_less_than_the_tolerance_is_no_hold",
       a_push_that_moves_the_tool_less_than_the_tolerance_is_no_hold},
      {"a_target_out_of_reach_and_far_from_the_box_is_not_held", a_target_out_of_reach_and_far_from_the_box_is_not_held},
      {"a_solve_with_the_tool_of_the_arm_reaches_the_target_by_that_tool",
       a_solve_with_the_tool_of_the_arm_reaches_the_target_by_that_tool},
      {"a_closed_gripper_reaches_a_target_that_the_desk_holds_at_every_opening",
       a_closed_gripper_reaches_a_target_that_the_desk_holds_at_every_opening},
      {"a_solve_that_starts_at_rest_against_a_side_names_it_in_its_first_step",
       a_solve_that_starts_at_rest_against_a_side_names_it_in_its_first_step},
      {"a_solve_that_no_step_lowers_names_only_the_side_that_blocks_it",
       a_solve_that_no_step_lowers_names_only_the_side_that_blocks_it},
      {"a_solve_that_runs_out_of_steps_on_its_way_to_a_free_target_names_none",
       a_solve_that_runs_out_of_steps_on_its_way_to_a_free_target_names_none},
      {"the_self_pairs_that_keep_the_tool_short_are_named", the_self_pairs_that_keep_the_tool_short_are_named},
      {"a_six_joint_arm_reaches_a_nearby_pose_and_keeps_the_window",
       a_six_joint_arm_reaches_a_nearby_pose_and_keeps_the_window},
      {"minimize_on_box_meets_the_optimality_conditions", minimize_on_box_meets_the_optimality_conditions},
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
  std::cout << tests.size() - failed << " passed, " << failed << " failed\n";
  return failed == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
