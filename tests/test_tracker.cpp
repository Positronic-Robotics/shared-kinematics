// Checks the Tracker of include/shared_kinematics/tracker.hpp on the FR3 model of tests/fr3_fixture.hpp. Needs only
// Eigen.

#include <algorithm>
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

#include "fr3_fixture.hpp"
#include "shared_kinematics/shared_kinematics.hpp"

namespace {

using Eigen::Isometry3d;
using Eigen::Vector3d;
using Eigen::VectorXd;
using shared_kinematics::ArmModel;
using shared_kinematics::Guard;
using shared_kinematics::GuardedStream;
using shared_kinematics::Hold;
using shared_kinematics::JointStream;
using shared_kinematics::JointTarget;
using shared_kinematics::OnMiss;
using shared_kinematics::OtherBody;
using shared_kinematics::Plane;
using shared_kinematics::PoseTarget;
using shared_kinematics::RangeBrake;
using shared_kinematics::RateLimiter;
using shared_kinematics::RateLimits;
using shared_kinematics::StreamTick;
using shared_kinematics::Tracker;
using shared_kinematics::TrackParams;
using shared_kinematics::TrackStep;
using shared_kinematics::WorldCapsule;

struct Failure {
  std::string what;
};

void check(bool ok, const std::string& what) {
  if (!ok) throw Failure{what};
}

constexpr double kDt = 0.01;
constexpr double kSpeed = M_PI;
constexpr double kAccel = 12.0;
// The float error of a speed or a speed change that the caps allow, as a part of the cap.
constexpr double kRounding = 1e-9;

TrackParams yam_like(int joints) {
  TrackParams p;
  p.caps.max_speed = VectorXd::Constant(joints, kSpeed);
  p.caps.max_accel = VectorXd::Constant(joints, kAccel);
  p.caps.max_dt = kDt;
  return p;
}

TrackParams following(int joints) {
  TrackParams p = yam_like(joints);
  p.on_miss = OnMiss::kFollow;
  return p;
}

Tracker tracker(const ArmModel& model, const std::vector<Plane>& planes = {}, TrackParams params = yam_like(0)) {
  if (params.caps.max_speed.size() == 0) params = yam_like(model.chain.joint_count());
  return Tracker(Guard(model, planes), fr3::kFlange, Isometry3d::Identity(), std::move(params));
}

// The fixture box with the desk 8 cm below the arm base, so that link1 stays above it.
std::vector<Plane> low_desk_box() {
  std::vector<Plane> box = fr3::box();
  box[0] = fr3::side("desk", shared_kinematics::SideKind::kSurface, {0, 0, 1}, {0, 0, -0.08}, 0.01);
  return box;
}

bool holds(const TrackStep& s, Hold reason) { return std::find(s.held.begin(), s.held.end(), reason) != s.held.end(); }

using Target = std::function<TrackStep(Tracker&, const VectorXd& q_read)>;

Target pose(const Isometry3d& t) {
  return [t](Tracker& k, const VectorXd& q) { return k.step(PoseTarget{t}, q, kDt); };
}

Target joints(const VectorXd& q_target) {
  return [q_target](Tracker& k, const VectorXd& q) { return k.step(JointTarget{q_target}, q, kDt); };
}

// Each phase streams one target for its ticks. The arm closes `lag` of its gap to the joints sent in each tick.
std::vector<TrackStep> run(Tracker& k, const VectorXd& start, const std::vector<std::pair<Target, int>>& phases,
                           double lag = 1.0) {
  k.reset(start);
  VectorXd read = start;
  std::vector<TrackStep> out;
  for (const auto& [target, ticks] : phases)
    for (int i = 0; i < ticks; ++i) {
      out.push_back(target(k, read));
      read += lag * (out.back().q - read);
    }
  return out;
}

// No joint passes its speed cap, and no joint speed changes faster than its acceleration cap.
void check_caps(const std::vector<TrackStep>& steps, const std::string& what) {
  VectorXd before = VectorXd::Zero(steps.front().dq.size());
  for (std::size_t i = 0; i < steps.size(); ++i) {
    const VectorXd& dq = steps[i].dq;
    check(dq.cwiseAbs().maxCoeff() <= kSpeed * (1 + kRounding), what + ": tick " + std::to_string(i) + " is too fast");
    check((dq - before).cwiseAbs().maxCoeff() <= kAccel * kDt * (1 + kRounding),
          what + ": tick " + std::to_string(i) + " changes speed faster than the acceleration cap");
    before = dq;
  }
}

// The reach-return case: a pose in reach for 2 s, a pose 0.95 m out for 3 s, then a pose in reach 0.8 rad of joint 1
// away. With on_miss follow, the arm follows the far pose to the edge of reach.
void on_follow_the_reach_return_case_ramps_reports_the_miss_and_keeps_the_posture() {
  for (double lag : {1.0, 0.3}) {
    const ArmModel model = fr3::six_joint_model();
    Tracker k = tracker(model, {}, following(6));
    const VectorXd held = fr3::six_of(fr3::low());
    VectorXd back = held;
    back(0) += 0.8;
    const Isometry3d in_reach = k.solver().tool_pose(held), returned = k.solver().tool_pose(back);
    Isometry3d far = in_reach;
    far.translation().x() += 0.95;
    const auto steps = run(k, held, {{pose(in_reach), 200}, {pose(far), 300}, {pose(returned), 200}}, lag);
    const std::string what = "lag " + std::to_string(lag);
    check_caps(steps, what);
    check(steps[499].miss_m > 0.5 && holds(steps[499], Hold::kReach), what + ": the far target is not a miss");
    check(steps.back().miss_m < 1e-6 && steps.back().miss_rad < 1e-6 && steps.back().held.empty(),
          what + ": the miss does not fall on the return");
    check((steps.back().q - back).cwiseAbs().maxCoeff() < 1e-9, what + ": the return changes the posture");
  }
}

void on_follow_a_seven_joint_arm_takes_the_reach_return_case_within_the_caps() {
  Tracker k = tracker(fr3::model(), {}, following(7));
  const VectorXd held = fr3::low();
  VectorXd back = held;
  back(0) += 0.8;
  const Isometry3d in_reach = k.solver().tool_pose(held);
  Isometry3d far = in_reach;
  far.translation().x() += 0.95;
  const auto steps = run(k, held, {{pose(in_reach), 200}, {pose(far), 300}, {pose(k.solver().tool_pose(back)), 200}});
  check_caps(steps, "seven joints");
  check(steps.back().miss_m < 1e-6 && steps.back().miss_rad < 1e-6, "the miss does not fall on the return");
}

// With on_miss follow, a joint target past the joint range is a miss, and the move to it ramps like any other.
void on_follow_a_joint_target_past_the_range_ramps_and_is_a_miss() {
  const ArmModel model = fr3::six_joint_model();
  Tracker k = tracker(model, {}, following(6));
  const VectorXd held = fr3::six_of(fr3::low());
  VectorXd past = held, back = held;
  past(0) = model.chain.lower_limits()(0) - 0.3;
  back(0) += 0.8;
  const auto steps = run(k, held, {{joints(held), 200}, {joints(past), 300}, {joints(back), 200}});
  check_caps(steps, "joint target");
  const TrackStep& at_range = steps[499];
  check(holds(at_range, Hold::kJointLimit) && holds(at_range, Hold::kReach) && at_range.miss_m > 0.01,
        "a joint target past the range is not a miss");
  check(std::abs(at_range.q(0) - model.chain.lower_limits()(0)) < 1e-9, "joint 1 does not stop at its range");
  check(steps.back().q == back, "the return does not rest on the joint target");
}

struct TrackerRun {
  std::vector<VectorXd> sent;  // the joints sent on each tick
  bool stops_above_the_desk = false;
};

// With no slide, a joint target inside the window steps as a GuardedStream with the caps and the guard of the tracker,
// late ticks too.
TrackerRun a_joint_target_steps_as_a_guarded_stream_with(const TrackParams& params) {
  Tracker k = tracker(fr3::model(), fr3::box(), params);
  const shared_kinematics::Chain& chain = k.guard().model().chain;
  const VectorXd margin = VectorXd::Constant(7, k.guard().params().joint_limit_margin);
  const RateLimits limits{params.caps, chain.lower_limits() + margin, chain.upper_limits() - margin};
  GuardedStream g(JointStream(limits, 1.0), k.guard());
  VectorXd target = fr3::low();  // the pads 6 cm past the desk, 0.35 rad from low()
  target(1) += 0.35;
  target(3) += 0.25;
  k.reset(fr3::low());
  g.stream().reset(fr3::low(), 0.0);
  double now = 0.0;
  TrackerRun run;
  for (int i = 1; i <= 200; ++i) {
    const double dt = i % 7 == 3 ? 2.3 * kDt : kDt;
    now += dt;
    const VectorXd read = *k.sent();
    const TrackStep s = k.step(JointTarget{target}, read, dt);
    const StreamTick t = g.tick(target, read, now);
    check(s.q == t.step.q && s.dq == t.step.dq && s.goal == t.goal,
          "tick " + std::to_string(i) + " is not the tick of the guarded stream");
    run.sent.push_back(s.q);
  }
  run.stops_above_the_desk =
      (*k.sent() - target).norm() > 0.05 && holds(k.step(JointTarget{target}, *k.sent(), kDt), Hold::kSide);
  return run;
}

void a_joint_target_steps_as_a_guarded_stream() {
  TrackParams params = yam_like(7);
  params.slide_band = 0.0;
  const TrackerRun free = a_joint_target_steps_as_a_guarded_stream_with(params);
  check(free.stops_above_the_desk, "the tracker does not stop above the desk");
  // A range brake in the caps of the tracker goes to its limiter: rest bands of 1.33 rad slow the run, and the target
  // lies in a goal band.
  params.caps.brake = RangeBrake{VectorXd::Constant(7, kAccel / 2), VectorXd::Constant(7, 4.0)};
  check(a_joint_target_steps_as_a_guarded_stream_with(params).sent != free.sent,
        "the range brake does not change the run of the tracker");
}

// With a brake, a joint target in the goal band steps as the limiter: the arm rests on the edge of the goal range and
// the target is no miss. A joint target past the joint range is still a miss, and the arm holds.
void with_a_brake_a_joint_target_in_the_band_rests_on_its_edge_and_one_past_the_range_holds() {
  TrackParams params = yam_like(6);
  params.caps.brake = RangeBrake{VectorXd::Constant(6, kAccel / 2), VectorXd::Constant(6, 0.3)};
  Tracker k = tracker(fr3::six_joint_model(), {}, params);
  const RateLimiter limiter(RateLimits{params.caps, k.guard().joint_lower(), k.guard().joint_upper()});
  const VectorXd held = fr3::six_of(fr3::low());
  VectorXd in_band = held, past = held;
  in_band(0) = (limiter.goal_lower()(0) + limiter.limits().lower(0)) / 2;
  past(0) = limiter.limits().lower(0) - 0.1;
  const auto steps = run(k, held, {{joints(in_band), 300}, {joints(past), 100}});
  const TrackStep& at_edge = steps[299];
  check(at_edge.q(0) == limiter.goal_lower()(0) && at_edge.dq.isZero(), "the arm does not rest on the goal edge");
  check(!holds(at_edge, Hold::kReach) && holds(at_edge, Hold::kJointLimit), "a target in the band is a miss");
  check(holds(steps.back(), Hold::kReach) && holds(steps.back(), Hold::kJointLimit) && steps.back().q == at_edge.q,
        "a target past the joint range does not hold");
}

// An arm that does not follow: the joints sent stay within the standoff of the joints read, and stop there.
void a_held_arm_keeps_the_joints_sent_within_the_standoff() {
  const ArmModel model = fr3::six_joint_model();
  Tracker k = tracker(model);
  const VectorXd held = fr3::six_of(fr3::low());
  VectorXd far = held;
  far.head<3>() += VectorXd::Constant(3, 0.6);
  k.reset(held);
  TrackStep s;
  for (int i = 0; i < 100; ++i) {
    s = k.step(JointTarget{far}, held, kDt);
    check((s.q - held).cwiseAbs().maxCoeff() <= k.params().standoff + 1e-12,
          "tick " + std::to_string(i) + " sends joints past the standoff");
  }
  check(holds(s, Hold::kStall) && s.dq.isZero(), "the arm at the standoff does not hold still");
  // The arm follows again: the speed ramps from 0.
  std::vector<TrackStep> after;
  VectorXd read = held;
  for (int i = 0; i < 300; ++i) {
    after.push_back(k.step(JointTarget{far}, read, kDt));
    read = after.back().q;
  }
  check_caps(after, "after the stall");
  check(after.back().q == far, "the arm does not reach the target after the stall");
}

// The arm was moved away from the joints sent, for example by a push: the tracker starts at rest near it.
void an_arm_moved_away_starts_at_rest_within_the_standoff() {
  const ArmModel model = fr3::six_joint_model();
  Tracker k = tracker(model);
  const VectorXd held = fr3::six_of(fr3::low());
  VectorXd far = held;
  far(0) += 1.5;
  const auto moving = run(k, held, {{joints(far), 30}});
  check(moving.back().dq.cwiseAbs().maxCoeff() > 1.0, "the arm is not moving before the push");
  VectorXd pushed = moving.back().q;
  pushed(0) -= 1.0;
  const TrackStep s = k.step(JointTarget{far}, pushed, kDt);
  check(holds(s, Hold::kStall), "a push is not a stall");
  check((s.q - pushed).cwiseAbs().maxCoeff() <= k.params().standoff + 1e-12, "the joints sent pass the standoff");
  check(s.dq.cwiseAbs().maxCoeff() <= kAccel * kDt * (1 + kRounding), "the step after a push does not start at rest");
}

void a_reset_starts_at_rest_and_a_first_step_starts_from_the_joints_read() {
  const ArmModel model = fr3::six_joint_model();
  const VectorXd held = fr3::six_of(fr3::low());
  VectorXd far = held;
  far(1) += 1.0;
  Tracker k = tracker(model);
  check(!k.sent(), "a new tracker has sent joints");
  const TrackStep first = k.step(JointTarget{far}, held, kDt);
  check(first.dq.cwiseAbs().maxCoeff() <= kAccel * kDt * (1 + kRounding), "the first step does not start at rest");
  for (int i = 0; i < 40; ++i) k.step(JointTarget{far}, *k.sent(), kDt);
  VectorXd moved = *k.sent();
  k.reset(moved);
  const TrackStep after = k.step(JointTarget{far}, moved, kDt);
  check(after.dq.cwiseAbs().maxCoeff() <= kAccel * kDt * (1 + kRounding),
        "the step after a reset does not start at rest");
}

void a_late_tick_does_not_catch_up() {
  const ArmModel model = fr3::six_joint_model();
  Tracker k = tracker(model);
  const VectorXd held = fr3::six_of(fr3::low());
  VectorXd far = held;
  far(0) += 1.5;
  const auto steps = run(k, held, {{joints(far), 50}});
  const VectorXd before = steps.back().q;
  const TrackStep late = k.step(JointTarget{far}, before, 5 * kDt);
  check((late.q - before).cwiseAbs().maxCoeff() <= kSpeed * kDt * (1 + kRounding), "a late tick catches up");
}

// A late tick near a side keeps the approach speed of speed_scale over the tick that the step takes, not over dt.
void a_late_tick_near_a_side_keeps_the_approach_speed() {
  const ArmModel model = fr3::model();
  Tracker k = tracker(model, fr3::box());
  Isometry3d down = k.solver().tool_pose(fr3::low());
  down.translation().z() -= 0.1;
  k.reset(fr3::low());
  VectorXd q = fr3::low();
  int slowed = 0;
  for (int i = 0; i < 100; ++i) {
    Tracker late = k;
    const TrackStep step = late.step(PoseTarget{down}, q, 5 * kDt);
    const double s = k.guard().speed_scale(q, step.q - q, kDt).s;
    check(s >= 1 - 1e-6, "tick " + std::to_string(i) + ": a late step passes the approach speed by " +
                             std::to_string(1 / s) + " times");
    if (holds(step, Hold::kSpeed)) ++slowed;
    q = k.step(PoseTarget{down}, q, kDt).q;
  }
  check(slowed > 0, "speed_scale never slows a late step: the test does not hold the case");
}

// The slide bends a move along a side that the arm rests on. The step names the side, as the clip would.
void a_side_that_bends_the_move_is_named() {
  const ArmModel model = fr3::model();
  Tracker k = tracker(model, fr3::box());
  const Guard& guard = k.guard();
  // The desk row of the moving body nearest to the desk.
  const auto nearest = [&](const VectorXd& q) {
    auto rows = guard.distances(q).planes;
    const auto fixed = [](const auto& row) { return row.gradient.squaredNorm() == 0; };
    rows.erase(std::remove_if(rows.begin(), rows.end(), fixed), rows.end());
    return *std::min_element(rows.begin(), rows.end(), [](const auto& a, const auto& b) {
      return a.distance - a.floor < b.distance - b.floor;
    });
  };
  const auto into = [&](const VectorXd& q) { return VectorXd(q - 0.05 * nearest(q).gradient.normalized()); };
  VectorXd below = fr3::low();
  below(1) += 0.3;
  const VectorXd touch = guard.clip(fr3::low(), below).q;
  // The arm settles on the desk.
  const VectorXd rest = run(k, touch, {{joints(into(touch)), 100}}).back().q;
  check(nearest(rest).side == "desk" && nearest(rest).distance - nearest(rest).floor < 1e-6,
        "the arm does not rest on the desk");
  // A target into the desk and along it: the slide keeps the part along the desk, which neither the clip nor
  // speed_scale stops or slows.
  const VectorXd normal = nearest(rest).gradient.normalized();
  VectorXd along = VectorXd::Zero(7);
  along(0) = 1.0;
  along -= along.dot(normal) * normal;
  k.reset(rest);
  const TrackStep step = k.step(JointTarget{VectorXd(into(rest) + 0.1 * along.normalized())}, rest, kDt);
  check((step.q - rest).norm() > 1e-4, "the arm does not slide along the desk");
  check(holds(step, Hold::kSide), "the step does not name a side as its reason");
  check(std::find(step.sides.begin(), step.sides.end(), "desk") != step.sides.end(), "the step does not name the desk");
}

// Positronic-Robotics/internal#4194: an arm pushed against a side returns to a free target whose straight joint path
// dips into that side. With no slide (slide_band 0), each tick stops at the side and the arm crawls.
void an_arm_at_a_side_returns_to_a_free_target_and_does_not_crawl() {
  const ArmModel model = fr3::model();
  const VectorXd start = (VectorXd(7) << -0.087700489633027484, 0.13227260317820996, -0.050206547597856026,
                          -1.7587126679897012, -0.44055499672786741, 2.3069255158967628, 0.760609975011586)
                             .finished();
  VectorXd push = start;
  push(0) = 1.9122995103669724;
  const VectorXd back = (VectorXd(7) << -0.31768697799633772, 0.72541676907601282, 1.5520688339244491,
                         -0.99041732460377274, -0.28179213186316321, 2.0247197347105828, 1.0864251017095023)
                            .finished();
  const Guard guard(model, low_desk_box());
  const auto lowest = [&](const VectorXd& q) {
    double least = std::numeric_limits<double>::infinity();
    for (const auto& plane : guard.distances(q).planes)
      if (plane.gradient.squaredNorm() > 0) least = std::min(least, plane.distance - plane.floor);
    return least;
  };
  check(lowest(start) > 0.03 && lowest(back) > 0.03, "the start or the return is near a side");
  for (double band : {0.0, TrackParams{}.slide_band}) {
    TrackParams params = yam_like(7);
    params.slide_band = band;
    Tracker k = tracker(model, low_desk_box(), params);
    const auto steps = run(k, start, {{joints(push), 300}, {joints(back), 300}});
    const auto& sides = steps[299].sides;
    check(std::find(sides.begin(), sides.end(), "left") != sides.end(), "the push does not end at the left side");
    for (const TrackStep& s : steps)
      check(lowest(s.q) > -guard.params().path_tolerance, "the arm passes a side by more than the path tolerance");
    const double left = (steps.back().q - back).cwiseAbs().maxCoeff();
    if (band == 0.0)
      check(left > 0.5, "with no slide the arm does not crawl: the test does not hold the case");
    else
      check(left < 1e-9, "the arm does not return in 3 s: " + std::to_string(left) + " rad left");
  }
}

// The solver pushes only against the self pairs and the sides. The guard keeps the arm clear of another body and names
// it, and the goal before the guard is that of the arm alone.
void another_body_holds_the_arm_and_the_miss_is_that_of_the_arm_alone() {
  const ArmModel model = fr3::model();
  Tracker k = tracker(model);
  const VectorXd held = fr3::low();
  const Isometry3d start = k.solver().tool_pose(held);
  Isometry3d target = start;
  target.translation().y() += 0.3;
  // A long pole across the path of the tool, 20 cm to its side.
  const std::vector<OtherBody> others = {
      {WorldCapsule{start.translation() + Vector3d(0, 0.2, -1.0), start.translation() + Vector3d(0, 0.2, 1.0), 0.02}}};
  k.reset(held);
  VectorXd read = held;
  TrackStep first;
  bool held_by_pole = false;
  for (int i = 0; i < 300; ++i) {
    const TrackStep s = k.step(PoseTarget{target}, read, kDt, others);
    read = s.q;
    for (const auto& row : k.guard().distances(s.q, others).others)
      check(row.clearance > k.guard().params().other_clearance - k.guard().params().path_tolerance,
            "tick " + std::to_string(i) + " brings " + row.body + " inside the clearance of the pole");
    if (i == 0) first = s;
    held_by_pole = held_by_pole || s.others == std::vector<int>{0};
  }
  check(held_by_pole, "the pole never holds the arm");
  Tracker alone = tracker(model);
  alone.reset(held);
  const TrackStep no_pole = alone.step(PoseTarget{target}, held, kDt);
  check(first.miss_m == no_pole.miss_m && first.miss_rad == no_pole.miss_rad, "the miss counts the pole");
}

// With on_miss hold, the default, the reach-return case holds the arm still out of reach, then ramps it back.
void on_hold_the_reach_return_case_holds_still_out_of_reach_and_ramps_back() {
  for (double lag : {1.0, 0.3}) {
    const ArmModel model = fr3::six_joint_model();
    Tracker k = tracker(model);
    const VectorXd held = fr3::six_of(fr3::low());
    VectorXd back = held;
    back(0) += 0.8;
    const Isometry3d in_reach = k.solver().tool_pose(held), returned = k.solver().tool_pose(back);
    Isometry3d far = in_reach;
    far.translation().x() += 0.95;
    const auto steps = run(k, held, {{pose(in_reach), 200}, {pose(far), 300}, {pose(returned), 200}}, lag);
    const std::string what = "lag " + std::to_string(lag);
    check_caps(steps, what);
    for (int i = 200; i < 500; ++i)
      check(steps[i].q == held && holds(steps[i], Hold::kReach) && std::abs(steps[i].miss_m - 0.95) < 1e-9,
            what + ": tick " + std::to_string(i) + " does not hold the arm at the last goal");
    check(steps.back().miss_m < 1e-6 && steps.back().miss_rad < 1e-6 && steps.back().held.empty(),
          what + ": the miss does not fall on the return");
    check((steps.back().q - back).cwiseAbs().maxCoeff() < 1e-9, what + ": the return changes the posture");
  }
}

// With on_miss hold, a joint target past the joint range holds the arm, and the return ramps.
void on_hold_a_joint_target_past_the_range_holds_the_arm() {
  const ArmModel model = fr3::six_joint_model();
  Tracker k = tracker(model);
  const VectorXd held = fr3::six_of(fr3::low());
  VectorXd past = held, back = held;
  past(0) = model.chain.lower_limits()(0) - 0.3;
  back(0) += 0.8;
  const auto steps = run(k, held, {{joints(held), 200}, {joints(past), 300}, {joints(back), 200}});
  check_caps(steps, "joint target");
  for (int i = 200; i < 500; ++i)
    check(steps[i].q == held && holds(steps[i], Hold::kJointLimit) && holds(steps[i], Hold::kReach),
          "tick " + std::to_string(i) + " does not hold the arm at the last goal");
  check(steps.back().q == back, "the return does not rest on the joint target");
}

// With on_miss hold, an arm on its way to a goal goes on to that goal and stops there when the target leaves reach.
void on_hold_a_miss_while_moving_stops_at_the_last_goal() {
  const ArmModel model = fr3::six_joint_model();
  Tracker k = tracker(model);
  const VectorXd start = fr3::six_of(fr3::low());
  VectorXd turned = start;
  turned(0) += 0.4;
  Isometry3d far = k.solver().tool_pose(start);
  far.translation().x() += 0.95;
  const auto steps = run(k, start, {{pose(k.solver().tool_pose(turned)), 15}, {pose(far), 200}});
  check_caps(steps, "a miss while moving");
  const VectorXd& last = steps[14].goal;
  check(steps[14].dq.cwiseAbs().maxCoeff() > 0.1 && (last - start).cwiseAbs().maxCoeff() > 0.1,
        "the arm is not on its way when the target leaves reach");
  for (std::size_t i = 15; i < steps.size(); ++i)
    check((steps[i].goal - last).cwiseAbs().maxCoeff() < 1e-12,
          "tick " + std::to_string(i) + " does not hold the last goal");
  check((steps.back().q - last).cwiseAbs().maxCoeff() < 1e-12 && steps.back().dq.isZero(),
        "the arm does not stop at the last goal");
}

// One joint about z, with the tool on its axis: a turn past the range drives the probe to the joint limit, where the
// turn to the next target points out of the range. The probe starts again from the joints sent, so the arm follows.
void on_hold_a_probe_stuck_at_a_joint_limit_does_not_hold_a_target_in_reach() {
  ArmModel model;
  model.chain = shared_kinematics::Chain({{"base", -1, Isometry3d::Identity(), -1, Vector3d::UnitZ()},
                                          {"arm", 0, Isometry3d::Identity(), 0, Vector3d::UnitZ(), -2.7, 2.7}});
  Tracker k(Guard(model), 1, Isometry3d::Identity(), yam_like(1));
  const auto turned = [](double angle) {
    Isometry3d t = Isometry3d::Identity();
    t.linear() = Eigen::AngleAxisd(angle, Vector3d::UnitZ()).toRotationMatrix();
    return t;
  };
  const auto steps = run(k, VectorXd::Constant(1, -1.0), {{pose(turned(M_PI)), 100}, {pose(turned(1.0)), 300}});
  check(holds(steps[99], Hold::kReach) && steps[99].q(0) == -1.0, "a turn past the range does not hold the arm");
  check(std::abs(steps.back().q(0) - 1.0) < 1e-9 && steps.back().held.empty(),
        "the arm holds at " + std::to_string(steps.back().q(0)) + " rad, not at the target in reach");
}

// A target that only the push of the solve from a side misses is in reach: on_miss hold follows it as follow does.
void on_hold_a_target_near_a_side_is_followed() {
  const ArmModel model = fr3::model();
  Tracker follow = tracker(model, fr3::box(), following(7));
  Tracker hold = tracker(model, fr3::box());
  Isometry3d down = follow.solver().tool_pose(fr3::low());
  down.translation().z() -= 0.04;
  const auto followed = run(follow, fr3::low(), {{pose(down), 100}});
  const auto held = run(hold, fr3::low(), {{pose(down), 100}});
  check(holds(followed.back(), Hold::kReach), "the push makes no miss: the test does not hold the case");
  for (std::size_t i = 0; i < followed.size(); ++i)
    check(held[i].q == followed[i].q, "tick " + std::to_string(i) + " holds a target in reach");
}

// Random pose and joint targets in the box: no tick passes a cap of speed, a side or the standoff.
void a_random_stream_keeps_the_speed_cap_the_box_and_the_standoff() {
  const ArmModel model = fr3::model();
  Tracker k = tracker(model, low_desk_box());
  const Guard& guard = k.guard();
  std::mt19937 rng(3);
  std::normal_distribution<double> n(0.0, 1.0);
  const auto noise = [&](double sigma) { return VectorXd(sigma * VectorXd::NullaryExpr(7, [&] { return n(rng); })); };
  const VectorXd start = fr3::low();
  std::vector<double> floor;
  for (const auto& plane : guard.distances(start).planes) floor.push_back(std::min(0.0, plane.distance - plane.floor));
  k.reset(start);
  VectorXd read = start;
  for (int target = 0; target < 40; ++target) {
    const VectorXd q_target = start + noise(0.8);
    Isometry3d t = k.solver().tool_pose(start + noise(0.4));
    t.translation() += 0.3 * noise(1.0).head<3>();
    for (int i = 0; i < 50; ++i) {
      const VectorXd before = k.sent() ? *k.sent() : start;
      const TrackStep s = target % 2 ? k.step(JointTarget{q_target}, read, kDt) : k.step(PoseTarget{t}, read, kDt);
      check((s.q - before).cwiseAbs().maxCoeff() <= kSpeed * kDt * (1 + kRounding), "a tick passes the speed cap");
      check((s.q - read).cwiseAbs().maxCoeff() <= k.params().standoff + 1e-12, "a tick passes the standoff");
      const auto planes = guard.distances(s.q).planes;
      for (std::size_t p = 0; p < planes.size(); ++p)
        check(planes[p].distance - planes[p].floor > floor[p] - guard.params().path_tolerance,
              planes[p].body + " passes the side " + planes[p].side);
      read += 0.5 * (s.q - read);
    }
  }
}

void each_input_with_no_meaning_is_refused() {
  const ArmModel model = fr3::six_joint_model();
  const VectorXd q = fr3::six_of(fr3::low());
  const auto refused = [](const std::function<void()>& call) {
    try {
      call();
    } catch (const std::invalid_argument&) {
      return true;
    }
    return false;
  };
  TrackParams params = yam_like(6);
  params.caps.max_speed = VectorXd::Constant(7, kSpeed);
  check(refused([&] { tracker(model, {}, params); }), "a speed cap per joint of another arm is taken");
  const auto message = [](const std::function<void()>& call) -> std::string {
    try {
      call();
    } catch (const std::invalid_argument& e) {
      return e.what();
    }
    return "";
  };
  params = yam_like(6);
  params.caps.max_accel(2) = 0.0;
  check(message([&] { tracker(model, {}, params); }).rfind("TrackParams.max_accel", 0) == 0,
        "the check of the caps does not name TrackParams");
  params = yam_like(6);
  params.caps.brake = RangeBrake{VectorXd::Constant(6, 2 * kAccel), VectorXd::Zero(6)};
  check(message([&] { tracker(model, {}, params); }) == "TrackParams.brake.accel of joint 0 is above max_accel",
        "a brake accel above max_accel is taken");
  const std::vector<Plane> named_as_other = {
      fr3::side("other:wall", shared_kinematics::SideKind::kVirtual, {0, -1, 0}, {0, 0.6, 0}, 0.0)};
  check(refused([&] { tracker(model, named_as_other); }), "a side named as another body is taken");
  for (double standoff : {0.0, -1.0, std::nan("")}) {
    params = yam_like(6);
    params.standoff = standoff;
    check(refused([&] { tracker(model, {}, params); }), "a standoff of " + std::to_string(standoff) + " is taken");
  }
  params = yam_like(6);
  params.slide_band = -0.01;
  check(refused([&] { tracker(model, {}, params); }), "a negative slide band is taken");
  params = yam_like(6);
  params.reach.max_iterations = 0;
  check(refused([&] { tracker(model, {}, params); }), "a solve of no steps is taken");
  Tracker k = tracker(model);
  VectorXd bad = q;
  bad(2) = std::nan("");
  check(refused([&] { k.reset(VectorXd::Zero(7)); }), "a reset of 7 joints is taken");
  check(refused([&] { k.step(JointTarget{q}, bad, kDt); }), "a NaN joint read is taken");
  check(refused([&] { k.step(JointTarget{bad}, q, kDt); }), "a NaN joint target is taken");
  check(refused([&] { k.step(JointTarget{q}, q, 0.0); }), "a tick of 0 s is taken");
  Isometry3d skew = Isometry3d::Identity();
  skew.linear()(0, 1) = 0.5;
  check(refused([&] { k.step(PoseTarget{skew}, q, kDt); }), "a pose that is not rigid is taken");
}

}  // namespace

int main() {
  const std::vector<std::pair<const char*, std::function<void()>>> tests = {
      {"on_follow_the_reach_return_case_ramps_reports_the_miss_and_keeps_the_posture",
       on_follow_the_reach_return_case_ramps_reports_the_miss_and_keeps_the_posture},
      {"on_follow_a_seven_joint_arm_takes_the_reach_return_case_within_the_caps",
       on_follow_a_seven_joint_arm_takes_the_reach_return_case_within_the_caps},
      {"on_follow_a_joint_target_past_the_range_ramps_and_is_a_miss",
       on_follow_a_joint_target_past_the_range_ramps_and_is_a_miss},
      {"a_joint_target_steps_as_a_guarded_stream", a_joint_target_steps_as_a_guarded_stream},
      {"with_a_brake_a_joint_target_in_the_band_rests_on_its_edge_and_one_past_the_range_holds",
       with_a_brake_a_joint_target_in_the_band_rests_on_its_edge_and_one_past_the_range_holds},
      {"a_held_arm_keeps_the_joints_sent_within_the_standoff", a_held_arm_keeps_the_joints_sent_within_the_standoff},
      {"an_arm_moved_away_starts_at_rest_within_the_standoff", an_arm_moved_away_starts_at_rest_within_the_standoff},
      {"a_reset_starts_at_rest_and_a_first_step_starts_from_the_joints_read",
       a_reset_starts_at_rest_and_a_first_step_starts_from_the_joints_read},
      {"a_late_tick_does_not_catch_up", a_late_tick_does_not_catch_up},
      {"a_late_tick_near_a_side_keeps_the_approach_speed", a_late_tick_near_a_side_keeps_the_approach_speed},
      {"a_side_that_bends_the_move_is_named", a_side_that_bends_the_move_is_named},
      {"an_arm_at_a_side_returns_to_a_free_target_and_does_not_crawl",
       an_arm_at_a_side_returns_to_a_free_target_and_does_not_crawl},
      {"another_body_holds_the_arm_and_the_miss_is_that_of_the_arm_alone",
       another_body_holds_the_arm_and_the_miss_is_that_of_the_arm_alone},
      {"on_hold_the_reach_return_case_holds_still_out_of_reach_and_ramps_back",
       on_hold_the_reach_return_case_holds_still_out_of_reach_and_ramps_back},
      {"on_hold_a_joint_target_past_the_range_holds_the_arm", on_hold_a_joint_target_past_the_range_holds_the_arm},
      {"on_hold_a_miss_while_moving_stops_at_the_last_goal", on_hold_a_miss_while_moving_stops_at_the_last_goal},
      {"on_hold_a_probe_stuck_at_a_joint_limit_does_not_hold_a_target_in_reach",
       on_hold_a_probe_stuck_at_a_joint_limit_does_not_hold_a_target_in_reach},
      {"on_hold_a_target_near_a_side_is_followed", on_hold_a_target_near_a_side_is_followed},
      {"a_random_stream_keeps_the_speed_cap_the_box_and_the_standoff",
       a_random_stream_keeps_the_speed_cap_the_box_and_the_standoff},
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
