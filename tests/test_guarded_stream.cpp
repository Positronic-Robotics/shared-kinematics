// Checks the GuardedStream of include/shared_kinematics/guarded_stream.hpp on the FR3 model of tests/fr3_fixture.hpp.
// Needs only Eigen.

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "fr3_fixture.hpp"
#include "shared_kinematics/shared_kinematics.hpp"

namespace {

using Eigen::VectorXd;
using shared_kinematics::Guard;
using shared_kinematics::GuardedStream;
using shared_kinematics::GuardUse;
using shared_kinematics::JointStream;
using shared_kinematics::LinkPoints;
using shared_kinematics::Obstacle;
using shared_kinematics::ObstacleCheck;
using shared_kinematics::ObstacleCheckParams;
using shared_kinematics::OtherBody;
using shared_kinematics::RateCaps;
using shared_kinematics::RateLimits;
using shared_kinematics::RateStep;
using shared_kinematics::SideRule;
using shared_kinematics::StreamObstacles;
using shared_kinematics::StreamTick;

struct Failure {
  std::string what;
};

void check(bool ok, const std::string& what) {
  if (!ok) throw Failure{what};
}

constexpr double kTick = 0.01;
constexpr double kSpeed = M_PI;

JointStream stream7() {
  const VectorXd lower = Eigen::Map<const VectorXd>(fr3::kLower.data(), 7);
  const VectorXd upper = Eigen::Map<const VectorXd>(fr3::kUpper.data(), 7);
  return JointStream(RateLimits{{VectorXd::Constant(7, kSpeed), VectorXd::Constant(7, 12.0), kTick}, lower, upper},
                     0.04);
}

GuardedStream boxed() { return GuardedStream(stream7(), Guard(fr3::model(), fr3::box())); }

// Per side and body, the least distance past the floor that `q` keeps: 0, or less when q is past the floor.
std::vector<double> floors_at(const Guard& guard, const VectorXd& q) {
  std::vector<double> out;
  for (const auto& plane : guard.distances(q).planes) out.push_back(std::min(0.0, plane.distance - plane.floor));
  return out;
}

void check_box(const Guard& guard, const VectorXd& q, const std::vector<double>& floors) {
  const auto planes = guard.distances(q).planes;
  for (std::size_t p = 0; p < planes.size(); ++p)
    check(planes[p].distance - planes[p].floor > floors[p] - guard.params().path_tolerance,
          planes[p].body + " passes the side " + planes[p].side);
}

// The pads 6 cm past the desk, which is 5 cm below them at low(). Inside the joint range.
VectorXd below_the_desk() {
  VectorXd q = fr3::low();
  q(1) += 0.35;
  q(3) += 0.25;
  return q;
}

// Random goals in the box: no tick passes the speed cap or a side.
void a_random_stream_keeps_the_speed_cap_and_the_box() {
  GuardedStream g = boxed();
  const Guard& guard = *g.guard();
  std::mt19937 rng(3);
  std::normal_distribution<double> n(0.0, 1.0);
  const VectorXd start = fr3::low();
  const std::vector<double> floors = floors_at(guard, start);
  g.stream().reset(start, 0.0);
  VectorXd read = start;
  int cuts = 0;
  for (int goal = 0; goal < 40; ++goal) {
    const VectorXd target = start + 0.8 * VectorXd::NullaryExpr(7, [&] { return n(rng); });
    for (int i = 1; i <= 50; ++i) {
      const VectorXd before = g.stream().sent();
      const StreamTick t = g.tick(target, read, (goal * 50 + i) * kTick);
      cuts += t.step_cut;
      check((t.step.q - before).cwiseAbs().maxCoeff() <= kSpeed * kTick * (1 + 1e-9), "a tick passes the speed cap");
      check(g.stream().sent() == t.step.q, "the stream does not keep the step that the tick sends");
      check_box(guard, t.step.q, floors);
      read += 0.5 * (t.step.q - read);
    }
  }
  check(cuts > 0, "no step is cut: the test does not reach a side");
}

// A plain stream runs `ticks` ticks toward `goal`; then a GuardedStream with `guard` takes it over for one tick. The
// line is the step that the stream takes toward the goal of that tick, and the step is the one that the tick sends.
struct TakeOver {
  VectorXd line, step;
  bool cut;
};

TakeOver take_over(const RateLimits& limits, const VectorXd& start, const VectorXd& goal, int ticks, Guard guard) {
  JointStream plain(limits, 0.04);
  plain.reset(start, 0.0);
  for (int i = 1; i <= ticks; ++i) plain.step(goal, i * kTick);
  GuardedStream g(plain, std::move(guard));
  const double now = (ticks + 1) * kTick;
  const StreamTick t = g.tick(goal, plain.sent(), now);
  const shared_kinematics::ClipResult& c = t.goal_clip;
  const bool clipped = c.fraction < 1.0 || c.slid || !c.joint_limit.empty();
  const VectorXd sent = plain.sent();
  return {plain.step(clipped ? c.q : goal, now).q - sent, t.step.q - sent, t.step_cut};
}

// A stream that carries the pads onto the desk, where the guard slides a clip along it, and a stream that carries
// joint 4 past the joint range of the guard: a guard cut keeps the line of the step, so each joint keeps its speed cap.
void a_guard_cut_keeps_the_line_of_the_stream_step() {
  RateLimits limits = stream7().limiter().limits();
  limits.caps.max_speed << kSpeed, 1.0, kSpeed, 0.6, kSpeed, 1.5, kSpeed;
  shared_kinematics::GuardParams params;
  params.joint_limit_margin = 0.2;
  VectorXd start = fr3::low(), past = fr3::low();
  start(3) = -0.6;
  past(0) += 0.6;
  past(3) = -0.2;  // inside the range of the stream, 0.15 rad past the range of the guard
  const std::vector<std::pair<std::string, TakeOver>> cases = {
      {"desk", take_over(limits, fr3::low(), below_the_desk(), 25, Guard(fr3::model(), fr3::box()))},
      {"range", take_over(limits, start, past, 44, Guard(fr3::model(), {}, params))},
  };
  for (const auto& [name, t] : cases) {
    check(t.cut, "the " + name + " step is not cut");
    const double part = t.step.dot(t.line) / t.line.squaredNorm();
    check(part >= 0.0 && part < 1.0 && (t.step - part * t.line).norm() <= 1e-12,
          "the " + name + " step leaves the line of the stream step");
    check((t.step.cwiseAbs().array() <= limits.caps.max_speed.array() * kTick).all(),
          "the " + name + " step passes the speed cap of a joint");
  }
}

// kReport sends the steps of a plain stream and names the cuts that kEnforce makes.
void report_sends_the_stream_steps_and_names_the_cuts() {
  GuardedStream g = boxed();
  JointStream plain = stream7();
  g.stream().reset(fr3::low(), 0.0);
  plain.reset(fr3::low(), 0.0);
  bool goal_cut = false, step_cut = false;
  for (int i = 1; i <= 200; ++i) {
    const StreamTick t = g.tick(below_the_desk(), g.stream().sent(), i * kTick, {}, GuardUse::kReport);
    const RateStep want = plain.step(below_the_desk(), i * kTick);
    check(t.step.q == want.q && t.step.dq == want.dq, "tick " + std::to_string(i) + " is not the stream step");
    goal_cut |= t.goal_cut;
    step_cut |= t.step_cut;
  }
  check(plain.sent() == below_the_desk(), "the plain stream does not rest on the goal");
  check(goal_cut && step_cut, "the ticks do not name the cut of a goal past the desk");
}

// A tick reads `q_read` before the stream steps, also where `q_read` is the joints that the stream keeps.
void a_tick_reads_the_joints_read_before_its_step() {
  GuardedStream aliased = boxed(), copied = boxed();
  aliased.stream().reset(fr3::low(), 0.0);
  copied.stream().reset(fr3::low(), 0.0);
  int cuts = 0;
  for (int i = 1; i <= 200; ++i) {
    const VectorXd read = copied.stream().sent();
    const StreamTick a = aliased.tick(below_the_desk(), aliased.stream().sent(), i * kTick);
    const StreamTick c = copied.tick(below_the_desk(), read, i * kTick);
    check(a.step.q == c.step.q, "tick " + std::to_string(i) + " reads the joints that its step moves to");
    cuts += c.step_cut;
  }
  check(cuts > 0, "no tick cuts its step");
}

// A tick names the goal that its stream steps toward, and the side that cuts or slows its step.
void a_tick_names_its_goal_and_the_side_that_cuts_its_step() {
  for (const GuardUse use : {GuardUse::kEnforce, GuardUse::kReport}) {
    const std::string name = use == GuardUse::kEnforce ? "enforce" : "report";
    GuardedStream g = boxed();
    g.stream().reset(fr3::low(), 0.0);
    int cuts = 0;
    for (int i = 1; i <= 200; ++i) {
      const StreamTick t = g.tick(below_the_desk(), g.stream().sent(), i * kTick, {}, use);
      const bool aims_at_the_clip = use == GuardUse::kEnforce && t.goal_cut;
      check(t.goal == (aims_at_the_clip ? t.goal_clip.q : below_the_desk()),
            name + " tick " + std::to_string(i) + " does not name the goal of its stream");
      if (!t.step_cut) continue;
      ++cuts;
      const auto& sides = t.step_clip.bound_sides;
      check(t.step_scale.slowest == "desk" || std::find(sides.begin(), sides.end(), "desk") != sides.end(),
            name + " tick " + std::to_string(i) + " does not name the desk that cuts its step");
    }
    check(cuts > 0, name + ": no tick cuts its step");
  }
}

// kEnforce stops above the desk and says that the goal is cut.
void enforce_stops_short_of_a_goal_past_the_desk() {
  GuardedStream g = boxed();
  const std::vector<double> floors = floors_at(*g.guard(), fr3::low());
  g.stream().reset(fr3::low(), 0.0);
  StreamTick t;
  for (int i = 1; i <= 300; ++i) {
    t = g.tick(below_the_desk(), g.stream().sent(), i * kTick);
    check_box(*g.guard(), t.step.q, floors);
  }
  check(t.goal_cut, "the last tick does not say that the goal is cut");
  check((t.step.q - below_the_desk()).norm() > 0.05, "the stream ends near a goal past the desk");
}

// A goal past the joint range is cut on the first tick, far from the range.
void a_goal_past_the_joint_range_is_cut() {
  GuardedStream g(stream7(), Guard(fr3::model()));
  g.stream().reset(fr3::low(), 0.0);
  VectorXd goal = fr3::low();
  goal(3) = 0.2;
  check(g.tick(goal, fr3::low(), kTick).goal_cut, "a goal past the range of joint 4 is not cut");
  check(!g.tick(fr3::low(), fr3::low(), 2 * kTick).goal_cut, "a goal inside the range is cut");
}

// An obstacle check of three points of the flange, out to the pad point.
ObstacleCheck flange_check(const std::vector<Obstacle>& obstacles) {
  LinkPoints flange{fr3::kFlange, Eigen::Matrix3Xd(3, 3), VectorXd::Constant(3, 0.03), 0.01};
  flange.points << 0, 0, 0, 0, 0, 0, 0, 0.08, 0.155;
  ObstacleCheckParams params;
  params.reach = 1.3;  // the flange is up to 1.17 m from joint 1
  return ObstacleCheck(fr3::chain(), {flange}, obstacles, Eigen::Isometry3d::Identity(), params);
}

// A wall 8 cm to the left of the flange and the pad point at low().
ObstacleCheck wall_check() { return flange_check({Obstacle{{0.3, 0.12, 0.0}, {0.9, 0.3, 0.6}}}); }

// low() with joint 1 turned 0.5 rad to the left: the flange 7.5 cm into the clearance of the wall.
VectorXd past_the_wall() {
  VectorXd q = fr3::low();
  q(0) += 0.5;
  return q;
}

// The plain stream takes the flange into the wall. With the obstacle stage, no tick goes deeper into the clearance.
void the_obstacle_stage_keeps_the_flange_out_of_a_wall() {
  ObstacleCheck wall = wall_check();
  GuardedStream plain = boxed();
  GuardedStream kept(stream7(), Guard(fr3::model(), fr3::box()), StreamObstacles{wall_check(), 2.0});
  plain.stream().reset(fr3::low(), 0.0);
  kept.stream().reset(fr3::low(), 0.0);
  double plain_least = wall.least_gap(fr3::low());
  bool cut = false;
  for (int i = 1; i <= 200; ++i) {
    const StreamTick free = plain.tick(past_the_wall(), plain.stream().sent(), i * kTick);
    plain_least = std::min(plain_least, wall.least_gap(free.step.q));
    const VectorXd sent = kept.stream().sent();
    const StreamTick t = kept.tick(past_the_wall(), sent, i * kTick);
    const std::string at = "tick " + std::to_string(i);
    check(wall.least_gap(t.step.q) >= std::min(wall.least_gap(sent), 0.0) - 1e-9, at + " goes into the wall");
    check((t.step.q - sent).cwiseAbs().maxCoeff() <= kSpeed * t.step.dt + 1e-12, at + " passes the speed cap");
    cut |= t.obstacle_cut;
  }
  check(plain_least < -0.05, "the plain stream keeps out of the wall");
  check(cut, "no tick says that the obstacle check cut its step");
}

// kReport sends the steps of a plain stream into the wall and names the cut.
void report_sends_the_stream_steps_into_a_wall_and_names_the_cut() {
  GuardedStream g(stream7(), Guard(fr3::model()), StreamObstacles{wall_check(), 2.0});
  JointStream plain = stream7();
  g.stream().reset(fr3::low(), 0.0);
  plain.reset(fr3::low(), 0.0);
  bool cut = false;
  for (int i = 1; i <= 100; ++i) {
    const StreamTick t = g.tick(past_the_wall(), g.stream().sent(), i * kTick, {}, GuardUse::kReport);
    const RateStep want = plain.step(past_the_wall(), i * kTick);
    check(t.step.q == want.q, "tick " + std::to_string(i) + " is not the stream step");
    cut |= t.obstacle_cut;
  }
  check(cut, "no tick names the cut of a goal in the wall");
}

// A case of the random test below: the flange starts 2 cm inside the clearance of a box over the desk. On each tick
// the obstacle stage slides the step along the box, and the guard cuts it at the desk. The guard cut keeps the line
// of the obstacle step, so the flange moves no further into the box.
void a_guard_cut_keeps_the_obstacle_slide() {
  RateLimits limits = stream7().limiter().limits();
  limits.caps.max_speed << 1.50, 1.68, 0.77, 0.60, 0.51, 0.71, 2.11;
  limits.caps.max_accel << 22.50, 7.22, 9.92, 13.75, 16.92, 20.89, 5.92;
  const std::vector<Obstacle> box = {Obstacle{{0.3681, -0.189, 0.1657}, {0.5907, -0.0006, 0.4328}}};
  const auto desk = fr3::side("desk", shared_kinematics::SideKind::kSurface, {0, 0, 1}, {0, 0, 0.06}, 0.01);
  shared_kinematics::GuardParams params;
  params.joint_limit_margin = 0.05;
  ObstacleCheck obstacles = flange_check(box);
  GuardedStream g(JointStream(limits, 0.04), Guard(fr3::model(), {desk}, params),
                  StreamObstacles{flange_check(box), 4.79});
  VectorXd start(7), goal(7);
  start << -0.023, 0.404, 0.05, -2.101, 0.052, 2.339, 0.671;
  goal << 0.0, 0.6, 0.0, -2.6, -0.7, 1.2, 0.5;
  check(obstacles.least_gap(start) < -0.02, "the flange does not start inside the clearance of the box");
  g.stream().reset(start, 0.0);
  int both = 0;
  for (int i = 1; i <= 50; ++i) {
    const VectorXd sent = g.stream().sent();
    const StreamTick t = g.tick(goal, sent, i * kTick);
    const std::string at = "tick " + std::to_string(i);
    const auto [gaps, moves] = obstacles.point_gaps(sent, sent, t.step.q - sent);
    check((moves[0].array() >= -gaps[0].array().max(0.0) - 1e-12).all(), at + " moves the flange into the box");
    check(obstacles.least_gap(t.step.q) >= std::min(obstacles.least_gap(sent), 0.0) - 2 * obstacles.params().rounding,
          at + " takes the flange deeper into the clearance of the box");
    both += t.obstacle_cut && t.step_cut;
  }
  check(both > 40, "the ticks do not cut with both stages");
}

// The flange starts 1 mm inside the clearance of a box and turns along its face. The stream step ends past the edge
// of the face, clear, but the arc of a shorter step bends deeper into the clearance. The left side cuts the step, so
// the obstacle check runs again on the cut step and keeps the flange no deeper.
void the_obstacle_check_runs_again_on_a_cut_step() {
  const auto frames = fr3::chain().frames(fr3::low());
  const Eigen::Vector3d flange = frames[fr3::kFlange].translation();
  const double face = flange.x() - 0.04 + 0.001;  // cover 3 cm and clearance 1 cm, 1 mm in
  const std::vector<Obstacle> box = {Obstacle{{face - 0.2, -0.2, 0.0}, {face, flange.y() + 0.0004, 0.6}}};
  const auto left = fr3::side("left", shared_kinematics::SideKind::kSurface, {0, -1, 0}, {0, 0.13, 0}, 0.0);
  ObstacleCheck obstacles = flange_check(box);
  GuardedStream g(stream7(), Guard(fr3::model(), {left}), StreamObstacles{flange_check(box), 2.0});
  const VectorXd start = fr3::low();
  VectorXd goal = start;
  goal(0) += 0.5;
  g.stream().reset(start, 0.0);
  JointStream plain = g.stream();
  const VectorXd line = plain.step(goal, kTick).q - start;
  const double rounding = obstacles.params().rounding;
  const double least = obstacles.least_gap(start);
  check(least < -0.0009, "the flange does not start inside the clearance of the box");
  check(obstacles.least_gap(start + line) >= least, "the stream step does not end clear of the box");
  check(obstacles.least_gap(start + 0.5 * line) < least - rounding, "half of the stream step does not curve in");
  const StreamTick t = g.tick(goal, start, kTick);
  const VectorXd step = t.step.q - start;
  check(!t.obstacle_cut && t.step_cut, "the stream step is not cut by the guard alone");
  check(obstacles.least_gap(t.step.q) >= least - rounding, "the cut step takes the flange deeper into the clearance");
  const double part = step.dot(line) / line.squaredNorm();
  check(part >= 0.0 && part < 1.0 && (step - part * line).norm() <= 1e-12, "the cut step leaves the line");
}

// Random caps per joint, a random box of sides about the pad at low(), a random joint margin and random boxes near the
// flange: one case of the property test.
struct RandomCase {
  RateLimits limits;
  std::vector<shared_kinematics::Plane> sides;
  shared_kinematics::GuardParams params;
  std::vector<Obstacle> obstacles;
  double approach_rate;  // 1/s
};

RandomCase random_case(std::mt19937& rng) {
  std::uniform_real_distribution<double> u(0.0, 1.0);
  RandomCase c{stream7().limiter().limits(), {}, {}, {}, 1.0 + 4.0 * u(rng)};
  for (int j = 0; j < 7; ++j) {
    c.limits.caps.max_speed(j) = 0.4 + 2.7 * u(rng);
    c.limits.caps.max_accel(j) = 3.0 + 20.0 * u(rng);
  }
  using shared_kinematics::SideKind;
  c.sides = {fr3::side("desk", SideKind::kSurface, {0, 0, 1}, {0, 0, 0.03 + 0.08 * u(rng)}, 0.01),
             fr3::side("front", SideKind::kSurface, {-1, 0, 0}, {0.7 + 0.3 * u(rng), 0, 0}, 0.0),
             fr3::side("left", SideKind::kSurface, {0, -1, 0}, {0, 0.3 + 0.4 * u(rng), 0}, 0.0),
             fr3::side("right", SideKind::kSurface, {0, 1, 0}, {0, -0.3 - 0.4 * u(rng), 0}, 0.0)};
  c.params.joint_limit_margin = 0.15 * u(rng);
  const Eigen::Vector3d flange(0.55, 0.0, 0.3);
  const int count = u(rng) < 0.5 ? 1 : 2;
  for (int k = 0; k < count; ++k) {
    const Eigen::Vector3d mid = flange + Eigen::Vector3d::NullaryExpr([&] { return 0.6 * u(rng) - 0.3; });
    const Eigen::Vector3d half = Eigen::Vector3d::NullaryExpr([&] { return 0.03 + 0.12 * u(rng); });
    c.obstacles.push_back(Obstacle{mid - half, mid + half});
  }
  return c;
}

// Checks each invariant of README "The guarded stream" on the step `t` from `sent`, with the arm at `read`. The bounds
// are the step_bounds of the stream at the tick.
void check_tick(const std::string& at, const RandomCase& c, GuardedStream& g, ObstacleCheck& obstacles,
                const std::vector<double>& floors, const VectorXd& sent, const VectorXd& read,
                const shared_kinematics::StepBounds& bounds, const StreamTick& t) {
  const VectorXd step = t.step.q - sent;
  const bool cut = t.step_cut || t.obstacle_cut;
  const VectorXd least = cut ? bounds.least.cwiseMin(0.0) : bounds.least;
  const VectorXd most = cut ? bounds.most.cwiseMax(0.0) : bounds.most;
  check((step.cwiseAbs().array() <= c.limits.caps.max_speed.array() * t.step.dt * (1 + 1e-9)).all(),
        at + " passes the speed cap of a joint");
  const bool may_slide = g.guard()->params().side_rule == SideRule::kTowardPart;
  const double solve_rounding = may_slide ? 1e-10 : 1e-12;  // rad
  check((step.array() >= least.array() - solve_rounding).all() && (step.array() <= most.array() + solve_rounding).all(),
        at + " passes the acceleration cap of a joint");
  check(t.step.q == t.step.q.cwiseMax(c.limits.lower.cwiseMin(sent)).cwiseMin(c.limits.upper.cwiseMax(sent)),
        at + " leaves the joint range of the stream");
  check(g.guard()->range_part(sent, t.step.q) >= 1.0 - 1e-12, at + " leaves the clip range of the guard");
  check_box(*g.guard(), t.step.q, floors);
  const auto [gaps, moves] = obstacles.point_gaps(sent, read, step);
  for (std::size_t pose = 0; pose < gaps.size(); ++pose)
    check((moves[pose].array() >= -gaps[pose].array().max(0.0) - 1e-12).all(),
          at + " moves a point toward a box farther than its gap");
  const double rounding = 2 * obstacles.params().rounding;
  check(obstacles.least_gap(t.step.q) >= std::min(obstacles.least_gap(sent), 0.0) - rounding,
        at + " takes a point at the joints sent deeper into its clearance");
  check(obstacles.least_gap(read + step) >= std::min(obstacles.least_gap(read), 0.0) - rounding,
        at + " takes a point at the joints read deeper into its clearance");
  check(g.stream().sent() == t.step.q, at + " is not the step that the stream keeps");
}

// Each step that a tick sends meets every invariant of README "The guarded stream" at once, over random cases, goals
// and tick times. The arm reads half of each step one tick late.
void check_random_streams(SideRule rule) {
  std::mt19937 rng(11);
  std::uniform_real_distribution<double> u(0.0, 1.0);
  std::normal_distribution<double> n(0.0, 1.0);
  const auto noise = [&](double size) { return VectorXd(size * VectorXd::NullaryExpr(7, [&] { return n(rng); })); };
  int obstacle_cuts = 0, guard_cuts = 0, both = 0, lines = 0, slides = 0;
  for (int run = 0; run < 25; ++run) {
    RandomCase c = random_case(rng);
    c.params.side_rule = rule;
    ObstacleCheck obstacles = flange_check(c.obstacles);
    GuardedStream g(JointStream(c.limits, 0.04), Guard(fr3::model(), c.sides, c.params),
                    StreamObstacles{obstacles, c.approach_rate});
    const VectorXd start = fr3::low() + noise(0.1);
    const std::vector<double> floors = floors_at(*g.guard(), start);
    g.stream().reset(start, 0.0);
    VectorXd read = start, goal = start;
    double now = 0.0;
    for (int tick = 0; tick < 200; ++tick) {
      if (tick % 50 == 0) goal = start + noise(0.8);
      now += kTick * (0.8 + 0.7 * u(rng));
      const VectorXd sent = g.stream().sent();
      const shared_kinematics::StepBounds bounds = g.stream().step_bounds(now);
      JointStream plain = g.stream();
      const StreamTick t = g.tick(goal, read, now);
      const std::string at = "case " + std::to_string(run) + " tick " + std::to_string(tick);
      check_tick(at, c, g, obstacles, floors, sent, read, bounds, t);
      // With no cut of the goal and no obstacle cut, the stream stepped toward the goal itself.
      if (t.step_cut && !t.obstacle_cut && !t.goal_cut) {
        const VectorXd line = plain.step(goal, now).q - sent, step = t.step.q - sent;
        const double part = step.dot(line) / line.squaredNorm();
        const bool on_line = part >= 0.0 && part < 1.0 && (step - part * line).norm() <= 1e-12;
        check(on_line || rule == SideRule::kTowardPart, at + " leaves the line of the stream step");
        ++(on_line ? lines : slides);
      }
      obstacle_cuts += t.obstacle_cut;
      guard_cuts += t.step_cut;
      both += t.obstacle_cut && t.step_cut;
      read += 0.5 * (t.step.q - read);
    }
  }
  check(obstacle_cuts > 0 && guard_cuts > 0 && both > 0 && (rule == SideRule::kWholeStep ? lines : slides) > 0,
        "the cases do not reach each cut: " + std::to_string(obstacle_cuts) + " obstacle, " +
            std::to_string(guard_cuts) + " guard, " + std::to_string(both) + " both, " + std::to_string(lines) +
            " on the line, " + std::to_string(slides) + " slides");
}

void every_step_meets_every_invariant_of_the_tick() { check_random_streams(SideRule::kWholeStep); }

void a_step_that_slides_along_a_side_meets_each_invariant_but_the_line() {
  check_random_streams(SideRule::kTowardPart);
}

// The arm hangs 4 cm under its reference, so its pads rest on the desk below a reference that is over it.
VectorXd hung(const VectorXd& q) {
  VectorXd read = q;
  read(1) += 0.10;
  return read;
}

// With the whole-step rule, the arm stops at the desk that it hangs onto. With the other rule it reaches a goal along
// the desk, and kReport names the cuts of either rule and sends the stream step.
void an_arm_that_hangs_onto_the_desk_reaches_a_goal_along_it() {
  const VectorXd start = fr3::low();
  VectorXd goal = start;
  goal(0) += 0.4;  // the base turns the hand 0.2 m along the desk
  shared_kinematics::GuardParams params;
  const auto desk_at_the_pads = [&] {
    double least = 0.0;
    const auto probe = fr3::side("desk", shared_kinematics::SideKind::kSurface, {0, 0, 1}, {0, 0, 0}, 0.0);
    for (const auto& row : Guard(fr3::model(), {probe}).distances(hung(start)).planes)
      if (row.body == "gripper") least = row.distance - row.floor;
    return fr3::side("desk", shared_kinematics::SideKind::kSurface, {0, 0, 1}, {0, 0, least}, 0.0);
  }();
  const auto left_over = [&](SideRule rule, GuardUse use) {
    params.side_rule = rule;
    GuardedStream g(stream7(), Guard(fr3::model(), {desk_at_the_pads}, params));
    JointStream plain = stream7();
    g.stream().reset(start, 0.0);
    plain.reset(start, 0.0);
    bool names_the_desk = false;
    for (int i = 1; i <= 400; ++i) {
      VectorXd aim = goal;
      aim(1) += 0.01;
      const StreamTick t = g.tick(aim, hung(g.stream().sent()), i * kTick, {}, use);
      if (use == GuardUse::kReport)
        check(t.step.q == plain.step(aim, i * kTick).q, "tick " + std::to_string(i) + " is not the stream step");
      names_the_desk |= t.step_cut && t.step_scale.slowest == "desk";
    }
    check(names_the_desk, "no tick names the desk that cuts its step");
    return std::abs(g.stream().sent()(0) - goal(0));
  };
  check(left_over(SideRule::kWholeStep, GuardUse::kEnforce) > 0.35, "the whole-step rule does not hold this arm");
  const double rest = left_over(SideRule::kTowardPart, GuardUse::kEnforce);
  check(rest < 0.02, "the base stops " + std::to_string(rest) + " rad short of a goal along the desk");
  left_over(SideRule::kTowardPart, GuardUse::kReport);
}

// With no guard, a tick sends the stream step, and the obstacle stage still keeps the flange out of a wall.
void with_no_guard_a_tick_runs_the_stream_and_the_obstacle_stage() {
  GuardedStream bare(stream7(), std::nullopt);
  JointStream plain = stream7();
  bare.stream().reset(fr3::low(), 0.0);
  plain.reset(fr3::low(), 0.0);
  for (int i = 1; i <= 100; ++i) {
    const StreamTick t = bare.tick(below_the_desk(), bare.stream().sent(), i * kTick);
    const RateStep want = plain.step(below_the_desk(), i * kTick);
    const std::string at = "tick " + std::to_string(i);
    check(t.step.q == want.q && t.step.dq == want.dq, at + " is not the stream step");
    check(!t.goal_cut && !t.step_cut && !t.obstacle_cut, at + " names a cut");
  }
  VectorXd past = fr3::low();
  past(3) = 1.0;  // past the upper limit of joint 4
  check(bare.tick(past, bare.stream().sent(), 1.01).goal_cut, "a goal past the joint range is not cut");
  ObstacleCheck wall = wall_check();
  GuardedStream kept(stream7(), std::nullopt, StreamObstacles{wall_check(), 2.0});
  kept.stream().reset(fr3::low(), 0.0);
  bool cut = false;
  for (int i = 1; i <= 200; ++i) {
    const VectorXd sent = kept.stream().sent();
    const StreamTick t = kept.tick(past_the_wall(), sent, i * kTick);
    check(wall.least_gap(t.step.q) >= std::min(wall.least_gap(sent), 0.0) - 1e-9,
          "tick " + std::to_string(i) + " goes into the wall");
    cut |= t.obstacle_cut;
  }
  check(cut, "no tick says that the obstacle check cut its step");
}

void each_call_with_no_meaning_is_refused() {
  const auto refused = [](const std::function<void()>& call) {
    try {
      call();
    } catch (const std::invalid_argument&) {
      return true;
    } catch (const std::logic_error&) {
      return true;
    }
    return false;
  };
  const RateCaps six_caps{VectorXd::Ones(6), VectorXd::Ones(6), kTick};
  const RateLimits six{six_caps, -VectorXd::Ones(6), VectorXd::Ones(6)};
  check(refused([&] { GuardedStream(JointStream(six, 0.04), Guard(fr3::model())); }), "a 6-joint stream is taken");
  const auto with = [](ObstacleCheck check, double rate) {
    GuardedStream(stream7(), Guard(fr3::model()), StreamObstacles{std::move(check), rate});
  };
  check(refused([&] { with(ObstacleCheck(fr3::six_joint_model().chain, {}, {}), 2.0); }), "a 6-joint check is taken");
  for (const double rate : {0.0, -1.0, std::nan(""), HUGE_VAL})
    check(refused([&] { with(wall_check(), rate); }), "an approach_rate of " + std::to_string(rate) + " is taken");
  GuardedStream g = boxed();
  const VectorXd q = fr3::low();
  check(refused([&] { g.tick(q, q, 1.0); }), "a tick before the reset is taken");
  g.stream().reset(q, 0.0);
  check(refused([&] { g.tick(q, VectorXd::Constant(7, std::nan("")), 1.0); }), "NaN joints read are taken");
  check(refused([&] { g.tick(VectorXd::Zero(6), q, 1.0); }), "a goal of 6 joints is taken");
  check(refused([&] { g.tick(q, VectorXd::Zero(6), 1.0); }), "6 joints read are taken");
  const ObstacleCheck six_check(fr3::six_joint_model().chain, {}, {});
  check(refused([&] { GuardedStream(stream7(), std::nullopt, StreamObstacles{six_check, 2.0}); }),
        "a 6-joint check with no guard is taken");
  GuardedStream bare(stream7(), std::nullopt);
  bare.stream().reset(q, 0.0);
  const std::vector<OtherBody> others = {{{Eigen::Vector3d(1, 0, 0), Eigen::Vector3d(1, 0, 1), 0.05}}};
  check(refused([&] { bare.tick(q, q, 1.0, others); }), "other arms with no guard are taken");
  check(refused([&] { bare.tick(q, VectorXd::Constant(7, std::nan("")), 1.0); }), "NaN joints read are taken");
  check(refused([&] { bare.tick(q, VectorXd::Zero(6), 1.0); }), "6 joints read with no guard are taken");
}

}  // namespace

int main() {
  const std::vector<std::pair<const char*, std::function<void()>>> tests = {
      {"a_random_stream_keeps_the_speed_cap_and_the_box", a_random_stream_keeps_the_speed_cap_and_the_box},
      {"a_guard_cut_keeps_the_line_of_the_stream_step", a_guard_cut_keeps_the_line_of_the_stream_step},
      {"report_sends_the_stream_steps_and_names_the_cuts", report_sends_the_stream_steps_and_names_the_cuts},
      {"a_tick_reads_the_joints_read_before_its_step", a_tick_reads_the_joints_read_before_its_step},
      {"a_tick_names_its_goal_and_the_side_that_cuts_its_step", a_tick_names_its_goal_and_the_side_that_cuts_its_step},
      {"enforce_stops_short_of_a_goal_past_the_desk", enforce_stops_short_of_a_goal_past_the_desk},
      {"a_goal_past_the_joint_range_is_cut", a_goal_past_the_joint_range_is_cut},
      {"the_obstacle_stage_keeps_the_flange_out_of_a_wall", the_obstacle_stage_keeps_the_flange_out_of_a_wall},
      {"report_sends_the_stream_steps_into_a_wall_and_names_the_cut",
       report_sends_the_stream_steps_into_a_wall_and_names_the_cut},
      {"a_guard_cut_keeps_the_obstacle_slide", a_guard_cut_keeps_the_obstacle_slide},
      {"the_obstacle_check_runs_again_on_a_cut_step", the_obstacle_check_runs_again_on_a_cut_step},
      {"every_step_meets_every_invariant_of_the_tick", every_step_meets_every_invariant_of_the_tick},
      {"a_step_that_slides_along_a_side_meets_each_invariant_but_the_line",
       a_step_that_slides_along_a_side_meets_each_invariant_but_the_line},
      {"an_arm_that_hangs_onto_the_desk_reaches_a_goal_along_it",
       an_arm_that_hangs_onto_the_desk_reaches_a_goal_along_it},
      {"with_no_guard_a_tick_runs_the_stream_and_the_obstacle_stage",
       with_no_guard_a_tick_runs_the_stream_and_the_obstacle_stage},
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
