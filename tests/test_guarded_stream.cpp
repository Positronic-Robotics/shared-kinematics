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
using shared_kinematics::RateLimits;
using shared_kinematics::RateStep;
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
  return JointStream(RateLimits{VectorXd::Constant(7, kSpeed), VectorXd::Constant(7, 12.0), lower, upper, kTick},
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
  const Guard& guard = g.guard();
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
  limits.max_speed << kSpeed, 1.0, kSpeed, 0.6, kSpeed, 1.5, kSpeed;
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
    check((t.step.cwiseAbs().array() <= limits.max_speed.array() * kTick).all(),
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

// kEnforce stops above the desk and says that the goal is cut.
void enforce_stops_short_of_a_goal_past_the_desk() {
  GuardedStream g = boxed();
  const std::vector<double> floors = floors_at(g.guard(), fr3::low());
  g.stream().reset(fr3::low(), 0.0);
  StreamTick t;
  for (int i = 1; i <= 300; ++i) {
    t = g.tick(below_the_desk(), g.stream().sent(), i * kTick);
    check_box(g.guard(), t.step.q, floors);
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

// A wall 8 cm to the left of the flange and the pad point at low(), and three points of the flange in its check.
ObstacleCheck wall_check() {
  LinkPoints flange{fr3::kFlange, Eigen::Matrix3Xd(3, 3), VectorXd::Constant(3, 0.03), 0.01};
  flange.points << 0, 0, 0, 0, 0, 0, 0, 0.08, 0.155;
  ObstacleCheckParams params;
  params.reach = 1.3;  // the flange is up to 1.17 m from joint 1
  return ObstacleCheck(fr3::chain(), {flange}, {Obstacle{{0.3, 0.12, 0.0}, {0.9, 0.3, 0.6}}},
                       Eigen::Isometry3d::Identity(), params);
}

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
  const RateLimits six{VectorXd::Ones(6), VectorXd::Ones(6), -VectorXd::Ones(6), VectorXd::Ones(6), kTick};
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
}

}  // namespace

int main() {
  const std::vector<std::pair<const char*, std::function<void()>>> tests = {
      {"a_random_stream_keeps_the_speed_cap_and_the_box", a_random_stream_keeps_the_speed_cap_and_the_box},
      {"a_guard_cut_keeps_the_line_of_the_stream_step", a_guard_cut_keeps_the_line_of_the_stream_step},
      {"report_sends_the_stream_steps_and_names_the_cuts", report_sends_the_stream_steps_and_names_the_cuts},
      {"enforce_stops_short_of_a_goal_past_the_desk", enforce_stops_short_of_a_goal_past_the_desk},
      {"a_goal_past_the_joint_range_is_cut", a_goal_past_the_joint_range_is_cut},
      {"the_obstacle_stage_keeps_the_flange_out_of_a_wall", the_obstacle_stage_keeps_the_flange_out_of_a_wall},
      {"report_sends_the_stream_steps_into_a_wall_and_names_the_cut",
       report_sends_the_stream_steps_into_a_wall_and_names_the_cut},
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
