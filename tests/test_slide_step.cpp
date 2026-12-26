// Checks Guard::slide_step and the clip of SideRule::kTowardPart on the FR3 model of tests/fr3_fixture.hpp.
// Needs only Eigen.

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "fr3_fixture.hpp"
#include "heap_count.hpp"
#include "shared_kinematics/shared_kinematics.hpp"

namespace {

using Eigen::Vector3d;
using Eigen::VectorXd;
using shared_kinematics::Body;
using shared_kinematics::ClipResult;
using shared_kinematics::Distances;
using shared_kinematics::GripperReport;
using shared_kinematics::Guard;
using shared_kinematics::GuardParams;
using shared_kinematics::HullOffset;
using shared_kinematics::Opening;
using shared_kinematics::OtherBody;
using shared_kinematics::Plane;
using shared_kinematics::Role;
using shared_kinematics::SideKind;
using shared_kinematics::SideRule;
using shared_kinematics::SideStep;

struct Failure {
  std::string what;
};

void check(bool ok, const std::string& what) {
  if (!ok) throw Failure{what};
}

std::string str(double x) {
  char text[32];
  std::snprintf(text, sizeof text, "%.4g", x);
  return text;
}

GuardParams toward_part(double joint_limit_margin = 0.0) {
  GuardParams p;
  p.side_rule = SideRule::kTowardPart;
  p.joint_limit_margin = joint_limit_margin;
  return p;
}

const std::vector<HullOffset> kOffsets = {{0.0, {0, 0, 0}}, {0.3, {0.0, 0.002, -0.001}}, {1.0, {0.001, -0.001, 0.0}}};

// The arm whose gripper meets a side at its hull, which moves with the opening.
shared_kinematics::ArmModel hull_model() { return fr3::model_with_gripper_hull(false, kOffsets); }

Vector3d hand_at(const Guard& guard, const VectorXd& q) {
  return guard.model().chain.frames(q)[fr3::kFlange] * fr3::kPadPoint;
}

Eigen::Matrix3d turn_at(const Guard& guard, const VectorXd& q) {
  return guard.model().chain.frames(q)[fr3::kFlange].linear();
}

// The joint step that moves the hand by `dx` and turns it by `turn`.
VectorXd hand_step(const Guard& guard, const VectorXd& q, const Vector3d& dx, const Vector3d& turn = Vector3d::Zero()) {
  const auto& chain = guard.model().chain;
  const auto f = chain.frames(q);
  Eigen::Matrix<double, 6, Eigen::Dynamic> jacobian;
  chain.point_jacobian(f, fr3::kFlange, f[fr3::kFlange] * fr3::kPadPoint, jacobian);
  Eigen::Matrix<double, 6, 1> twist;
  twist << dx, turn;
  return jacobian.transpose() * (jacobian * jacobian.transpose()).ldlt().solve(twist);
}

// The joints near `q` with the hand moved by `dx` and not turned.
VectorXd moved(const Guard& guard, VectorXd q, const Vector3d& dx) {
  const Vector3d goal = hand_at(guard, q) + dx;
  const Eigen::Matrix3d turn = turn_at(guard, q);
  for (int i = 0; i < 20; ++i) {
    const Eigen::AngleAxisd off(turn * turn_at(guard, q).transpose());
    q += hand_step(guard, q, goal - hand_at(guard, q), off.angle() * off.axis());
  }
  return q;
}

// The floors that clip gives to the checks of check_values on a move from `q`.
std::vector<double> clip_floors(const Guard& guard, const VectorXd& q, const std::vector<OtherBody>& others,
                                const Opening& opening) {
  const Distances at = guard.distances(q, others, opening);
  std::vector<double> floors;
  for (std::size_t k = 0; k < at.pairs.size(); ++k)
    floors.push_back(std::min(guard.self_pair_limit(static_cast<int>(k)), at.pairs[k].clearance));
  for (const auto& row : at.planes) floors.push_back(std::min(row.floor, row.distance));
  for (const auto& row : at.others) floors.push_back(std::min(guard.params().other_clearance, row.clearance));
  return floors;
}

// The most that a check falls below its clip floor at 40 points of the straight move from `from` to `to`.
double most_below(const Guard& guard, const VectorXd& from, const VectorXd& to, const std::vector<OtherBody>& others,
                  const Opening& opening) {
  const std::vector<double> floors = clip_floors(guard, from, others, opening);
  double most = 0.0;
  for (int i = 1; i <= 40; ++i) {
    const std::vector<double> values = guard.check_values(from + i / 40.0 * (to - from), others, opening);
    for (std::size_t k = 0; k < values.size(); ++k) most = std::max(most, floors[k] - values[k]);
  }
  return most;
}

// A random tick with one to three sides that touch the arm, or sit up to 3 cm off it or 1 cm inside it.
struct Scene {
  std::vector<Plane> sides;
  VectorXd sent, read, next;
  double dt = 0.0;
  Opening opening;
  std::vector<OtherBody> others;
};

Scene random_scene(std::mt19937& rng, const shared_kinematics::ArmModel& model, bool other_body, double step_scale) {
  std::normal_distribution<double> n(0.0, 1.0);
  std::uniform_real_distribution<double> u(0.0, 1.0);
  const auto draw = [&](double size) { return VectorXd::NullaryExpr(7, [&] { return size * n(rng); }).eval(); };
  Scene s;
  s.sent = fr3::low() + draw(0.3);
  for (int j = 0; j < 7; ++j) s.sent(j) = std::clamp(s.sent(j), fr3::kLower[j], fr3::kUpper[j]);
  s.dt = std::vector<double>{0.001, 0.004, 0.01}[static_cast<int>(3 * u(rng))];
  s.next = s.sent + draw(step_scale * s.dt);
  s.read = u(rng) < 0.5 ? s.sent : VectorXd(s.sent + draw(0.01));
  s.opening = Opening(u(rng));
  const int count = 1 + static_cast<int>(3 * u(rng));
  for (int i = 0; i < count; ++i) {
    const Vector3d normal = i == 0 ? Vector3d::UnitZ() : Vector3d(n(rng), n(rng), n(rng)).normalized();
    const double allowance = i == 0 && u(rng) < 0.5 ? 0.01 : 0.0;
    Plane side{"side" + std::to_string(i), SideKind::kSurface, normal, 0.0, allowance, -0.005};
    double least = std::numeric_limits<double>::infinity();
    const Guard probe(model, {side});
    for (const auto& row : probe.distances(s.sent, {}, s.opening).planes)
      least = std::min(least, row.distance - row.floor);
    side.d = -least + (u(rng) < 0.3 ? 0.0 : 0.04 * u(rng) - 0.01);
    s.sides.push_back(side);
  }
  if (other_body) {
    // A ball that the hand is near.
    const Vector3d way = Vector3d(n(rng), n(rng), n(rng)).normalized();
    const Vector3d at = hand_at(Guard(model), s.sent) + (0.06 + 0.08 * u(rng)) * way;
    s.others.push_back({{at, at + Vector3d(0, 0, 0.05), 0.02}});
  }
  return s;
}

// The capsule ends and hull corners of a body in the frame of its link, each with its radius, at the gripper opening.
std::vector<std::pair<Vector3d, double>> points_of(const Body& body, double opening) {
  if (body.hull.rows() == 0)
    return {{body.capsule.a, body.capsule.radius}, {body.capsule.b, body.capsule.radius}};
  Vector3d offset = Vector3d::Zero();
  for (std::size_t i = 1; i < body.hull_offsets.size(); ++i) {
    const HullOffset &a = body.hull_offsets[i - 1], &b = body.hull_offsets[i];
    if (opening >= a.opening && opening <= b.opening)
      offset = a.offset + (opening - a.opening) / (b.opening - a.opening) * (b.offset - a.offset);
  }
  std::vector<std::pair<Vector3d, double>> points;
  for (int k = 0; k < body.hull.rows(); ++k) points.push_back({body.hull.row(k).transpose() + offset, 0.0});
  return points;
}

// The speed toward `side` that the box allows a point of `body` at `distance` from it, m/s.
double speed_of_the_box(const GuardParams& p, const Plane& side, const Body& body, double distance) {
  const bool pad = body.role == Role::kPad;
  const double allowance = pad ? side.pad_allowance : side.rigid_allowance;
  const double over = distance + allowance;
  if (over <= 0) return 0.0;
  if (!pad || allowance <= 0) return p.approach_gain * over;
  return over < allowance ? p.touch_speed * over / allowance : p.touch_speed + p.approach_gain * distance;
}

// The most that a point of a part goes toward a side on the step `dq` of dt s past the speed that the box allows
// there, m: from the velocity of each point, apart from the code of the guard.
double most_past_the_speed(const Guard& guard, const VectorXd& q, const VectorXd& dq, double dt, double opening) {
  const auto& chain = guard.model().chain;
  const auto f = chain.frames(q);
  double most = -std::numeric_limits<double>::infinity();
  for (const Plane& side : guard.planes())
    for (const Body& body : guard.model().bodies) {
      if (!body.in_planes) continue;
      for (const auto& [local, radius] : points_of(body, opening)) {
        const Vector3d at = f[body.capsule.link] * local;
        const double approach = -side.n.dot(chain.point_velocity(f, body.capsule.link, at, dq));
        const double speed = speed_of_the_box(guard.params(), side, body, side.n.dot(at) + side.d - radius);
        if (approach > 0) most = std::max(most, approach - speed * dt);
      }
    }
  return most;
}

// Every random step stays over the clip floors of its start, over its whole line, and within the speeds of the box.
void a_random_step_keeps_the_floors_of_clip_and_the_speeds_of_the_box() {
  std::mt19937 rng(1);
  const shared_kinematics::ArmModel model = hull_model();
  int slid = 0, near_other = 0;
  double deepest = 0.0, fastest = 0.0;
  for (int trial = 0; trial < 4000; ++trial) {
    const Scene s = random_scene(rng, model, trial % 3 == 0, 1.5);
    const Guard guard(model, s.sides), without_sides(model);
    const SideStep out = guard.slide_step(s.sent, s.read, s.next, s.dt, s.others, s.opening);
    const VectorXd step = out.q - s.sent;
    slid += out.slid;
    deepest = std::max(deepest, most_below(guard, s.sent, out.q, s.others, s.opening));
    for (const VectorXd& q : {s.sent, s.read}) {
      fastest = std::max(fastest, most_past_the_speed(guard, q, step, s.dt, s.opening.start));
      const double scale = without_sides.speed_scale(q, step, s.dt, s.others, s.opening).s;
      check(scale > 1.0 - 1e-9, "trial " + std::to_string(trial) + " goes toward the other body at 1 / " + str(scale));
      near_other += without_sides.speed_scale(q, s.next - s.sent, s.dt, s.others, s.opening).s < 1.0;
    }
    check(step.cwiseAbs().maxCoeff() <= (s.next - s.sent).cwiseAbs().maxCoeff() * (1 + 1e-12),
          "trial " + std::to_string(trial) + " turns a joint farther than the fastest joint of the step");
  }
  std::cout << "  " << slid << " of 4000 steps slide; deepest " << deepest * 1e9 << " nm below a floor, "
            << fastest * 1e9 << " nm past a speed\n";
  check(slid > 1500 && near_other > 100, "the scenes seldom meet a side or the other body");
  check(deepest < 2e-9, "a step goes " + str(deepest) + " m below a clip floor");
  check(fastest < 1e-10, "a step goes " + str(fastest) + " m past the speed of the box");
}

// A step for the openings that a gripper report gives keeps the floors and the speeds at each opening on the way to the
// commanded one. A step for the measured opening alone does not.
void a_step_keeps_the_floors_at_each_opening_to_the_commanded_one() {
  std::mt19937 rng(3);
  std::uniform_real_distribution<double> u(0.0, 1.0);
  const shared_kinematics::ArmModel model = hull_model();
  int slid = 0;
  double deepest = 0.0, fastest = 0.0, deepest_at_measured = 0.0;
  for (int trial = 0; trial < 1500; ++trial) {
    const Scene s = random_scene(rng, model, false, 1.5);
    const Guard guard(model, s.sides);
    const double measured = s.opening.start, commanded = u(rng);
    const GripperReport report(measured, commanded, 0.0);
    const std::vector<double> floors = clip_floors(guard, s.sent, {}, report.to_commanded(0.0));
    const SideStep out = guard.slide_step(s.sent, s.read, s.next, s.dt, {}, report.to_commanded(0.0));
    const SideStep at_measured = guard.slide_step(s.sent, s.read, s.next, s.dt, {}, report.measured(0.0));
    slid += out.slid;
    for (int i = 0; i <= 8; ++i) {
      const double opening = measured + i / 8.0 * (commanded - measured);
      const std::vector<double> values = guard.check_values(out.q, {}, opening);
      const std::vector<double> alone = guard.check_values(at_measured.q, {}, opening);
      for (std::size_t k = 0; k < values.size(); ++k) {
        deepest = std::max(deepest, floors[k] - values[k]);
        deepest_at_measured = std::max(deepest_at_measured, floors[k] - alone[k]);
      }
      for (const VectorXd& q : {s.sent, s.read})
        fastest = std::max(fastest, most_past_the_speed(guard, q, out.q - s.sent, s.dt, opening));
    }
  }
  std::cout << "  " << slid << " of 1500 steps slide; deepest " << deepest * 1e9 << " nm below a floor, "
            << fastest * 1e9 << " nm past a speed; " << deepest_at_measured * 1e6
            << " um below with the measured opening alone\n";
  check(slid > 500, "the scenes seldom meet a side");
  check(deepest < 2e-9, "a step goes " + str(deepest) + " m below a floor");
  check(fastest < 1e-10, "a step goes " + str(fastest) + " m past the speed of the box");
  check(deepest_at_measured > 1e-7, "the commanded opening changes no step");
}

// A step far larger than one of a control loop can use up the passes of the slide. It still keeps the speeds of the box,
// the range of each joint, and each floor to path_tolerance.
void a_step_too_large_to_settle_keeps_the_speeds_and_the_range() {
  std::mt19937 rng(17);
  const shared_kinematics::ArmModel model = hull_model();
  int slid = 0;
  double deepest = 0.0, fastest = 0.0, outside = 0.0;
  for (int trial = 0; trial < 3000; ++trial) {
    const Scene s = random_scene(rng, model, false, 400.0);
    const Guard guard(model, s.sides);
    const SideStep out = guard.slide_step(s.sent, s.read, s.next, s.dt, {}, s.opening);
    slid += out.slid;
    deepest = std::max(deepest, most_below(guard, s.sent, out.q, {}, s.opening));
    for (const VectorXd& q : {s.sent, s.read})
      fastest = std::max(fastest, most_past_the_speed(guard, q, out.q - s.sent, s.dt, s.opening.start));
    for (int j = 0; j < 7; ++j)
      outside = std::max({outside, fr3::kLower[j] - out.q(j), out.q(j) - fr3::kUpper[j]});
  }
  std::cout << "  " << slid << " of 3000 large steps slide; deepest " << deepest * 1e6 << " um below a floor, "
            << fastest * 1e6 << " um past a speed, " << outside * 1e6 << " urad out of the range\n";
  check(slid > 500, "the large steps seldom slide");
  check(deepest < GuardParams().path_tolerance, "a step goes " + str(deepest) + " m below a clip floor");
  check(fastest < 1e-10, "a step goes " + str(fastest) + " m past the speed of the box");
  check(outside < 1e-10, "a step goes " + str(outside) + " rad out of the range of a joint");
}

// A desk that the pads are `over` meters above at low(), and no other part touches first. The clip of the
// whole-step rule and speed_scale stop a push into it.
Guard on_the_desk(double over = 0.0, std::vector<Plane> more = {}, GuardParams params = toward_part()) {
  shared_kinematics::ArmModel model = fr3::model();
  model.bodies.erase(std::remove_if(model.bodies.begin(), model.bodies.end(),
                                    [](const Body& body) { return body.capsule.name == "gripper"; }),
                     model.bodies.end());
  const double height = hand_at(Guard(model), fr3::low()).z() - over;
  more.insert(more.begin(), {"desk", SideKind::kSurface, Vector3d::UnitZ(), -height, 0.0, 0.0});
  return Guard(model, more, params);
}

void a_step_that_no_side_cuts_comes_back_bit_for_bit() {
  const Guard guard = on_the_desk(), boxless(fr3::model());
  const VectorXd q = fr3::low(), up = q + hand_step(guard, q, {0.0005, 0, 0.0005});
  for (const Guard* g : {&guard, &boxless}) {
    const SideStep out = g->slide_step(q, q, up, 0.001);
    check(out.q == up && !out.slid && !out.slowest && out.part == 1.0, "a free step changes");
  }
  check(guard.slide_step(q, q, q, 0.001).q == q, "a step of 0 changes");
}

// The arm hangs 3 mm under its reference, so it rests on the desk below a reference that is over it.
void an_arm_that_hangs_onto_the_desk_goes_on_along_it() {
  const Guard guard = on_the_desk(0.003);
  VectorXd sent = fr3::low();
  const Vector3d start = hand_at(guard, sent);
  const VectorXd goal = moved(guard, sent, {0, 0.1, -0.003});
  double whole_step_scale = 0.0;
  for (int tick = 0; tick < 300; ++tick) {
    const VectorXd read = moved(guard, sent, {0, 0, -0.0035});
    const double most = (goal - sent).cwiseAbs().maxCoeff();
    const VectorXd next = sent + std::min(1.0, 0.005 / most) * (goal - sent);
    whole_step_scale = std::max(whole_step_scale, guard.speed_scale(read, next - sent, 0.01).s);
    sent = guard.slide_step(sent, read, next, 0.01).q;
  }
  const Vector3d went = hand_at(guard, sent) - start;
  check(whole_step_scale < 0.2, "speed_scale does not hold this arm: " + str(whole_step_scale));
  check(std::abs(went.y() - 0.1) < 0.002, "the hand goes " + str(1e3 * went.y()) + " mm of 100 along the desk");
  check(std::abs(went.x()) < 0.002, "the hand goes " + str(1e3 * went.x()) + " mm aside");
}

// A push straight into the desk leaves the hand where it is, over 20 000 ticks, and lets it neither drift nor shake.
void a_push_straight_into_the_desk_gives_no_motion() {
  const Guard guard = on_the_desk();
  VectorXd sent = fr3::low();
  const Vector3d start = hand_at(guard, sent);
  const Eigen::Matrix3d turn = turn_at(guard, sent);
  Vector3d settled = start;
  double shake = 0.0;
  Guard::Scratch scratch;
  SideStep out;
  for (int tick = 0; tick < 20000; ++tick) {
    // The push follows the hand, so what it leaves along the desk would add up.
    const VectorXd next = sent + hand_step(guard, sent, {0, 0, -0.0005});
    guard.slide_step(sent, sent, next, 0.001, scratch, out);
    sent = out.q;
    if (tick == 10000) settled = hand_at(guard, sent);
    if (tick > 10000) shake = std::max(shake, (hand_at(guard, sent) - settled).norm());
  }
  const Vector3d went = hand_at(guard, sent) - start;
  const double tilt = Eigen::AngleAxisd(turn.transpose() * turn_at(guard, sent)).angle();
  // 20 000 ticks push 10 m into the desk.
  std::cout << "  a push of 10 m moves the hand " << 1e3 * went.norm() << " mm and turns it " << 1e3 * tilt
            << " mrad\n";
  check(went.head<2>().norm() < 0.003, "the hand goes " + str(1e3 * went.head<2>().norm()) + " mm along the desk");
  check(shake < 0.002, "the hand goes " + str(1e3 * shake) + " mm in the second half");
  check(std::abs(went.z()) < 1e-6, "the hand goes " + str(1e3 * went.z()) + " mm off the desk");
  check(tilt < 0.01, "the hand turns " + str(tilt) + " rad");
}

void a_fixed_target_under_the_desk_comes_to_a_full_stop() {
  const Guard guard = on_the_desk();
  VectorXd sent = fr3::low();
  const VectorXd goal = moved(guard, sent, {0, 0, -0.03});
  VectorXd settled;
  for (int tick = 0; tick < 6000; ++tick) {
    const double most = (goal - sent).cwiseAbs().maxCoeff();
    sent = guard.slide_step(sent, sent, sent + std::min(1.0, 0.002 / most) * (goal - sent), 0.004).q;
    if (tick == 3000) settled = sent;
  }
  check((sent - settled).cwiseAbs().maxCoeff() < 1e-9,
        "the joints move " + str((sent - settled).cwiseAbs().maxCoeff()) + " rad after 3000 ticks");
  check((hand_at(guard, sent) - hand_at(guard, fr3::low())).norm() < 0.003, "the hand leaves its place");
}

void an_arm_past_a_floor_goes_back_and_along_and_not_deeper() {
  const Guard guard = on_the_desk(-0.004);
  const VectorXd q = fr3::low();
  const auto step = [&](const Vector3d& dx) {
    const SideStep out = guard.slide_step(q, q, q + hand_step(guard, q, dx), 0.01);
    return Vector3d(hand_at(guard, out.q) - hand_at(guard, q));
  };
  check((step({0, 0, 0.002}) - Vector3d(0, 0, 0.002)).norm() < 2e-5, "the arm does not go back");
  check((step({0, 0.002, -0.002}) - Vector3d(0, 0.002, 0)).norm() < 2e-5, "the arm does not go along");
  check(step({0, 0.002, -0.002}).z() > -2e-9, "the arm goes deeper");
}

// A redundant arm can also raise a fingertip by a swing of the elbow, when the side sees the tip at another pose than
// the hand. A slide raises the hand and leaves the elbow.
void a_push_into_the_desk_does_not_swing_the_elbow() {
  std::mt19937 rng(9);
  std::normal_distribution<double> n(0.0, 1.0);
  const Guard guard = on_the_desk();
  const VectorXd q = fr3::low();
  const VectorXd next = q + hand_step(guard, q, {0, 0.001, -0.001});
  for (int trial = 0; trial < 200; ++trial) {
    // The arm reads up to about 0.1 rad off its reference, on the desk.
    VectorXd read = q + 0.04 * VectorXd::NullaryExpr(7, [&] { return n(rng); });
    read = moved(guard, read, {0, 0, hand_at(guard, q).z() - hand_at(guard, read).z()});
    const SideStep out = guard.slide_step(q, read, next, 0.001);
    const double moves = (hand_at(guard, out.q) - hand_at(guard, q)).y();
    check(out.slid && moves > 0.0007, "the hand goes " + str(1e3 * moves) + " mm of 1 along the desk");
  }
  // A target 20 mm under the desk, turned a little, from an arm on the desk.
  for (int trial = 0; trial < 200; ++trial) {
    const VectorXd to = moved(guard, q, {0.02 * n(rng), 0.02 * n(rng), -0.02}) +
                        0.02 * VectorXd::NullaryExpr(7, [&] { return n(rng); });
    const VectorXd end = guard.clip(q, to).q;
    const double swing = (end - to).cwiseAbs().maxCoeff();
    check(swing < 0.3, "clip turns a joint " + str(swing) + " rad off a target 20 mm under the desk");
  }
}

void a_corner_of_two_sides_leaves_the_way_along_both() {
  const double wall = hand_at(Guard(fr3::model()), fr3::low()).x();
  const Guard guard =
      on_the_desk(0.0, {{"wall", SideKind::kSurface, Vector3d(-1, 0, 0), wall, 0.0, 0.0}});
  const VectorXd q = fr3::low();
  const SideStep out = guard.slide_step(q, q, q + hand_step(guard, q, {0.002, 0.002, -0.002}), 0.01);
  const Vector3d went = hand_at(guard, out.q) - hand_at(guard, q);
  check((went - Vector3d(0, 0.002, 0)).norm() < 2e-5, "the hand goes " + str(1e3 * went.x()) + ", " +
                                                          str(1e3 * went.y()) + ", " + str(1e3 * went.z()) + " mm");
}

// A turn of the hand would take a corner of the gripper under the desk that it stands on. The hand rises, and the turn
// goes on.
void a_turn_at_the_desk_lifts_the_hand() {
  const shared_kinematics::ArmModel model = fr3::model_with_gripper_hull(true);
  Plane desk{"desk", SideKind::kSurface, Vector3d::UnitZ(), 0.0, 0.0, 0.0};
  const VectorXd q = fr3::low();
  desk.d = -Guard(model, {desk}).distances(q).planes.front().distance;
  const Guard guard(model, {desk});
  int slid = 0;
  for (double by : {-0.01, 0.01}) {
    const VectorXd next = q + hand_step(guard, q, Vector3d::Zero(), {by, 0, 0});
    const SideStep out = guard.slide_step(q, q, next, 0.01);
    const double angle = Eigen::AngleAxisd(turn_at(guard, q).transpose() * turn_at(guard, out.q)).angle();
    slid += out.slid;
    if (out.slid) check(hand_at(guard, out.q).z() > hand_at(guard, q).z() + 1e-5, "the hand does not rise");
    check(angle > 0.0095, "the hand turns " + str(angle) + " of 0.01 rad");
    check(most_below(guard, q, out.q, {}, 0.0) < 2e-9, "the turn takes a part under the desk");
  }
  check(slid >= 1, "no turn meets the desk");
}

void a_slide_keeps_the_joint_range() {
  std::mt19937 rng(5);
  const shared_kinematics::ArmModel model = hull_model();
  int at_limit = 0;
  for (int trial = 0; trial < 2000; ++trial) {
    Scene s = random_scene(rng, model, false, 1.5);
    const int j = trial % 7;
    const double limit = trial % 2 ? fr3::kLower[j] + 0.05 : fr3::kUpper[j] - 0.05;
    s.next(j) += limit - s.sent(j);
    s.sent(j) = limit;
    const Guard guard(model, s.sides, toward_part(0.05));
    const VectorXd q = guard.slide_step(s.sent, s.read, s.next, s.dt, {}, s.opening).q;
    for (int i = 0; i < 7; ++i)
      check(q(i) >= std::min(guard.joint_lower()(i), s.sent(i)) - 1e-10 &&
                q(i) <= std::max(guard.joint_upper()(i), s.sent(i)) + 1e-10,
            "trial " + std::to_string(trial) + " takes joint " + std::to_string(i) + " out of its range");
    at_limit += std::abs(q(j) - limit) < 1e-10;
  }
  check(at_limit > 200, "the steps seldom end at a joint limit");
}

// With the step bounds of a limiter, a slide turns each joint between its bound and rest, and keeps the floors.
void a_slide_keeps_the_step_bounds() {
  std::mt19937 rng(11);
  std::uniform_real_distribution<double> u(0.0, 1.0);
  const shared_kinematics::ArmModel model = hull_model();
  int slid = 0, past_without = 0;
  for (int trial = 0; trial < 2000; ++trial) {
    const Scene s = random_scene(rng, model, false, 1.5);
    const Guard guard(model, s.sides);
    const VectorXd wish = s.next - s.sent;
    // Bounds that hold the wish, as a limiter gives them.
    shared_kinematics::StepBounds bounds{wish, wish};
    for (int j = 0; j < 7; ++j) {
      bounds.least(j) -= 0.002 * s.dt * u(rng);
      bounds.most(j) += 0.002 * s.dt * u(rng);
    }
    const auto past = [&](const SideStep& out) {
      const VectorXd step = out.q - s.sent;
      return std::max((step - bounds.most.cwiseMax(0.0)).maxCoeff(), (bounds.least.cwiseMin(0.0) - step).maxCoeff());
    };
    const SideStep out = guard.slide_step(s.sent, s.read, s.next, s.dt, {}, s.opening, &bounds);
    check(past(out) < 1e-10, "trial " + std::to_string(trial) + " turns a joint " + str(past(out)) + " past its bound");
    check(most_below(guard, s.sent, out.q, {}, s.opening) < 2e-9, "a bounded slide goes below a floor");
    for (const VectorXd& q : {s.sent, s.read})
      check(most_past_the_speed(guard, q, out.q - s.sent, s.dt, s.opening.start) < 1e-10,
            "a bounded slide goes past the speed of the box");
    slid += out.slid;
    past_without += past(guard.slide_step(s.sent, s.read, s.next, s.dt, {}, s.opening)) > 1e-6;
  }
  check(slid > 500 && past_without > 100, "the bounds seldom hold a slide: " + std::to_string(slid) + " slides, " +
                                              std::to_string(past_without) + " past a bound without them");
}

void a_self_pair_cuts_the_step_on_its_line() {
  const Guard guard(fr3::model());
  std::mt19937 rng(6);
  int cut = 0;
  for (int trial = 0; trial < 3000 && cut < 30; ++trial) {
    const VectorXd a = fr3::random_q(rng), b = fr3::random_q(rng);
    const ClipResult whole = guard.clip(a, b);
    if (!whole.self_bound || whole.fraction < 0.01) continue;
    // A step that starts just before the stop on the line of the move.
    const VectorXd q = a + (whole.fraction - 0.002) * (b - a), to = q + 0.01 * (b - a);
    const ClipResult clip = guard.clip(q, to);
    if (!clip.self_bound) continue;
    ++cut;
    const SideStep out = guard.slide_step(q, q, to, 0.01);
    check(!out.slid && std::abs(out.part - clip.fraction) < 0.02,
          "slide_step keeps " + str(out.part) + " of the step, and clip " + str(clip.fraction));
    check((out.q - (q + out.part * (to - q))).norm() < 1e-12, "the step leaves its line");
  }
  check(cut == 30, "the steps seldom meet a self pair");
}

GuardParams sliding_pairs(SideRule rule = SideRule::kTowardPart) {
  GuardParams p;
  p.side_rule = rule;
  p.self_slides = true;
  return p;
}

// `model` with `count` of its self pairs at their limits at `q`, or up to 2 mm over them, and the other pairs free.
shared_kinematics::ArmModel at_pair_limits(shared_kinematics::ArmModel model, const VectorXd& q, int count,
                                           std::mt19937& rng) {
  std::uniform_real_distribution<double> u(0.0, 1.0);
  const Distances at = Guard(model).distances(q);
  std::vector<int> order(model.self.pairs.size());
  std::iota(order.begin(), order.end(), 0);
  std::shuffle(order.begin(), order.end(), rng);
  for (int i = 0; i < static_cast<int>(order.size()); ++i) {
    shared_kinematics::SelfPair& pair = model.self.pairs[order[i]];
    pair.gripper = false;
    const double over = u(rng) < 0.5 ? 0.0 : 0.002 * u(rng);
    pair.clearance = i < count ? std::max(0.0, at.pairs[order[i]].clearance - over) : 0.0;
  }
  return model;
}

int below_their_limits(const Guard& guard, const VectorXd& from, const VectorXd& to, const Scene& s) {
  const std::vector<double> floors = clip_floors(guard, from, s.others, s.opening);
  const std::vector<double> values = guard.check_values(to, s.others, s.opening);
  int below = 0;
  for (std::size_t k = 0; k < guard.model().self.pairs.size(); ++k) below += values[k] < floors[k] - 1e-9;
  return below;
}

// One to three self pairs at their limits, with and without sides and another body. The end of each step keeps every
// floor. A self clearance curves along a line, so between two of its points a step can dip below by less than 1 um.
void a_slide_along_self_pairs_keeps_each_floor() {
  std::mt19937 rng(31);
  const shared_kinematics::ArmModel arm = fr3::model_with_flange_pairs(hull_model());
  for (SideRule rule : {SideRule::kTowardPart, SideRule::kWholeStep}) {
    int steps_slid = 0, clips_slid = 0, several = 0, with_a_side = 0;
    double end_deepest = 0.0, step_deepest = 0.0, clip_deepest = 0.0, fastest = 0.0;
    for (int trial = 0; trial < 2000; ++trial) {
      Scene s = random_scene(rng, arm, trial % 5 == 0, trial % 2 ? 1.5 : 15.0);
      if (trial % 3 == 0) s.sides.clear();
      const Guard guard(at_pair_limits(arm, s.sent, 1 + trial % 3, rng), s.sides, sliding_pairs(rule));
      const SideStep step = guard.slide_step(s.sent, s.read, s.next, s.dt, s.others, s.opening);
      const ClipResult clip = guard.clip(s.sent, s.next, s.others, s.opening);
      if (trial % 2) {
        step_deepest = std::max(step_deepest, most_below(guard, s.sent, step.q, s.others, s.opening));
        const std::vector<double> floors = clip_floors(guard, s.sent, s.others, s.opening);
        const std::vector<double> values = guard.check_values(step.q, s.others, s.opening);
        for (std::size_t k = 0; k < values.size(); ++k) end_deepest = std::max(end_deepest, floors[k] - values[k]);
      }
      clip_deepest = std::max(clip_deepest, most_below(guard, s.sent, clip.q, s.others, s.opening));
      for (const VectorXd& q : {s.sent, s.read})
        fastest = std::max(fastest, most_past_the_speed(guard, q, step.q - s.sent, s.dt, s.opening.start));
      check((step.q - s.sent).cwiseAbs().maxCoeff() <= (s.next - s.sent).cwiseAbs().maxCoeff() * (1 + 1e-12),
            "a step turns a joint farther than the fastest joint of the wish");
      const int below = below_their_limits(guard, s.sent, s.next, s);
      steps_slid += step.slid && below > 0;
      clips_slid += clip.slid && clip.self_bound;
      several += clip.slid && below > 1;
      with_a_side += clip.slid && clip.self_bound && !clip.bound_sides.empty();
    }
    std::cout << "  " << steps_slid << " steps and " << clips_slid << " clips of 2000 slide at a self pair, " << several
              << " at several, " << with_a_side << " at a side too; deepest " << step_deepest * 1e9 << " nm and "
              << clip_deepest * 1e6 << " um below a floor\n";
    check(steps_slid > 500 && clips_slid > 500 && several > 200 && with_a_side > 50, "the moves seldom slide");
    check(end_deepest < 2e-9, "a step ends " + str(end_deepest) + " m below a floor");
    check(step_deepest < 1e-6, "a step goes " + str(step_deepest) + " m below a floor");
    check(clip_deepest < GuardParams().path_tolerance, "a clip goes " + str(clip_deepest) + " m below a floor");
    check(fastest < 1e-10, "a step goes " + str(fastest) + " m past the speed of the box");
  }
}

// The camera is at its limit to link 5. The target asks for motion along the limit, and into it or away from it.
void a_target_along_or_away_from_the_own_link_moves_the_arm() {
  std::mt19937 rng(37);
  std::normal_distribution<double> n(0.0, 1.0);
  const shared_kinematics::ArmModel arm = fr3::model_with_flange_pairs();
  const std::size_t pair = arm.self.pairs.size() - 1;
  for (int trial = 0; trial < 200; ++trial) {
    const VectorXd q = fr3::low() + 0.2 * VectorXd::NullaryExpr(7, [&] { return n(rng); });
    const Distances at = Guard(arm).distances(q);
    shared_kinematics::ArmModel model = arm;
    model.self.pairs = {arm.self.pairs[pair]};
    model.self.pairs[0].clearance = at.pairs[pair].clearance;
    const Guard slides(model, {}, sliding_pairs()), stops(model, {}, toward_part());
    const VectorXd up = at.pairs[pair].gradient.normalized();
    VectorXd along = VectorXd::NullaryExpr(7, [&] { return n(rng); });
    along = 0.004 * (along - along.dot(up) * up).normalized();
    const VectorXd into = q + along - 0.002 * up, away = q + along + 0.002 * up;
    shared_kinematics::HoldCount count;
    const ClipResult clip = slides.clip(q, into);
    count.hold(clip);
    check(clip.slid && clip.self_bound && count.self_pairs() == 1, "the count does not see a self pair that slides");
    check((clip.q - q).dot(along) > 0.5 * along.squaredNorm(), "a clip along the own link does not move");
    check((stops.clip(q, into).q - q).norm() < 0.1 * along.norm(), "the arm does not stop without self_slides");
    const SideStep step = slides.slide_step(q, q, into, 0.01);
    check(step.slid && !step.slowest, "a step at a self pair names a side");
    check((step.q - q).dot(along) > 0.5 * along.squaredNorm(), "a step along the own link does not move");
    check(slides.clip(q, away).q == away && slides.slide_step(q, q, away, 0.01).q == away,
          "a move away from the own link is cut");
  }
}

void a_step_after_the_first_takes_no_heap_memory() {
  std::mt19937 rng(7);
  const shared_kinematics::ArmModel model = hull_model();
  const Guard box_guard(model, fr3::box());
  const shared_kinematics::ArmModel paired = at_pair_limits(fr3::model_with_flange_pairs(model), fr3::low(), 3, rng);
  const Guard pair_guard(paired, fr3::box(), sliding_pairs());
  for (const auto& [guard_at, other_body] :
       {std::pair{&box_guard, false}, std::pair{&box_guard, true}, std::pair{&pair_guard, true}}) {
    const Guard& guard = *guard_at;
    std::vector<Scene> scenes;
    for (int i = 0; i < 400; ++i) {
      scenes.push_back(random_scene(rng, model, other_body, 1.5));
      // The pad within 2 cm of the desk of the box, on both sides of its floor.
      scenes.back().sent = moved(guard, fr3::low(), {0, 0, -0.05 + 0.02 * (i % 20 - 10) / 10.0});
      scenes.back().read = scenes.back().sent + 0.002 * VectorXd::Ones(7);
      scenes.back().next = scenes.back().sent + 0.005 * VectorXd::Random(7);
    }
    Guard::Scratch scratch;
    SideStep out;
    int slid = 0;
    const auto call = [&](const Scene& s) {
      guard.slide_step(s.sent, s.read, s.next, s.dt, scratch, out, s.others, s.opening);
      slid += out.slid;
    };
    // The first step sizes the storage also when it is 0 or free.
    Scene still = scenes.front(), free = scenes.front();
    still.next = still.sent;
    free.sent = free.read = moved(guard, fr3::low(), {0, 0, 0.2});
    free.next = free.sent + 1e-6 * VectorXd::Ones(7);
    for (const Scene& first : {scenes.front(), still, free}) {
      scratch = {};
      slid = 0;
      call(first);
      const long before = heap_allocations;
      for (const Scene& s : scenes) call(s);
      const long made = heap_allocations - before;
      check(slid > 100, "only " + std::to_string(slid) + " steps slide");
      check(made == 0, "400 steps make " + std::to_string(made) + " heap allocations");
    }
  }
}

// ---- clip ------------------------------------------------------------------------------------------------

// Every random clip stays over its floors on the whole line, ends in the joint range, and is no farther from its target
// than the stop at the side.
void a_random_clip_keeps_its_floors() {
  std::mt19937 rng(8);
  const shared_kinematics::ArmModel model = hull_model();
  int slid = 0;
  double deepest = 0.0;
  for (int trial = 0; trial < 1500; ++trial) {
    const Scene s = random_scene(rng, model, trial % 3 == 0, 15.0);
    const Guard guard(model, s.sides, toward_part());
    const ClipResult out = guard.clip(s.sent, s.next, s.others, s.opening);
    deepest = std::max(deepest, most_below(guard, s.sent, out.q, s.others, s.opening));
    for (int j = 0; j < 7; ++j)
      check(out.q(j) >= fr3::kLower[j] - 1e-9 && out.q(j) <= fr3::kUpper[j] + 1e-9, "a clip leaves the joint range");
    slid += out.slid;
  }
  std::cout << "  " << slid << " of 1500 clips slide; deepest " << deepest * 1e6 << " um below a floor\n";
  check(slid > 300, "the clips seldom slide");
  check(deepest < 0.001, "a clip goes " + str(deepest) + " m below a floor");
}

void a_clip_of_a_push_into_the_desk_keeps_the_hand_over_its_target() {
  const auto miss = [](const Guard& guard) {
    const VectorXd from = moved(guard, fr3::low(), {0, 0, 0.02}), to = moved(guard, fr3::low(), {0.01, 0.01, -0.03});
    const ClipResult out = guard.clip(from, to);
    check(out.bound_sides == std::vector<std::string>{"desk"}, "the desk does not bind");
    return Vector3d(hand_at(guard, out.q) - hand_at(guard, to));
  };
  const Vector3d now = miss(on_the_desk()), before = miss(on_the_desk(0.0, {}, GuardParams{}));
  std::cout << "  " << 1e3 * now.head<2>().norm() << " mm aside of the target, and " << 1e3 * before.head<2>().norm()
            << " mm with the whole-step rule\n";
  check(now.head<2>().norm() < 0.002, "the hand ends " + str(1e3 * now.head<2>().norm()) + " mm aside of its target");
  check(before.head<2>().norm() > 3 * now.head<2>().norm(), "the whole-step rule has no slip to compare with");
  check(std::abs(now.z() - 0.03) < 1e-4, "the hand ends " + str(1e3 * (now.z() - 0.03)) + " mm over the desk");
}

// A long move that starts and ends on the desk can dip under it just after its start. The slide holds that dip too, so
// the move does not stop there. No clip is worse than the slide of the whole-step rule by more than 2 mm.
void a_long_clip_along_the_desk_does_not_stop_at_its_start() {
  std::mt19937 rng(10);
  std::normal_distribution<double> n(0.0, 1.0);
  const Guard guard = on_the_desk(), whole = on_the_desk(0.0, {}, GuardParams{});
  const VectorXd q = fr3::low();
  int moves = 0;
  for (int trial = 0; trial < 1500; ++trial) {
    const VectorXd turned = q + 0.4 * VectorXd::NullaryExpr(7, [&] { return n(rng); });
    const VectorXd to =
        moved(guard, turned, {0, 0, hand_at(guard, q).z() - hand_at(guard, turned).z() + 0.01 * n(rng)});
    if (guard.range_part(q, to) < 1.0) continue;
    const ClipResult clip = guard.clip(q, to), before = whole.clip(q, to);
    if (clip.bound_sides != std::vector<std::string>{"desk"} || clip.self_bound || before.self_bound) continue;
    ++moves;
    // The turn of the hand counts as the motion of a point 3 m away, as in the guard.
    const auto miss = [&](const VectorXd& end) {
      const double turn = Eigen::AngleAxisd(turn_at(guard, end).transpose() * turn_at(guard, to)).angle();
      return std::hypot((hand_at(guard, end) - hand_at(guard, to)).norm(), 3.0 * turn);
    };
    check(miss(clip.q) < miss(before.q) + 0.002,
          "trial " + std::to_string(trial) + " ends " + str(1e3 * miss(clip.q)) + " mm off its target, and " +
              str(1e3 * miss(before.q)) + " with the whole-step rule");
  }
  check(moves > 200, "only " + std::to_string(moves) + " moves meet the desk");
}

void a_guard_of_nine_joints_refuses_a_slide() {
  std::vector<shared_kinematics::Link> links = {{"base", -1, Eigen::Isometry3d::Identity(), -1, Vector3d::UnitZ()}};
  for (int j = 0; j < 9; ++j)
    links.push_back({"link" + std::to_string(j), j, fr3::origin(0.1, 0, 0, 0.3), j, Vector3d::UnitZ()});
  shared_kinematics::ArmModel model;
  model.chain = shared_kinematics::Chain(links);
  const auto refused = [](const std::function<void()>& call) {
    try {
      call();
    } catch (const std::invalid_argument&) {
      return true;
    }
    return false;
  };
  const VectorXd q = VectorXd::Zero(9);
  const Guard guard(model);
  check(refused([&] { guard.slide_step(q, q, q, 0.01); }), "slide_step takes 9 joints");
  check(refused([&] { Guard(model, {}, toward_part()); }), "a guard with the rule toward_part takes 9 joints");
}

// The line to the target stops at the side between two points of the check of the move. The slide starts from that stop.
void a_clip_that_stops_between_two_points_of_its_check_slides_from_the_stop() {
  const Plane side{"side", SideKind::kSurface, Vector3d::UnitZ(), 0.068835486149817382, 0.0, -0.005};
  const Guard guard(fr3::model(), {side}, toward_part());
  VectorXd from(7), to(7);
  from << 0.63815688015263161, 0.91528105530533099, 0.13025871661795441, -2.8933776039551895, 0.059383611290841867,
      2.4325172083428592, 0.46744407422908257;
  to << 0.63704268325952074, 0.79805944842791077, 0.52232332820665628, -1.8977399942105617, 0.10319839706455178,
      2.4507315516195192, 0.32606502705402085;
  const ClipResult r = guard.clip(from, to, {}, Opening(1.0));
  check(r.slid && r.bound_sides == std::vector<std::string>{"side"}, "the clip does not slide along the side");
  check(most_below(guard, from, r.q, {}, Opening(1.0)) < 1e-6, "the slide goes past the floor of the side");
}

}  // namespace

int main() {
  const std::vector<std::pair<const char*, std::function<void()>>> tests = {
      {"a_random_step_keeps_the_floors_of_clip_and_the_speeds_of_the_box",
       a_random_step_keeps_the_floors_of_clip_and_the_speeds_of_the_box},
      {"a_step_keeps_the_floors_at_each_opening_to_the_commanded_one",
       a_step_keeps_the_floors_at_each_opening_to_the_commanded_one},
      {"a_step_too_large_to_settle_keeps_the_speeds_and_the_range",
       a_step_too_large_to_settle_keeps_the_speeds_and_the_range},
      {"a_step_that_no_side_cuts_comes_back_bit_for_bit", a_step_that_no_side_cuts_comes_back_bit_for_bit},
      {"an_arm_that_hangs_onto_the_desk_goes_on_along_it", an_arm_that_hangs_onto_the_desk_goes_on_along_it},
      {"a_push_straight_into_the_desk_gives_no_motion", a_push_straight_into_the_desk_gives_no_motion},
      {"a_fixed_target_under_the_desk_comes_to_a_full_stop", a_fixed_target_under_the_desk_comes_to_a_full_stop},
      {"an_arm_past_a_floor_goes_back_and_along_and_not_deeper",
       an_arm_past_a_floor_goes_back_and_along_and_not_deeper},
      {"a_push_into_the_desk_does_not_swing_the_elbow", a_push_into_the_desk_does_not_swing_the_elbow},
      {"a_corner_of_two_sides_leaves_the_way_along_both", a_corner_of_two_sides_leaves_the_way_along_both},
      {"a_turn_at_the_desk_lifts_the_hand", a_turn_at_the_desk_lifts_the_hand},
      {"a_clip_that_stops_between_two_points_of_its_check_slides_from_the_stop",
       a_clip_that_stops_between_two_points_of_its_check_slides_from_the_stop},
      {"a_slide_keeps_the_joint_range", a_slide_keeps_the_joint_range},
      {"a_slide_keeps_the_step_bounds", a_slide_keeps_the_step_bounds},
      {"a_self_pair_cuts_the_step_on_its_line", a_self_pair_cuts_the_step_on_its_line},
      {"a_slide_along_self_pairs_keeps_each_floor", a_slide_along_self_pairs_keeps_each_floor},
      {"a_target_along_or_away_from_the_own_link_moves_the_arm",
       a_target_along_or_away_from_the_own_link_moves_the_arm},
      {"a_step_after_the_first_takes_no_heap_memory", a_step_after_the_first_takes_no_heap_memory},
      {"a_random_clip_keeps_its_floors", a_random_clip_keeps_its_floors},
      {"a_clip_of_a_push_into_the_desk_keeps_the_hand_over_its_target",
       a_clip_of_a_push_into_the_desk_keeps_the_hand_over_its_target},
      {"a_long_clip_along_the_desk_does_not_stop_at_its_start",
       a_long_clip_along_the_desk_does_not_stop_at_its_start},
      {"a_guard_of_nine_joints_refuses_a_slide", a_guard_of_nine_joints_refuses_a_slide},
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
