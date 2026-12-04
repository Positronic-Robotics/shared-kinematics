// Checks the oracles of the clip fuzz target (tests/fuzz) and replays its seeds and its named finds.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <ctime>
#include <functional>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "fuzz/oracle.hpp"
#include "fuzz/seeds.hpp"

namespace {

using clip_fuzz::Case;
using clip_fuzz::Finding;
using Eigen::Vector3d;
using Eigen::VectorXd;
using shared_kinematics::ClipResult;
using shared_kinematics::Guard;

struct Failure {
  std::string what;
};

void check(bool ok, const std::string& what) {
  if (!ok) throw Failure{what};
}

bool has(const std::vector<Finding>& findings, clip_fuzz::Oracle oracle, const std::string& part) {
  return std::any_of(findings.begin(), findings.end(),
                     [&](const Finding& f) { return f.oracle == oracle && f.what.find(part) != std::string::npos; });
}

std::string listed(const std::vector<Finding>& findings) {
  std::string out;
  for (const Finding& f : findings) out += std::string(" [") + clip_fuzz::name(f.oracle) + (f.known ? " known" : "") + ": " + f.what + "]";
  return out;
}

Case seed(const std::string& name) {
  for (const auto& [n, c] : clip_fuzz::seed_cases())
    if (n == name) return c;
  throw Failure{"no seed " + name};
}

// Both URDFs give the frames of the fixture chain: the driver's, which the core reads, and franka_description's,
// which O2 reads.
void the_urdf_fk_matches_the_fixture_chain() {
  const shared_kinematics::Chain chain = fr3::chain();
  for (const clip_fuzz::UrdfChain* urdf : {&clip_fuzz::fr3_urdf(), &clip_fuzz::franka_urdf()}) {
    const std::vector<std::string> joints = {"joint1", "joint2", "joint3", "joint4", "joint5", "joint6", "joint7"};
    check(urdf->joint_names() == joints, "a URDF does not have the 7 revolute joints in order");
    if (urdf == &clip_fuzz::fr3_urdf())
      for (int j = 0; j < 7; ++j)
        check(urdf->lower_limits()(j) == fr3::kLower[j] && urdf->upper_limits()(j) == fr3::kUpper[j],
              "the URDF limits of joint " + std::to_string(j + 1) + " differ from the fixture");
    std::mt19937 rng(3);
    std::vector<clip_fuzz::Frame> frames;
    double worst = 0.0;
    for (int trial = 0; trial < 100; ++trial) {
      const VectorXd q = fr3::random_q(rng);
      urdf->frames({}, q, frames);
      const auto ours = chain.frames(q);
      for (int i = 0; i < chain.link_count(); ++i) {
        const clip_fuzz::Frame& f = frames[urdf->index_of(chain.link(i).name)];
        worst = std::max({worst, (f.t - ours[i].translation()).norm(), (f.r - ours[i].linear()).norm()});
      }
    }
    check(worst < 1e-12, "a URDF FK differs from the fixture chain by " + std::to_string(worst));
  }
}

void a_case_survives_encode_and_decode() {
  for (const auto& [name, c] : clip_fuzz::seed_cases()) {
    const auto bytes = clip_fuzz::encode(c);
    const Case back = clip_fuzz::decode(bytes.data(), bytes.size());
    check(clip_fuzz::encode(back) == bytes, name + " does not encode back to its bytes");
    const clip_fuzz::Scene a = clip_fuzz::scene_of(c), b = clip_fuzz::scene_of(back);
    check((a.q_from - b.q_from).cwiseAbs().maxCoeff() < 1e-8 && (a.q_to - b.q_to).cwiseAbs().maxCoeff() < 1e-8,
          name + " decodes to other joints");
    check(a.planes.size() == b.planes.size() && a.others.size() == b.others.size(), name + " decodes to another box");
  }
}

// The tuned fields come last, so an input written before them decodes to the same case.
void an_input_without_the_tuned_fields_decodes_the_same() {
  for (const auto& [name, c] : clip_fuzz::seed_cases()) {
    if (c.tuned % 2) continue;
    auto bytes = clip_fuzz::encode(c);
    check(bytes.back() == 0, name + " ends in a tuned byte other than 0");
    bytes.pop_back();
    const Case back = clip_fuzz::decode(bytes.data(), bytes.size());
    check(clip_fuzz::encode(back) == clip_fuzz::encode(c), name + " decodes to another case without its last byte");
  }
}

// P1 holds on the guard: it takes each valid parameter set and refuses each other one.
void p1_matches_the_parameter_checks_of_the_guard() {
  constexpr double nan = std::numeric_limits<double>::quiet_NaN(), inf = std::numeric_limits<double>::infinity();
  const std::vector<std::pair<double shared_kinematics::GuardParams::*, double>> changes = {
      {&shared_kinematics::GuardParams::joint_limit_margin, 0.05},
      {&shared_kinematics::GuardParams::joint_limit_margin, 1.44},
      {&shared_kinematics::GuardParams::joint_limit_margin, 1.5},
      {&shared_kinematics::GuardParams::joint_limit_margin, -1e-300},
      {&shared_kinematics::GuardParams::joint_limit_margin, nan},
      {&shared_kinematics::GuardParams::gripper_clearance, -0.01},
      {&shared_kinematics::GuardParams::gripper_clearance, inf},
      {&shared_kinematics::GuardParams::approach_gain, 0.0},
      {&shared_kinematics::GuardParams::approach_gain, -inf},
      {&shared_kinematics::GuardParams::touch_speed, nan},
      {&shared_kinematics::GuardParams::touch_speed, 0.5},
  };
  int refused = 0;
  for (const auto& [field, value] : changes) {
    shared_kinematics::GuardParams p;
    p.*field = value;
    const auto fault = clip_fuzz::params_refusal(p);
    check(!fault, fault.value_or(""));
    refused += !clip_fuzz::params_valid(p);
  }
  check(refused == 7, "params_valid refuses " + std::to_string(refused) + " of the 7 invalid sets");
}

void each_seed_passes_the_oracles() {
  for (const auto& [name, c] : clip_fuzz::seed_cases()) {
    const auto findings = clip_fuzz::run(c);
    const bool clean = std::all_of(findings.begin(), findings.end(), [](const Finding& f) { return f.known; });
    check(clean, name + " gives" + listed(findings));
  }
}

// The seed moves stop where the test of tests/test_guard.cpp expects, so each seed reaches its part of clip.
void the_seeds_bind_what_their_names_say() {
  const auto clip = [](const std::string& name) {
    const clip_fuzz::Scene s = clip_fuzz::scene_of(seed(name));
    return Guard(clip_fuzz::rig_model(s.base_pose), s.planes, s.params).clip(s.q_from, s.q_to, s.others);
  };
  check(clip("wall_in_front").bound_sides == std::vector<std::string>{"p0"}, "the wall does not bind");
  check(clip("slide_along_the_desk").slid, "the move does not slide");
  check(clip("corner").bound_sides.size() == 2, "the corner does not bind two sides");
  check(clip("other_arm_crosses").others_bound == std::vector<int>{0}, "the other arm does not bind");
  check(clip("capsules_ahead").others_bound == std::vector<int>{0}, "the capsules do not bind");
  check(!clip("rig_box_down").bound_sides.empty(), "the rig box does not bind");
}

void o2_finds_a_committed_move_through_a_wall() {
  const clip_fuzz::Scene s = clip_fuzz::scene_of(seed("wall_in_front"));
  const Guard guard(clip_fuzz::rig_model(s.base_pose), s.planes, s.params);
  ClipResult through;
  through.q = s.q_to;
  const auto findings = clip_fuzz::check(guard, s, through);
  check(has(findings, clip_fuzz::Oracle::kO2, "below a floor"), "O2 lets the pad through the wall:" + listed(findings));
}

void o2_finds_a_committed_move_through_another_body() {
  const clip_fuzz::Scene s = clip_fuzz::scene_of(seed("other_arm_crosses"));
  const Guard guard(clip_fuzz::rig_model(s.base_pose), s.planes, s.params);
  ClipResult through;
  through.q = s.q_to;
  const auto findings = clip_fuzz::check(guard, s, through);
  check(has(findings, clip_fuzz::Oracle::kO2, "below a floor"), "O2 lets the arm through the other arm:" + listed(findings));
}

void o1_finds_an_unslid_target_off_the_move() {
  const clip_fuzz::Scene s = clip_fuzz::scene_of(seed("self_only_far"));
  const Guard guard(clip_fuzz::rig_model(s.base_pose), s.planes, s.params);
  ClipResult off = guard.clip(s.q_from, s.q_to, s.others);
  off.q(0) += 0.01;
  check(has(clip_fuzz::check(guard, s, off), clip_fuzz::Oracle::kO1, "off the move"), "O1 takes a target off the move");
}

// Clip keeps a target past a joint limit at the margin inside it, and the oracles take the result.
void a_target_past_a_joint_limit_stops_the_margin_inside_it() {
  check(clip_fuzz::run(seed("past_a_joint_limit")).empty(), "the seed past a joint limit gives findings");
  for (double margin : {0.0, 0.01, 0.05, 0.1, 0.3}) {
    clip_fuzz::Scene s = clip_fuzz::scene_of(seed("past_a_joint_limit"));
    s.params.joint_limit_margin = margin;
    const Guard guard(clip_fuzz::rig_model(s.base_pose), s.planes, s.params);
    const ClipResult r = guard.clip(s.q_from, s.q_to, s.others);
    check(r.q(3) == guard.model().chain.upper_limits()(3) - margin, "joint 4 does not stop the margin inside its limit");
    const auto findings = clip_fuzz::check(guard, s, r);
    check(findings.empty(), "a margin of " + std::to_string(margin) + " gives" + listed(findings));
  }
}

void o1_finds_a_target_past_a_joint_limit() {
  for (double margin : {0.0, 0.05}) {
    clip_fuzz::Scene s = clip_fuzz::scene_of(seed("past_a_joint_limit"));
    s.params.joint_limit_margin = margin;
    const Guard guard(clip_fuzz::rig_model(s.base_pose), s.planes, s.params);
    ClipResult past = guard.clip(s.q_from, s.q_to, s.others);
    past.q(3) += margin + 0.01;
    const auto findings = clip_fuzz::check(guard, s, past);
    check(has(findings, clip_fuzz::Oracle::kO1, "past a joint limit") &&
              std::none_of(findings.begin(), findings.end(), [](const Finding& f) { return f.known; }),
          "O1 takes a target past a joint limit:" + listed(findings));
  }
}

// One check along a move of fraction s, with the slope of the fastest point of a 34 m move. It sits at -tolerance
// on [0.49, 0.51], with a V of `depth` more at `at`.
struct Dip {
  double tolerance, at, depth;
  static constexpr double kRate = 34.0;
  mutable double s = 0.0;
  int count() const { return 1; }
  double limit(int) const { return 0.0; }
  double rate(int, const VectorXd&) const { return kRate; }
  void pose(const VectorXd& q) const { s = q(0); }
  double value(int) const {
    const double plateau = std::min(0.5, kRate * std::max(0.0, std::abs(s - 0.5) - 0.01)) - tolerance;
    return plateau - std::max(0.0, depth - kRate * std::abs(s - at));
  }
};

// Between two samples a check falls at most kSampleSpacing below floor - tolerance, so O2 finds this dip anywhere.
void o2_finds_a_narrow_dip_on_a_fast_move_wherever_it_lies() {
  const double tolerance = 0.001, depth = clip_fuzz::kSlack + 0.7 * clip_fuzz::kSampleSpacing;
  const VectorXd from = VectorXd::Zero(7), to = VectorXd::Unit(7, 0);
  for (int i = 0; i < 400; ++i) {
    const Dip dip{tolerance, 0.5 + i * 2.5e-8, depth};
    const clip_fuzz::Sweep walk = clip_fuzz::sweep(dip, from, to, tolerance);
    check(walk.worst < -tolerance - clip_fuzz::kSlack,
          "O2 misses a dip " + std::to_string(depth * 1e3) + " mm past the tolerance at " + std::to_string(dip.at));
  }
}

// The FR3 checks as O2 reads them, with each sample that the sweep takes.
struct Recorded {
  const clip_fuzz::Geometry& g;
  double from, length;  // joint 1 at the move start, and its change on the move
  mutable double s = 0.0;
  mutable std::vector<std::vector<std::pair<double, double>>> samples;  // per check: the move fraction and the value
  int count() const { return g.count(); }
  double limit(int k) const { return g.limit(k); }
  double rate(int k, const VectorXd& dq) const { return g.rate(k, dq); }
  void pose(const VectorXd& q) const {
    g.pose(q);
    s = (q(0) - from) / length;
  }
  double value(int k) const {
    const double v = g.value(k);
    samples.resize(g.count());
    samples[k].emplace_back(s, v);
    return v;
  }
};

// Each FR3 check sits at its floor with no tolerance, so the sweep takes its least step. A self pair changes at
// the speed of its two sides, and still falls at most kSampleSpacing between two samples.
void o2_samples_each_fr3_check_within_the_spacing() {
  clip_fuzz::Scene s = clip_fuzz::scene_of(seed("self_only_far"));
  clip_fuzz::ArmShape shape = clip_fuzz::fr3_shape();
  for (clip_fuzz::PartPair& pair : shape.pairs) {
    pair.clearance = 1.0;
    pair.gripper = false;
  }
  const clip_fuzz::Geometry geometry(clip_fuzz::franka_urdf(), shape, s);
  const VectorXd dq = 0.01 * VectorXd::Unit(7, 0);
  const Recorded recorded{geometry, s.q_from(0), dq(0), 0.0, {}};
  const clip_fuzz::Sweep walk = clip_fuzz::sweep(recorded, s.q_from, s.q_from + dq, 0.0);
  check(walk.finite, "a check is not finite");
  int self_checks = 0;
  for (int k = 0; k < geometry.count(); ++k) {
    const auto& at = recorded.samples[k];
    const double floor = std::min(at.front().second, geometry.limit(k)), rate = geometry.rate(k, dq);
    self_checks += geometry.limit(k) == 1.0;
    for (std::size_t i = 1; i <= at.size(); ++i) {
      const auto [s0, v0] = at[i - 1];
      const double s1 = i < at.size() ? at[i].first : 1.0;
      const double fall = std::min(floor, v0) - (v0 - rate * (s1 - s0));
      check(fall <= clip_fuzz::kSampleSpacing * (1 + 1e-9),
            "check " + std::to_string(k) + " can fall " + std::to_string(fall * 1e3) + " mm between samples at " +
                std::to_string(s0) + " and " + std::to_string(s1));
    }
  }
  check(self_checks > 0, "the scene has no self pair");
}

// O2 before it read its own model: the model of the guard, on the links of the O2 chain.
clip_fuzz::ArmShape shape_of_core(const shared_kinematics::ArmModel& m) {
  const clip_fuzz::UrdfChain& urdf = clip_fuzz::franka_urdf();
  const auto part = [&](const shared_kinematics::Capsule& c, bool pad, bool in_planes) {
    return clip_fuzz::Part{c.name, urdf.index_of(m.chain.link(c.link).name), c.a, c.b, c.radius, pad, in_planes};
  };
  clip_fuzz::ArmShape out;
  for (const auto& c : m.self.capsules) out.self.push_back(part(c, false, true));
  for (const auto& p : m.self.pairs) out.pairs.push_back({p.name, p.a, p.b, m.self.clearance, p.gripper});
  for (const auto& b : m.bodies) out.bodies.push_back(part(b.capsule, b.role == shared_kinematics::Role::kPad, b.in_planes));
  return out;
}

// The O2 model and the rig model of the fixture have the same capsules, pairs, clearances and bounded bodies.
void the_o2_model_is_the_fixture_model() {
  const clip_fuzz::ArmShape ours = clip_fuzz::fr3_shape(), core = shape_of_core(clip_fuzz::rig_model());
  // A self capsule has no role: only the bodies keep the pad and in_planes fields.
  const auto same = [](const std::vector<clip_fuzz::Part>& a, const std::vector<clip_fuzz::Part>& b, bool roles,
                       const std::string& what) {
    check(a.size() == b.size(), what + ": " + std::to_string(a.size()) + " and " + std::to_string(b.size()) + " parts");
    std::vector<clip_fuzz::Frame> f;
    clip_fuzz::franka_urdf().frames({}, fr3::low(), f);
    for (std::size_t i = 0; i < a.size(); ++i) {
      const Vector3d a0 = f[a[i].link].of(a[i].a), a1 = f[a[i].link].of(a[i].b), b0 = f[b[i].link].of(b[i].a),
                     b1 = f[b[i].link].of(b[i].b);
      // A segment has no direction.
      const double apart = std::min(std::max((a0 - b0).norm(), (a1 - b1).norm()), std::max((a0 - b1).norm(), (a1 - b0).norm()));
      check(apart < 1e-12 && a[i].radius == b[i].radius &&
                (!roles || (a[i].pad == b[i].pad && a[i].in_planes == b[i].in_planes)),
            what + " part " + std::to_string(i) + " differs");
    }
  };
  same(ours.self, core.self, false, "the self capsules");
  same(ours.bodies, core.bodies, true, "the bodies");
  // O2 checks every pair; the pairs with a clearance above 0 are the list of the guard.
  const auto listed = [](const clip_fuzz::ArmShape& shape) {
    std::vector<std::string> out;
    for (const auto& p : shape.pairs)
      if (p.gripper || p.clearance > 0) out.push_back(p.name + (p.gripper ? " gripper" : " " + std::to_string(p.clearance)));
    std::sort(out.begin(), out.end());
    return out;
  };
  const std::vector<std::string> ours_pairs = listed(ours), core_pairs = listed(core);
  check(ours_pairs == core_pairs, "the self pairs differ");
}

// A fault in the guard's model: clip commits a move, O2 with the guard's model takes it, and O2 with its own model
// finds it below a floor.
void only_the_own_model_finds(const shared_kinematics::ArmModel& faulty, const VectorXd& from, const VectorXd& to) {
  clip_fuzz::Scene s;
  s.q_from = from;
  s.q_to = to;
  const Guard guard(faulty, s.planes, s.params);
  const ClipResult r = guard.clip(s.q_from, s.q_to, s.others);
  const clip_fuzz::Geometry trusting(clip_fuzz::franka_urdf(), shape_of_core(faulty), s);
  const clip_fuzz::Sweep before = clip_fuzz::sweep(trusting, s.q_from, r.q, s.params.path_tolerance);
  check(before.worst >= -s.params.path_tolerance - clip_fuzz::kSlack,
        "O2 with the guard's model finds the move " + std::to_string(-before.worst * 1e3) + " mm below a floor");
  const auto findings = clip_fuzz::check(guard, s, r);
  check(has(findings, clip_fuzz::Oracle::kO2, "below a floor"), "O2 takes the committed move:" + listed(findings));
}

VectorXd joints(std::initializer_list<double> values) {
  VectorXd q(7);
  std::copy(values.begin(), values.end(), q.data());
  return q;
}

void o2_finds_a_self_pair_that_the_model_of_the_guard_drops() {
  shared_kinematics::ArmModel faulty = clip_fuzz::rig_model();
  auto& pairs = faulty.self.pairs;
  pairs.erase(std::remove_if(pairs.begin(), pairs.end(), [](const auto& p) { return p.name == "link1-link7"; }),
              pairs.end());
  only_the_own_model_finds(faulty, joints({0.3171, -0.0383, 1.9722, -1.9316, -1.6930, 3.8642, -2.1889}),
                           joints({0.9707, 0.7809, -0.0010, -2.7903, 1.4316, 2.7188, -1.9098}));
}

// The fold of python/shared_kinematics/tests/test_guard.py from HOME toward FOLD_INTO_LINK1 brings the gripper to
// link1.
void o2_finds_a_gripper_pair_that_the_model_of_the_guard_drops() {
  shared_kinematics::ArmModel faulty = clip_fuzz::rig_model();
  auto& pairs = faulty.self.pairs;
  pairs.erase(std::remove_if(pairs.begin(), pairs.end(), [](const auto& p) { return p.name == "link1-gripper"; }),
              pairs.end());
  only_the_own_model_finds(faulty, joints({0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785}),
                           joints({0.1066, 1.5678, -0.2401, -3.0123, 0.1487, 0.811, 1.0041}));
}

void o2_finds_a_self_capsule_that_the_model_of_the_guard_makes_too_thin() {
  shared_kinematics::ArmModel faulty = clip_fuzz::rig_model();
  for (auto& c : faulty.self.capsules)
    if (c.name == "link7" && c.radius == 0.04) c.radius = 0.02;
  only_the_own_model_finds(faulty, joints({0.9801, 0.4311, 1.1087, -0.9546, 0.0053, 2.7809, 1.7554}),
                           joints({0.8729, 0.0689, -2.5219, -2.7662, -2.7958, 2.5195, 2.2078}));
}

// Clip keeps joint 6 at its lower limit. q_from + 1 * (q - q_from) rounds 1 ulp below that limit, and O1 must not
// count the clamp of that point as a cut.
void o1_takes_a_move_that_ends_on_a_joint_limit() {
  clip_fuzz::Scene s;
  s.q_from = joints({-2.8348782133644534, 1.429313284435215, -1.7914455783869245, -0.0078805888716200201,
                     1.80267980228655, 2.9291937236812369, 2.5607476916425091});
  s.q_to = s.q_from;
  s.q_to(5) = 0.0;
  const Guard guard(clip_fuzz::rig_model(), s.planes, s.params);
  const ClipResult r = guard.clip(s.q_from, s.q_to, s.others);
  check(r.q(5) == fr3::kLower[5], "joint 6 does not stop at its lower limit");
  check((s.q_from + (r.q - s.q_from))(5) < fr3::kLower[5], "the move end does not round past the limit");
  const auto findings = clip_fuzz::check(guard, s, r);
  check(findings.empty(), "the move gives" + listed(findings));
}

// The swept capsules of the core hold the second arm at every O2 sample of its move, for each parameter set.
void the_swept_capsules_of_the_core_hold_the_second_arm() {
  std::mt19937 rng(7);
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  for (int trial = 0; trial < 40; ++trial) {
    clip_fuzz::ArmMove move;
    move.base_pose.translation() = Vector3d(2 * u(rng), 2 * u(rng), 0.0);
    move.base_pose.linear() = clip_fuzz::turn(3 * u(rng), 0.0, 0.0);
    move.q_a = fr3::random_q(rng);
    move.q_b = trial % 2 ? fr3::random_q(rng) : VectorXd(move.q_a + 0.05 * VectorXd::Random(7));
    const shared_kinematics::GuardParams params = clip_fuzz::params_of(trial);
    const auto swept = Guard(clip_fuzz::rig_model(move.base_pose), {}, params).swept_capsules(move.q_a, move.q_b);
    const clip_fuzz::Cover c = clip_fuzz::cover(clip_fuzz::franka_urdf(), clip_fuzz::fr3_shape(), move, swept);
    check(c.excess <= clip_fuzz::kCoverTolerance, "trial " + std::to_string(trial) + ": " + c.body + " reaches " +
                                                     std::to_string(c.excess * 1e3) + " mm out at " +
                                                     std::to_string(c.at));
  }
}

// The cover check at every sample of the move: no sample skipped. A body that no capsule holds gets the least excess.
clip_fuzz::Cover cover_of_every_sample(const clip_fuzz::ArmMove& move, const shared_kinematics::OtherBody& capsules) {
  using namespace clip_fuzz;
  const UrdfChain& urdf = franka_urdf();
  const ArmShape& shape = fr3_shape();
  Cover out;
  const VectorXd dq = move.q_b - move.q_a;
  double longest = 0.0;
  for (const Part& b : shape.bodies)
    longest = std::max(longest, urdf.reach(b.link, std::max(b.a.norm(), b.b.norm())).dot(dq.cwiseAbs()));
  const int steps = static_cast<int>(std::clamp(std::ceil(longest / kArmSpacing), 1.0, kMostArmSamples));
  std::vector<Frame> f;
  std::vector<std::size_t> holder(shape.bodies.size(), 0);
  for (int k = 0; k <= steps; ++k) {
    const double s = static_cast<double>(k) / steps;
    urdf.frames({move.base_pose.linear(), move.base_pose.translation()}, move.q_a + s * dq, f);
    for (std::size_t i = 0; i < shape.bodies.size(); ++i) {
      const Part& b = shape.bodies[i];
      const auto out_of = [&](std::size_t j) { return outside(f[b.link].of(b.a), f[b.link].of(b.b), b.radius, capsules[j]); };
      if (holder[i] < capsules.size() && out_of(holder[i]) <= kCoverTolerance) continue;
      double least = std::numeric_limits<double>::infinity();
      for (std::size_t j = 0; j < capsules.size(); ++j)
        if (out_of(j) < least) least = out_of(j), holder[i] = j;
      if (least > kCoverTolerance && least > out.excess) out = {least, s, b.name};
    }
  }
  return out;
}

// Cover skips the samples at which each body surely stays in its capsule. With faults in the swept capsules, it finds
// what a check of every sample finds: the same excess, at the same sample, on the same body.
void the_cover_finds_what_a_check_of_every_sample_finds() {
  const std::vector<std::pair<std::string, std::function<void(shared_kinematics::OtherBody&)>>> faults = {
      {"none", [](shared_kinematics::OtherBody&) {}},
      {"3% thinner", [](shared_kinematics::OtherBody& o) { for (auto& w : o) w.radius *= 0.97; }},
      {"one capsule 2 cm off", [](shared_kinematics::OtherBody& o) { o[o.size() / 3].a.x() += 0.02, o[o.size() / 3].b.x() += 0.02; }},
      {"every 5th dropped", [](shared_kinematics::OtherBody& o) {
         shared_kinematics::OtherBody kept;
         for (std::size_t j = 0; j < o.size(); ++j)
           if (j % 5 != 4) kept.push_back(o[j]);
         o = kept;
       }},
  };
  std::mt19937 rng(11);
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  int found = 0;
  for (int trial = 0; trial < 8; ++trial) {
    clip_fuzz::ArmMove move;
    move.base_pose.translation() = Vector3d(2 * u(rng), 2 * u(rng), 0.0);
    move.q_a = fr3::random_q(rng);
    move.q_b = move.q_a + 0.6 * VectorXd::Random(7);
    const auto swept = Guard(clip_fuzz::rig_model(move.base_pose), {}, clip_fuzz::params_of(trial))
                           .swept_capsules(move.q_a, move.q_b);
    for (const auto& [name, fault] : faults) {
      shared_kinematics::OtherBody capsules = swept;
      fault(capsules);
      const clip_fuzz::Cover fast = clip_fuzz::cover(clip_fuzz::franka_urdf(), clip_fuzz::fr3_shape(), move, capsules);
      const clip_fuzz::Cover every = cover_of_every_sample(move, capsules);
      const std::string what = "trial " + std::to_string(trial) + ", " + name + ": ";
      check((fast.excess > clip_fuzz::kCoverTolerance) == (every.excess > clip_fuzz::kCoverTolerance),
            what + "cover finds " + std::to_string(fast.excess) + ", every sample " + std::to_string(every.excess));
      if (every.excess <= clip_fuzz::kCoverTolerance) continue;
      ++found;
      check(fast.excess == every.excess && fast.at == every.at && fast.body == every.body,
            what + "cover finds " + fast.body + " at " + std::to_string(fast.at) + ", every sample " + every.body +
                " at " + std::to_string(every.at));
    }
  }
  check(found >= 12, "the faults give only " + std::to_string(found) + " finds");
}

// A fault in the swept capsules of the second arm: clip keeps its clearance to them, O2 with the old checks takes the
// move, and the cover check of O2 finds the fault.
void only_the_cover_finds(const std::function<void(clip_fuzz::Scene&)>& fault) {
  clip_fuzz::Scene s = clip_fuzz::scene_of(seed("other_arm_crosses"));
  fault(s);
  const Guard guard(clip_fuzz::rig_model(s.base_pose), s.planes, s.params);
  const ClipResult r = guard.clip(s.q_from, s.q_to, s.others);
  const clip_fuzz::Geometry geometry(clip_fuzz::franka_urdf(), clip_fuzz::fr3_shape(), s);
  const clip_fuzz::Sweep walk = clip_fuzz::sweep(geometry, s.q_from, r.q, s.params.path_tolerance);
  check(walk.worst >= -s.params.path_tolerance - clip_fuzz::kSlack, "the walk finds the move below a floor");
  const auto findings = clip_fuzz::check(guard, s, r);
  check(has(findings, clip_fuzz::Oracle::kO2, "of the second arm out by"), "O2 takes the swept capsules:" + listed(findings));
}

void o2_finds_second_arm_capsules_that_are_too_thin() {
  only_the_cover_finds([](clip_fuzz::Scene& s) {
    for (auto& w : s.others[0]) w.radius = std::max(0.0, w.radius - 0.01);
  });
}

// The capsule sets of the core at its own samples, with no growth for the move between them.
void o2_finds_second_arm_capsules_that_do_not_grow_between_samples() {
  only_the_cover_finds([](clip_fuzz::Scene& s) {
    const clip_fuzz::ArmMove& move = *s.moves[0];
    const Guard arm(clip_fuzz::rig_model(move.base_pose), {}, s.params);
    const int steps = static_cast<int>(s.others[0].size() / arm.capsules_at(move.q_a).size()) - 1;
    shared_kinematics::OtherBody bare;
    for (int k = 0; k <= steps; ++k) {
      const auto at = arm.capsules_at(move.q_a + (static_cast<double>(k) / steps) * (move.q_b - move.q_a));
      bare.insert(bare.end(), at.begin(), at.end());
    }
    s.others[0] = bare;
  });
}

// O2 checks every pair two or more joints apart. The SRDF skips link1-link3, so the guard keeps no clearance for it,
// and its capsules meet on a committed move. The finding is known.
void a_known_overlap(const std::string& pair, const VectorXd& from, const VectorXd& to, double depth) {
  clip_fuzz::Scene s;
  s.q_from = from;
  s.q_to = to;
  const Guard guard(clip_fuzz::rig_model(), s.planes, s.params);
  const auto findings = clip_fuzz::check(guard, s, guard.clip(s.q_from, s.q_to, s.others));
  const bool only_it = !findings.empty() && std::all_of(findings.begin(), findings.end(), [&](const Finding& f) {
    return f.known && f.what.rfind("self " + pair + ": the committed move goes", 0) == 0;
  });
  check(only_it, pair + " does not give one known finding:" + listed(findings));
  const std::string& what = findings.front().what;
  const double mm = std::stod(what.substr(what.find("goes ") + 5));
  check(std::abs(mm - depth) < 0.5, pair + " meets by " + std::to_string(mm) + " mm");
}

void the_guard_lets_the_capsules_of_link1_and_link3_meet() {
  a_known_overlap("link1-link3", joints({2.0361, -0.2428, -2.5709, -1.2110, 1.7059, 2.9113, -1.7023}),
                  joints({-0.9180, -1.6247, 0.4112, -1.0632, -1.0097, 3.9136, -2.1985}), 14.2);
}

// The SRDF skips link2-link6 and link3-link7 too, and their capsules meet inside the joint limits. These poses show
// it; the fuzz target counts their O2 findings as known.
void the_capsules_of_three_skipped_pairs_meet_inside_the_joint_limits() {
  const std::vector<std::pair<std::string, VectorXd>> poses = {
      {"self link1-link3", joints({-2.6913, 1.7837, -1.2014, -3.0083, -1.2458, 1.5648, 2.7865})},
      {"self link2-link6", joints({-0.3999, -0.9428, -1.5708, -3.0421, -1.5708, 2.5308, 0.4720})},
      {"self link3-link7", joints({-1.3382, -1.2747, -2.1400, -3.0421, 2.8065, 4.4290, -0.3375})},
  };
  const clip_fuzz::Geometry geometry(clip_fuzz::franka_urdf(), clip_fuzz::fr3_shape(), clip_fuzz::Scene{});
  const shared_kinematics::Chain chain = fr3::chain();
  for (const auto& [name, q] : poses) {
    check(clip_fuzz::inside_limits(q, chain.lower_limits(), chain.upper_limits()), name + ": the pose is past a limit");
    geometry.pose(q);
    int k = 0;
    while (k < geometry.count() && geometry.name(k) != name) ++k;
    check(k < geometry.count(), "O2 has no check " + name);
    check(geometry.value(k) < -0.003, name + ": the capsules are " + std::to_string(geometry.value(k)) + " m apart");
  }
}

// From a start past the joint limits, O2 does not check the pairs that the SRDF skips. On this move link5 and link7
// meet by 10 mm.
void o2_does_not_check_a_skipped_pair_from_a_start_past_the_joint_limits() {
  clip_fuzz::Scene s;
  s.q_from = joints({-3.2175, -0.4778, 3.1979, -2.9495, -1.2752, 4.8796, -3.0645});
  s.q_to = joints({2.1749, 1.0452, 2.8445, -2.5843, -0.9607, 4.7863, 1.3307});
  const Guard guard(clip_fuzz::rig_model(), s.planes, s.params);
  const auto findings = clip_fuzz::check(guard, s, guard.clip(s.q_from, s.q_to, s.others));
  check(findings.empty(), "the move gives" + listed(findings));
}

// The guard model gives joint 4 an upper limit 0.1 rad past the URDF. O1 reads the limits of the URDF and finds the
// target past them.
void o1_finds_a_target_past_the_urdf_limit_that_the_guard_model_widens() {
  clip_fuzz::Scene s = clip_fuzz::scene_of(seed("past_a_joint_limit"));
  shared_kinematics::ArmModel wide = clip_fuzz::rig_model(s.base_pose);
  std::vector<shared_kinematics::Link> links;
  for (int i = 0; i < wide.chain.link_count(); ++i) links.push_back(wide.chain.link(i));
  for (auto& link : links)
    if (link.joint == 3) link.upper += 0.1;
  wide.chain = shared_kinematics::Chain(links);
  const Guard guard(wide, s.planes, s.params);
  const ClipResult r = guard.clip(s.q_from, s.q_to, s.others);
  check(r.q(3) > fr3::kUpper[3], "the wide guard keeps joint 4 inside the URDF limit");
  check(has(clip_fuzz::check(guard, s, r), clip_fuzz::Oracle::kO1, "past a joint limit"),
        "O1 takes a target past the URDF limit");
}

// The scene of a trial: the swept capsules of a second arm, then 40 capsules at random and, on some trials, capsules of
// 1e300 m or capsules that are not finite.
clip_fuzz::Scene capsule_scene(int trial, std::mt19937& rng) {
  constexpr double nan = std::numeric_limits<double>::quiet_NaN(), inf = std::numeric_limits<double>::infinity();
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  clip_fuzz::Scene s;
  Eigen::Isometry3d arm = Eigen::Isometry3d::Identity();
  arm.translation() = Vector3d(0.8 * u(rng), 0.8 * u(rng), 0.0);
  const VectorXd q_a = fr3::random_q(rng), q_b = q_a + 0.6 * VectorXd::Random(7);
  s.others.push_back(Guard(clip_fuzz::rig_model(arm), {}, clip_fuzz::params_of(trial)).swept_capsules(q_a, q_b));
  shared_kinematics::OtherBody loose;
  for (int j = 0; j < 40; ++j) {
    const Vector3d a(u(rng), u(rng), 0.6 + 0.6 * u(rng));
    loose.push_back({a, a + 0.2 * Vector3d(u(rng), u(rng), u(rng)), 0.11 + 0.1 * u(rng)});
  }
  if (trial % 3 == 1) {
    loose.push_back({Vector3d(5, 5, 5), Vector3d(5, 5, 6), 1e300});
    loose.push_back({Vector3d(-5, 5, 5), Vector3d(-5, 5, 5), 0.5e300});
  } else if (trial % 3 == 2) {
    loose.push_back({Vector3d(nan, 0, 0), Vector3d(0, 0, 0), 0.1});
    loose.push_back({Vector3d(0.5, 0, 0.5), Vector3d(0.5, 0, 0.6), inf});
  }
  s.others.push_back(loose);
  return s;
}

std::string exact(double x) {
  std::ostringstream out;
  out.precision(17);
  out << x;
  return out.str();
}

// The least clearance of body b at the frames f to the capsules of `other`, over every capsule.
double least_clearance(const std::vector<clip_fuzz::Frame>& f, const clip_fuzz::Part& b,
                       const shared_kinematics::OtherBody& other) {
  double least = std::numeric_limits<double>::infinity();
  for (const shared_kinematics::WorldCapsule& w : other)
    least = std::min(least, clip_fuzz::segment_distance(f[b.link].of(b.a), f[b.link].of(b.b), w.a, w.b) - b.radius -
                                w.radius);
  return least;
}

// O2 reads the capsules of another body through a bounding-sphere tree and starts from the capsule of the last value.
// Along moves near swept capsules, capsules of 1e300 m and capsules that are not finite, each value is the least
// clearance over every capsule, to within rounding: the sphere test of a capsule can round 1 ulp above its clearance
// and skip it for a capsule as near, and an Eigen product can round by the alignment of its result.
void o2_gives_the_least_clearance_over_every_capsule_of_another_body() {
  const clip_fuzz::UrdfChain& urdf = clip_fuzz::franka_urdf();
  const clip_fuzz::ArmShape& shape = clip_fuzz::fr3_shape();
  const int bodies = static_cast<int>(shape.bodies.size());
  std::mt19937 rng(5);
  int compared = 0, deep = 0;
  std::vector<clip_fuzz::Frame> f;
  for (int trial = 0; trial < 12; ++trial) {
    const clip_fuzz::Scene s = capsule_scene(trial, rng);
    const clip_fuzz::Geometry geometry(urdf, shape, s);
    const int first = geometry.count() - 2 * bodies;  // the checks of the other bodies come last, in body order
    const VectorXd from = fr3::random_q(rng), to = fr3::random_q(rng);
    for (int step = 0; step <= 50; ++step) {
      const VectorXd q = from + (step / 50.0) * (to - from);
      geometry.pose(q);
      urdf.frames({}, q, f);
      for (int k = first; k < geometry.count(); ++k) {
        const int other = (k - first) / bodies;
        check(geometry.name(k).rfind("other " + std::to_string(other) + " ", 0) == 0, "check " + geometry.name(k));
        const double least = least_clearance(f, shape.bodies[(k - first) % bodies], s.others[other]);
        const double v = geometry.value(k);
        // A clearance that is not finite must match exactly: the tolerance of an infinite clearance is infinite.
        const bool near = v == least || (std::isfinite(v) && std::isfinite(least) &&
                                         std::abs(v - least) <= 1e-12 * (1 + std::abs(least)));
        check(near, "trial " + std::to_string(trial) + ", " + geometry.name(k) + ": O2 reads " + exact(v) +
                        ", every capsule " + exact(least));
        ++compared;
        deep += least < -1e200;
      }
    }
  }
  check(compared > 10000 && deep > 1000, "the test compares " + std::to_string(compared) + " values");
}

// The time bound holds for an optimized build with no sanitizer. A -O0 or sanitizer build runs O2 10 to 30 times
// slower, so there the test checks only the findings.
#if defined(__has_feature)
#if __has_feature(address_sanitizer)
#define SK_SANITIZED 1
#endif
#endif
#if defined(__SANITIZE_ADDRESS__)
#define SK_SANITIZED 1
#endif
#if defined(__OPTIMIZE__) && !defined(SK_SANITIZED)
constexpr bool kTimedBuild = true;
#else
constexpr bool kTimedBuild = false;
#endif

// Two second arms that sweep a move of 1e308 rad, so that most of their 1560 capsules are 1e304 to 1e306 m wide, and
// a move of 6.6 rad inside 6 sides: the slowest input of a fuzz run. The bound keeps it far below the nightly fuzz
// limit of one input, 30 s, and 120 s under ASan, where O2 runs about 30 times slower.
void o2_checks_the_slowest_fuzz_input_in_under_2_s() {
  const std::string hex =
      "b13b131300b10000003b1300000000ff2d8000000013b10a85000a0a0a0a0a05050505050505050505050505050000000000"
      "0000140505050505050505050505050585000a0a0a0a0a0505050505050505050505050505057a0505000505050505050005"
      "05050505050505050a0a290a0a0a0a0a0a0a0a0a0a0a000a0a0a0af6f80a0a0a000000fd00696e6b3400000a0a0a0a0a0a00"
      "0000000000ff0000137d23";
  std::vector<std::uint8_t> bytes;
  for (std::size_t i = 0; i < hex.size(); i += 2)
    bytes.push_back(static_cast<std::uint8_t>(std::stoi(hex.substr(i, 2), nullptr, 16)));
  const std::clock_t start = std::clock();
  const auto findings = clip_fuzz::run(clip_fuzz::decode(bytes.data(), bytes.size()));
  const double seconds = static_cast<double>(std::clock() - start) / CLOCKS_PER_SEC;
  check(findings.empty(), "the input gives" + listed(findings));
  check(!kTimedBuild || seconds < 2.0, "clip and O2 take " + std::to_string(seconds) + " s");
}

}  // namespace

int main() {
  const std::vector<std::pair<const char*, std::function<void()>>> tests = {
      {"the_urdf_fk_matches_the_fixture_chain", the_urdf_fk_matches_the_fixture_chain},
      {"a_case_survives_encode_and_decode", a_case_survives_encode_and_decode},
      {"an_input_without_the_tuned_fields_decodes_the_same", an_input_without_the_tuned_fields_decodes_the_same},
      {"p1_matches_the_parameter_checks_of_the_guard", p1_matches_the_parameter_checks_of_the_guard},
      {"each_seed_passes_the_oracles", each_seed_passes_the_oracles},
      {"the_seeds_bind_what_their_names_say", the_seeds_bind_what_their_names_say},
      {"o2_finds_a_committed_move_through_a_wall", o2_finds_a_committed_move_through_a_wall},
      {"o2_finds_a_committed_move_through_another_body", o2_finds_a_committed_move_through_another_body},
      {"o1_finds_an_unslid_target_off_the_move", o1_finds_an_unslid_target_off_the_move},
      {"a_target_past_a_joint_limit_stops_the_margin_inside_it", a_target_past_a_joint_limit_stops_the_margin_inside_it},
      {"o1_finds_a_target_past_a_joint_limit", o1_finds_a_target_past_a_joint_limit},
      {"o2_finds_a_narrow_dip_on_a_fast_move_wherever_it_lies", o2_finds_a_narrow_dip_on_a_fast_move_wherever_it_lies},
      {"o2_samples_each_fr3_check_within_the_spacing", o2_samples_each_fr3_check_within_the_spacing},
      {"the_o2_model_is_the_fixture_model", the_o2_model_is_the_fixture_model},
      {"o2_finds_a_self_pair_that_the_model_of_the_guard_drops", o2_finds_a_self_pair_that_the_model_of_the_guard_drops},
      {"o2_finds_a_gripper_pair_that_the_model_of_the_guard_drops", o2_finds_a_gripper_pair_that_the_model_of_the_guard_drops},
      {"o2_finds_a_self_capsule_that_the_model_of_the_guard_makes_too_thin",
       o2_finds_a_self_capsule_that_the_model_of_the_guard_makes_too_thin},
      {"o1_takes_a_move_that_ends_on_a_joint_limit", o1_takes_a_move_that_ends_on_a_joint_limit},
      {"the_guard_lets_the_capsules_of_link1_and_link3_meet", the_guard_lets_the_capsules_of_link1_and_link3_meet},
      {"the_capsules_of_three_skipped_pairs_meet_inside_the_joint_limits",
       the_capsules_of_three_skipped_pairs_meet_inside_the_joint_limits},
      {"o2_does_not_check_a_skipped_pair_from_a_start_past_the_joint_limits",
       o2_does_not_check_a_skipped_pair_from_a_start_past_the_joint_limits},
      {"o1_finds_a_target_past_the_urdf_limit_that_the_guard_model_widens",
       o1_finds_a_target_past_the_urdf_limit_that_the_guard_model_widens},
      {"the_swept_capsules_of_the_core_hold_the_second_arm", the_swept_capsules_of_the_core_hold_the_second_arm},
      {"the_cover_finds_what_a_check_of_every_sample_finds", the_cover_finds_what_a_check_of_every_sample_finds},
      {"o2_finds_second_arm_capsules_that_are_too_thin", o2_finds_second_arm_capsules_that_are_too_thin},
      {"o2_finds_second_arm_capsules_that_do_not_grow_between_samples",
       o2_finds_second_arm_capsules_that_do_not_grow_between_samples},
      {"o2_gives_the_least_clearance_over_every_capsule_of_another_body",
       o2_gives_the_least_clearance_over_every_capsule_of_another_body},
      {"o2_checks_the_slowest_fuzz_input_in_under_2_s", o2_checks_the_slowest_fuzz_input_in_under_2_s},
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
