// Checks the oracles of the clip fuzz target (tests/fuzz) and replays its seeds and its named finds.

#include <algorithm>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <random>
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

void the_urdf_fk_matches_the_fixture_chain() {
  const auto& urdf = clip_fuzz::fr3_urdf();
  const shared_kinematics::Chain chain = fr3::chain();
  check(urdf.joint_count() == 7, "the URDF has " + std::to_string(urdf.joint_count()) + " revolute joints");
  std::mt19937 rng(3);
  std::vector<clip_fuzz::Frame> frames;
  double worst = 0.0;
  for (int trial = 0; trial < 100; ++trial) {
    const VectorXd q = fr3::random_q(rng);
    urdf.frames({}, q, frames);
    const auto ours = chain.frames(q);
    for (int i = 0; i < chain.link_count(); ++i) {
      const clip_fuzz::Frame& f = frames[urdf.index_of(chain.link(i).name)];
      worst = std::max({worst, (f.t - ours[i].translation()).norm(), (f.r - ours[i].linear()).norm()});
    }
  }
  check(worst < 1e-12, "the URDF FK differs from the fixture chain by " + std::to_string(worst));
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
    return Guard(fr3::model(s.base_pose), s.planes, s.params).clip(s.q_from, s.q_to, s.others);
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
  const Guard guard(fr3::model(s.base_pose), s.planes, s.params);
  ClipResult through;
  through.q = s.q_to;
  const auto findings = clip_fuzz::check(guard, s, through);
  check(has(findings, clip_fuzz::Oracle::kO2, "below a floor"), "O2 lets the pad through the wall:" + listed(findings));
}

void o2_finds_a_committed_move_through_another_body() {
  const clip_fuzz::Scene s = clip_fuzz::scene_of(seed("other_arm_crosses"));
  const Guard guard(fr3::model(s.base_pose), s.planes, s.params);
  ClipResult through;
  through.q = s.q_to;
  const auto findings = clip_fuzz::check(guard, s, through);
  check(has(findings, clip_fuzz::Oracle::kO2, "below a floor"), "O2 lets the arm through the other arm:" + listed(findings));
}

void o1_finds_an_unslid_target_off_the_move() {
  const clip_fuzz::Scene s = clip_fuzz::scene_of(seed("self_only_far"));
  const Guard guard(fr3::model(s.base_pose), s.planes, s.params);
  ClipResult off = guard.clip(s.q_from, s.q_to, s.others);
  off.q(0) += 0.01;
  check(has(clip_fuzz::check(guard, s, off), clip_fuzz::Oracle::kO1, "off the move"), "O1 takes a target off the move");
}

// Expected to fail until clip clamps a target to the joint limits: then build with SK_FUZZ_JOINT_LIMIT_CLAMP.
void a_target_past_a_joint_limit_stays_past_it() {
  const auto findings = clip_fuzz::run(seed("past_a_joint_limit"));
  if (clip_fuzz::kJointLimitClampLanded) {
    check(findings.empty(), "clip gives" + listed(findings));
    return;
  }
  check(findings.size() == 1 && findings[0].known && has(findings, clip_fuzz::Oracle::kO1, "past a joint limit"),
        "the target past a joint limit gives" + listed(findings));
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
  double fastest(const VectorXd&) const { return kRate; }
  void pose(const VectorXd& q) const { s = q(0); }
  double value(int) const {
    const double plateau = std::min(0.5, kRate * std::max(0.0, std::abs(s - 0.5) - 0.01)) - tolerance;
    return plateau - std::max(0.0, depth - kRate * std::abs(s - at));
  }
};

// Between two samples a check falls at most kSampleSpacing below the lower one, so O2 finds this dip anywhere.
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

}  // namespace

int main() {
  const std::vector<std::pair<const char*, std::function<void()>>> tests = {
      {"the_urdf_fk_matches_the_fixture_chain", the_urdf_fk_matches_the_fixture_chain},
      {"a_case_survives_encode_and_decode", a_case_survives_encode_and_decode},
      {"each_seed_passes_the_oracles", each_seed_passes_the_oracles},
      {"the_seeds_bind_what_their_names_say", the_seeds_bind_what_their_names_say},
      {"o2_finds_a_committed_move_through_a_wall", o2_finds_a_committed_move_through_a_wall},
      {"o2_finds_a_committed_move_through_another_body", o2_finds_a_committed_move_through_another_body},
      {"o1_finds_an_unslid_target_off_the_move", o1_finds_an_unslid_target_off_the_move},
      {"a_target_past_a_joint_limit_stays_past_it", a_target_past_a_joint_limit_stays_past_it},
      {"o2_finds_a_narrow_dip_on_a_fast_move_wherever_it_lies", o2_finds_a_narrow_dip_on_a_fast_move_wherever_it_lies},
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
