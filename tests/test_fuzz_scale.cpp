// Checks the properties of the speed_scale fuzz target (tests/fuzz/scale_oracle.hpp) on the seeds of the fuzz
// targets: each seed passes, and each property finds a result changed against it.

#include <algorithm>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

#include "fuzz/scale_oracle.hpp"
#include "fuzz/seeds.hpp"

namespace {

using clip_fuzz::Scene;
using Eigen::VectorXd;
using scale_fuzz::Finding;
using shared_kinematics::Distances;
using shared_kinematics::Guard;
using shared_kinematics::OtherBody;
using shared_kinematics::ScaleResult;

struct Failure {
  std::string what;
};

void check(bool ok, const std::string& what) {
  if (!ok) throw Failure{what};
}

std::string listed(const std::vector<Finding>& findings) {
  std::string out;
  for (const Finding& f : findings) out += " [" + f.property + ": " + f.what + "]";
  return out;
}

bool has(const std::vector<Finding>& findings, const std::string& property) {
  return std::any_of(findings.begin(), findings.end(), [&](const Finding& f) { return f.property == property; });
}

// The calls of scale_fuzz::run on one seed, kept so that a test can change one result.
struct Calls {
  Scene s;
  Guard guard;
  scale_fuzz::Tick t;
  ScaleResult full, half, still;
  Distances d;
  OtherBody at;

  explicit Calls(const std::string& name) : s(scene(name)), guard(clip_fuzz::rig_model(s.base_pose), s.planes, s.params) {
    t = scale_fuzz::tick_of(s);
    full = guard.speed_scale(t.q, t.dq, t.dt, s.others);
    half = guard.speed_scale(t.q, 0.5 * t.dq, t.dt, s.others);
    still = guard.speed_scale(t.q, VectorXd::Zero(7), t.dt, s.others);
    d = guard.distances(t.q, s.others);
    at = guard.capsules_at(t.q);
  }

  static Scene scene(const std::string& name) {
    for (const auto& [n, c] : clip_fuzz::seed_cases())
      if (n == name) return clip_fuzz::scene_of(c);
    throw Failure{"no seed " + name};
  }

  std::vector<Finding> scale() const { return scale_fuzz::check_scale(s, t, full, half, still); }
  std::vector<Finding> distances() const { return scale_fuzz::check_distances(guard, s, t, d, at, full); }
  std::vector<Finding> capsules() const { return scale_fuzz::check_capsules(guard, at); }
};

void each_seed_passes_the_properties() {
  for (const auto& [name, c] : clip_fuzz::seed_cases()) {
    const auto findings = scale_fuzz::run(c);
    check(findings.empty(), name + " gives" + listed(findings));
  }
}

void s1_finds_a_factor_above_one() {
  Calls calls("wall_in_front");
  calls.full.s = 1.5;
  check(has(calls.scale(), "S1"), "S1 takes s = 1.5:" + listed(calls.scale()));
}

void s2_finds_a_slowest_side_at_full_speed() {
  Calls calls("self_only_far");
  calls.full = {1.0, std::string("p0")};
  check(has(calls.scale(), "S2"), "S2 takes a slowest side at s = 1:" + listed(calls.scale()));
}

void s3_finds_an_unknown_slowest_name() {
  Calls calls("wall_in_front");
  calls.full = {0.5, std::string("other:3")};
  calls.half = {1.0, std::nullopt};
  check(has(calls.scale(), "S3"), "S3 takes other:3 with no other body:" + listed(calls.scale()));
}

void s4_finds_a_half_step_that_does_not_double_the_factor() {
  Calls calls("capsules_ahead");
  calls.full = {0.3, std::string("other:0")};
  calls.half = {0.3, std::string("other:0")};
  check(has(calls.scale(), "S4"), "S4 takes the same factor on half the step:" + listed(calls.scale()));
}

void s5_finds_a_zero_step_below_full_speed() {
  Calls calls("wall_in_front");
  calls.still = {0.0, std::string("p0")};
  check(has(calls.scale(), "S5"), "S5 takes s = 0 on a zero step:" + listed(calls.scale()));
}

// The pad starts 2 cm below the desk and moves down: speed_scale stops it, and S6 finds any other factor.
void s6_finds_a_part_past_a_side_that_moves_further_out() {
  Calls calls("start_below_the_desk");
  check(calls.full.s == 0.0, "speed_scale lets the pad move further below the desk: s = " +
                                 std::to_string(calls.full.s));
  calls.full = {0.5, std::string("p0")};
  check(has(calls.distances(), "S6"), "S6 takes s = 0.5:" + listed(calls.distances()));
}

void d2_finds_a_changed_plane_distance() {
  Calls calls("wall_in_front");
  calls.d.planes.at(0).distance += 0.001;
  check(has(calls.distances(), "D2"), "D2 takes a distance 1 mm off:" + listed(calls.distances()));
}

void d3_finds_a_changed_self_clearance() {
  Calls calls("self_only_far");
  calls.d.pairs.at(0).clearance -= 0.001;
  check(has(calls.distances(), "D3"), "D3 takes a clearance 1 mm low:" + listed(calls.distances()));
}

void d4_finds_a_changed_clearance_to_another_body() {
  Calls calls("capsules_ahead");
  for (auto& o : calls.d.others) o.clearance += 0.001;
  check(has(calls.distances(), "D4"), "D4 takes clearances 1 mm high:" + listed(calls.distances()));
}

void c1_finds_a_capsule_of_another_radius() {
  Calls calls("self_only_far");
  calls.at.at(0).radius += 0.001;
  check(has(calls.capsules(), "C1"), "C1 takes a radius 1 mm large:" + listed(calls.capsules()));
}

}  // namespace

int main() {
  const std::vector<std::pair<const char*, std::function<void()>>> tests = {
      {"each_seed_passes_the_properties", each_seed_passes_the_properties},
      {"s1_finds_a_factor_above_one", s1_finds_a_factor_above_one},
      {"s2_finds_a_slowest_side_at_full_speed", s2_finds_a_slowest_side_at_full_speed},
      {"s3_finds_an_unknown_slowest_name", s3_finds_an_unknown_slowest_name},
      {"s4_finds_a_half_step_that_does_not_double_the_factor", s4_finds_a_half_step_that_does_not_double_the_factor},
      {"s5_finds_a_zero_step_below_full_speed", s5_finds_a_zero_step_below_full_speed},
      {"s6_finds_a_part_past_a_side_that_moves_further_out", s6_finds_a_part_past_a_side_that_moves_further_out},
      {"d2_finds_a_changed_plane_distance", d2_finds_a_changed_plane_distance},
      {"d3_finds_a_changed_self_clearance", d3_finds_a_changed_self_clearance},
      {"d4_finds_a_changed_clearance_to_another_body", d4_finds_a_changed_clearance_to_another_body},
      {"c1_finds_a_capsule_of_another_radius", c1_finds_a_capsule_of_another_radius},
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
