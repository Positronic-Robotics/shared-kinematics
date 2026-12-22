// Checks the HoldCount of include/shared_kinematics/hold_count.hpp. Needs only Eigen.

#include <cstdint>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "fr3_fixture.hpp"
#include "shared_kinematics/shared_kinematics.hpp"

namespace {

using shared_kinematics::ClipResult;
using shared_kinematics::Guard;
using shared_kinematics::HoldCount;
using shared_kinematics::ReachResult;
using Counts = std::map<std::string, std::uint64_t>;

struct Failure {
  std::string what;
};

void check(bool ok, const std::string& what) {
  if (!ok) throw Failure{what};
}

void a_command_counts_once_at_a_side_whichever_step_holds_it() {
  HoldCount count({"desk", "left"});
  ReachResult solve;
  solve.bound_sides = {"desk"};
  ClipResult clip;
  clip.bound_sides = {"desk", "left"};
  count.start_command();
  count.hold(solve);
  count.hold(clip);
  for (int tick = 0; tick < 100; ++tick) count.hold_at("desk");
  check(count.sides() == Counts{{"desk", 1}, {"left", 1}}, "one command counts more than once at a side");
  count.start_command();
  count.hold(clip);
  check(count.sides() == Counts{{"desk", 2}, {"left", 2}}, "the next held command does not count");
  check(count.self_pairs() == 0, "a hold at a side counts at the self pairs");
}

void a_command_that_nothing_holds_counts_nothing() {
  HoldCount count({"desk"});
  count.start_command();
  count.hold(ReachResult{});
  count.hold(ClipResult{});
  check(count.sides() == Counts{{"desk", 0}} && count.self_pairs() == 0, "a free command counts");
}

void the_self_pairs_count_once_per_command_beside_the_sides() {
  HoldCount count;
  ClipResult clip;
  clip.self_bound = true;
  for (int command = 0; command < 3; ++command) {
    count.start_command();
    count.hold(clip);
    count.hold_at_self();
  }
  check(count.self_pairs() == 3 && count.sides().empty(), "3 commands that the self pairs hold are not 3 holds");
}

void a_side_that_the_count_does_not_have_is_refused() {
  HoldCount count({"desk"});
  bool refused = false;
  try {
    count.hold_at("ceiling");
  } catch (const std::invalid_argument&) {
    refused = true;
  }
  check(refused, "a hold at an unknown side is taken");
}

// A joint move straight down through the desk: no push, so the clip is what holds it.
void a_clip_at_the_desk_counts_there() {
  const Guard guard(fr3::model(), fr3::box());
  Eigen::VectorXd through = fr3::low();
  through(1) += 0.6;
  HoldCount count({"desk", "front", "left", "right", "back"});
  count.start_command();
  count.hold(guard.clip(fr3::low(), through));
  check(count.sides().at("desk") == 1, "a cut at the desk does not count there");
}

}  // namespace

int main() {
  const std::vector<std::pair<const char*, void (*)()>> tests = {
      {"a_command_counts_once_at_a_side_whichever_step_holds_it",
       a_command_counts_once_at_a_side_whichever_step_holds_it},
      {"a_command_that_nothing_holds_counts_nothing", a_command_that_nothing_holds_counts_nothing},
      {"the_self_pairs_count_once_per_command_beside_the_sides",
       the_self_pairs_count_once_per_command_beside_the_sides},
      {"a_side_that_the_count_does_not_have_is_refused", a_side_that_the_count_does_not_have_is_refused},
      {"a_clip_at_the_desk_counts_there", a_clip_at_the_desk_counts_there},
  };
  int failed = 0;
  for (const auto& [name, test] : tests) {
    try {
      test();
      std::cout << "PASS " << name << "\n";
    } catch (const Failure& f) {
      ++failed;
      std::cout << "FAIL " << name << ": " << f.what << "\n";
    }
  }
  std::cout << tests.size() - failed << " passed, " << failed << " failed\n";
  return failed == 0 ? 0 : 1;
}
