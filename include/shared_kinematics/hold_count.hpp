#pragma once

#include <cstdint>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace shared_kinematics {

// Counts the commands that the box, or the arm itself, keeps short of their target: per side of the box, and for the
// self pairs together. A command counts once at a side, whichever step holds it there and on however many ticks: the
// push of a solver, the clip of a guard, or a brake. A command is one call of a driver for a target, also with the same
// joints or pose as the last one, and it is in force from its start_command() to the next one. Only the constructor and
// `sides` take heap memory.
class HoldCount {
 public:
  explicit HoldCount(const std::vector<std::string>& sides = {}) {
    for (const std::string& side : sides) sides_.push_back({side, {}});
  }

  // Puts a new command in force: the next holds are its holds.
  void start_command() {
    for (auto& [side, tally] : sides_) tally.held = false;
    self_.held = false;
  }

  // The side `side` holds the command. A name that is no side of the count raises std::invalid_argument.
  void hold_at(std::string_view side) {
    for (auto& [name, tally] : sides_)
      if (name == side) return tally.hold();
    throw std::invalid_argument("the hold count has no side '" + std::string(side) + "'");
  }

  // The self pairs hold the command.
  void hold_at_self() { self_.hold(); }

  // `result`, a ReachResult or a ClipResult, holds the command at each side and at the self pairs that it names.
  template <typename Result>
  void hold(const Result& result) {
    for (const std::string& side : result.bound_sides) hold_at(side);
    if (result.self_bound) hold_at_self();
  }

  // The commands held at each side, 0 for a side that held none.
  std::map<std::string, std::uint64_t> sides() const {
    std::map<std::string, std::uint64_t> counts;
    for (const auto& [side, tally] : sides_) counts.emplace(side, tally.count);
    return counts;
  }

  // The commands held by the self pairs.
  std::uint64_t self_pairs() const { return self_.count; }

 private:
  struct Tally {
    std::uint64_t count = 0;
    bool held = false;  // whether the command in force counted here

    void hold() {
      if (!held) ++count;
      held = true;
    }
  };

  std::vector<std::pair<std::string, Tally>> sides_;
  Tally self_;
};

}  // namespace shared_kinematics
