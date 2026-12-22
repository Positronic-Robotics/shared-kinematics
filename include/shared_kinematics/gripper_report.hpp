#pragma once

#include <limits>

#include "checks.hpp"
#include "guard.hpp"

namespace shared_kinematics {

// What a gripper reported last, and the Opening that a guard call takes from it. An opening is from 0 (closed) to
// 1 (open). A check of a move takes `to_commanded`, so a close command counts from its first tick. The deepest pass at
// the joints read takes `measured`. With no report, or with one that is FRESH_S old, both are every opening. A blocking
// move that a controller plans whole takes every opening too: a gripper command can come on its way.
class GripperReport {
 public:
  // How long a report holds, in s. After it, the fingers can be at any opening.
  static constexpr double FRESH_S = 0.25;

  GripperReport() = default;  // no report

  // The fingers read `measured` at the time `at`, in s, and move to `commanded`.
  GripperReport(double measured, double commanded, double at) : measured_(measured), commanded_(commanded), at_(at) {
    require::fraction(measured_, "the measured opening");
    require::fraction(commanded_, "the commanded opening");
    require::finite(at_, "the time of the gripper report");
  }

  // Where the fingers are at the time `now`, in s.
  Opening measured(double now) const { return fresh(now) ? Opening(measured_) : Opening(); }

  // Each opening that the fingers pass from the time `now`, in s, on their way to the commanded one.
  Opening to_commanded(double now) const { return fresh(now) ? Opening(measured_, commanded_) : Opening(); }

 private:
  bool fresh(double now) const { return now - at_ < FRESH_S; }

  double measured_ = 0.0;
  double commanded_ = 0.0;
  double at_ = -std::numeric_limits<double>::infinity();
};

}  // namespace shared_kinematics
