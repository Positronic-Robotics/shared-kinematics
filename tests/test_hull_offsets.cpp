// Checks that the guard places a hull with offsets at the gripper opening of each call, on the FR3 model of
// tests/fr3_fixture.hpp. Needs only Eigen.

#include <algorithm>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <limits>
#include <optional>
#include <random>
#include <sstream>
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
using shared_kinematics::ArmModel;
using shared_kinematics::Body;
using shared_kinematics::ClipResult;
using shared_kinematics::Guard;
using shared_kinematics::HullOffset;
using shared_kinematics::Opening;
using shared_kinematics::Plane;
using shared_kinematics::SideKind;

struct Failure {
  std::string what;
};

void check(bool ok, const std::string& what) {
  if (!ok) throw Failure{what};
}

std::string str(double x) {
  std::ostringstream out;
  out << x;
  return out.str();
}

// The gripper hull rows: closed, a row inside the range, and open. The corners stay inside the gripper capsule.
const std::vector<HullOffset> kRows = {
    {0.0, Vector3d::Zero()}, {0.4, Vector3d(0.001, 0.0, -0.01)}, {1.0, Vector3d(0.0, 0.001, 0.006)}};

// The FR3 model whose gripper hull moves by kRows. With `only`, the gripper is the one bounded body.
ArmModel model_with_moving_hull(bool only = false) { return fr3::model_with_gripper_hull(only, kRows); }

using fr3::gripper_of;

// The offset of kRows at `opening`, linear between two rows.
Vector3d offset_at(double opening) {
  std::size_t i = 1;
  while (i + 1 < kRows.size() && kRows[i].opening < opening) ++i;
  const double u = (opening - kRows[i - 1].opening) / (kRows[i].opening - kRows[i - 1].opening);
  return (1 - u) * kRows[i - 1].offset + u * kRows[i].offset;
}

// The openings that the lowest corner over [low, high] can sit at: the ends and the rows inside.
std::vector<double> openings_to_check(double low, double high) {
  std::vector<double> out = {low, high};
  for (const HullOffset& row : kRows)
    if (row.opening > low && row.opening < high) out.push_back(row.opening);
  return out;
}

// The least n . x + d over the gripper corners at q, moved by `offset`, in the rig frame.
double lowest_at(const Guard& guard, const VectorXd& q, const Plane& side, const Vector3d& offset) {
  const Body& body = gripper_of(guard);
  const Eigen::Isometry3d to_rig = guard.model().base_pose * guard.model().chain.frames(q)[body.capsule.link];
  double lowest = std::numeric_limits<double>::infinity();
  for (Eigen::Index k = 0; k < body.hull.rows(); ++k)
    lowest = std::min(lowest, side.n.dot(to_rig * (Vector3d(body.hull.row(k).transpose()) + offset)) + side.d);
  return lowest;
}

double lowest_over(const Guard& guard, const VectorXd& q, const Plane& side, const std::vector<double>& openings) {
  double lowest = std::numeric_limits<double>::infinity();
  for (double opening : openings) lowest = std::min(lowest, lowest_at(guard, q, side, offset_at(opening)));
  return lowest;
}

const Plane& side_named(const Guard& guard, const std::string& name) {
  return *std::find_if(guard.planes().begin(), guard.planes().end(), [&](const Plane& p) { return p.name == name; });
}

// At one opening, each gripper row is the lowest corner at the offset of that opening, and its gradient is the
// derivative of that distance. check_values gives the same values.
void at_one_opening_a_side_meets_the_lowest_corner_at_its_offset() {
  const Guard guard(model_with_moving_hull(), fr3::box());
  const std::size_t pairs = guard.model().self.pairs.size();
  std::mt19937 rng(17);
  for (int trial = 0; trial < 100; ++trial) {
    const VectorXd q = fr3::random_q(rng);
    for (double opening : {0.0, 0.25, 0.4, 0.7, 1.0}) {
      const auto rows = guard.distances(q, {}, opening).planes;
      const std::vector<double> values = guard.check_values(q, {}, opening);
      for (std::size_t k = 0; k < rows.size(); ++k)
        check(values[pairs + k] == rows[k].distance, "check_values differs");
      for (const auto& row : rows) {
        if (row.body != "gripper") continue;
        const Plane& side = side_named(guard, row.side);
        const Vector3d offset = offset_at(opening);
        check(std::abs(row.distance - lowest_at(guard, q, side, offset)) < 1e-12,
              "the " + side.name + " distance at opening " + str(opening) + " is not that of its lowest corner");
        for (int j = 0; j < 7; ++j) {
          VectorXd e = VectorXd::Zero(7);
          e(j) = 1e-6;
          const double numeric = (lowest_at(guard, q + e, side, offset) - lowest_at(guard, q - e, side, offset)) / 2e-6;
          check(std::abs(row.gradient(j) - numeric) < 1e-6, "the gradient of joint " + std::to_string(j) + " is off");
        }
      }
    }
  }
}

// Over a range of openings, a gripper row is its lowest corner over the range: no opening in it puts a corner lower.
// No opening is every opening.
void over_an_opening_range_a_side_meets_the_lowest_corner_of_the_range() {
  const Guard guard(model_with_moving_hull(), fr3::box());
  std::mt19937 rng(19);
  const std::vector<std::pair<double, double>> ranges = {{0.1, 0.9}, {0.9, 0.1}, {0.5, 0.6}, {0.0, 1.0}, {0.3, 0.3}};
  for (int trial = 0; trial < 100; ++trial) {
    const VectorXd q = fr3::random_q(rng);
    for (const auto& [start, end] : ranges) {
      const double low = std::min(start, end), high = std::max(start, end);
      for (const auto& row : guard.distances(q, {}, Opening(start, end)).planes) {
        if (row.body != "gripper") continue;
        const Plane& side = side_named(guard, row.side);
        check(std::abs(row.distance - lowest_over(guard, q, side, openings_to_check(low, high))) < 1e-12,
              "the " + side.name + " distance over " + str(start) + " .. " + str(end) + " is not the lowest");
        for (int i = 0; i <= 50; ++i)
          check(lowest_at(guard, q, side, offset_at(low + i / 50.0 * (high - low))) >= row.distance - 1e-12,
                "an opening inside " + str(start) + " .. " + str(end) + " puts a corner lower");
      }
    }
    check(guard.check_values(q) == guard.check_values(q, {}, Opening(0.0, 1.0)), "no opening is not every opening");
  }
}

// A move down from low() stops with the lowest corner at the given opening at its floor. The hull sits highest at
// opening 0.4, so that move goes farthest.
void clip_stops_the_lowest_corner_at_the_given_opening_at_its_floor() {
  const double margin = 0.005;
  const ArmModel only_gripper = model_with_moving_hull(true);
  const Plane up{"z", SideKind::kSurface, Vector3d::UnitZ(), 0.0, 0.0, 0.0};
  const double below = lowest_at(Guard(only_gripper), fr3::low(), up, offset_at(1.0));
  const Plane desk{"desk", SideKind::kSurface, Vector3d::UnitZ(), -(below - 0.03), 0.0, -margin};
  const Guard guard(only_gripper, {desk});
  VectorXd to = fr3::low();
  to(1) += 0.5;
  std::vector<double> fractions;
  for (double opening : {0.4, 1.0}) {
    const ClipResult r = guard.clip(fr3::low(), to, {}, opening);
    check(r.bound_sides == std::vector<std::string>{"desk"}, "the desk does not bind at opening " + str(opening));
    const VectorXd stop = fr3::low() + r.fraction * (to - fr3::low());
    const double at_stop = lowest_at(guard, stop, desk, offset_at(opening)) - margin;
    check(at_stop >= 0 && at_stop <= 0.001, "the lowest corner stops " + str(at_stop * 1e3) + " mm from the floor");
    fractions.push_back(r.fraction);
  }
  check(fractions[0] > fractions[1], "the move goes no farther with the hull at its highest");
}

// At one opening, each corner at its offset approaches a wall at most k times its distance to the floor, and one moves
// at that limit. Over a range, a corner takes its fastest approach and its least distance over the offsets of the
// range, so the range slows the step at least as much as each opening in it.
void speed_scale_holds_each_corner_at_its_offset_or_at_the_worst_offset_of_the_range() {
  const VectorXd low = fr3::low();
  const double margin = 0.005, dt = 0.001;
  const Guard bare(model_with_moving_hull(true));
  const Body& body = gripper_of(bare);
  const auto f = bare.model().chain.frames(low);
  VectorXd dq = VectorXd::Zero(7);
  dq(1) = 0.0005;
  // A wall 60 mm ahead of the gripper tip, across its motion.
  const Vector3d tip = f[body.capsule.link] * Vector3d(0, 0, 0.11);
  const Vector3d ahead = bare.model().chain.point_velocity(f, body.capsule.link, tip, dq).normalized();
  const Plane front{"front", SideKind::kSurface, -ahead, ahead.dot(tip) + 0.06, 0.0, -margin};
  const Guard guard(model_with_moving_hull(true), {front});
  const auto past_the_limit = [&](double s, double opening) {
    double worst = -std::numeric_limits<double>::infinity();
    for (Eigen::Index k = 0; k < body.hull.rows(); ++k) {
      const Vector3d p = f[body.capsule.link] * (Vector3d(body.hull.row(k).transpose()) + offset_at(opening));
      const double to_floor = front.n.dot(p) + front.d - margin;
      const double approach = -s * front.n.dot(guard.model().chain.point_velocity(f, body.capsule.link, p, dq)) / dt;
      worst = std::max(worst, approach - guard.params().approach_gain * to_floor);
    }
    return worst;
  };
  const double range = guard.speed_scale(low, dq, dt, {}, Opening(0.2, 1.0)).s;
  for (double opening : openings_to_check(0.2, 1.0)) {
    const auto at = guard.speed_scale(low, dq, dt, {}, opening);
    check(at.slowest == std::optional<std::string>("front") && at.s < 1.0, "the wall does not slow the step");
    check(std::abs(past_the_limit(at.s, opening)) <= 1e-9, "at opening " + str(opening) + " the fastest corner is off");
    check(range <= at.s && past_the_limit(range, opening) <= 1e-9, "the range is faster than opening " + str(opening));
  }
}

void refused(const std::function<void()>& use, const std::string& what) {
  std::string error;
  try {
    use();
  } catch (const std::invalid_argument& e) {
    error = e.what();
  }
  check(!error.empty(), what + " is not refused");
}

void an_opening_outside_0_to_1_is_refused() {
  const Guard guard(model_with_moving_hull(), fr3::box());
  const VectorXd q = fr3::low();
  for (double bad : {std::numeric_limits<double>::quiet_NaN(), -0.01, 1.01, std::numeric_limits<double>::infinity()})
    for (const Opening& opening : {Opening(bad), Opening(0.5, bad), Opening(bad, 0.5)}) {
      const std::string what = "the opening " + str(opening.start) + " .. " + str(opening.end);
      refused([&] { guard.clip(q, q, {}, opening); }, what + " of clip");
      refused([&] { guard.speed_scale(q, VectorXd::Zero(7), 0.001, {}, opening); }, what + " of speed_scale");
      refused([&] { guard.distances(q, {}, opening); }, what + " of distances");
      refused([&] { guard.check_values(q, {}, opening); }, what + " of check_values");
    }
}

void hull_offsets_that_do_not_rise_from_0_to_1_or_leave_the_capsule_are_refused() {
  const auto with_rows = [](std::vector<HullOffset> rows, bool hull = true) {
    return [rows, hull] {
      ArmModel m = model_with_moving_hull();
      for (Body& body : m.bodies)
        if (body.capsule.name == "gripper") {
          body.hull_offsets = rows;
          if (!hull) body.hull.resize(0, 3);
        }
      Guard{m};
    };
  };
  const Vector3d zero = Vector3d::Zero(), nan(std::numeric_limits<double>::quiet_NaN(), 0, 0);
  refused(with_rows({{0.0, zero}}), "one row");
  refused(with_rows({{0.1, zero}, {1.0, zero}}), "rows from 0.1");
  refused(with_rows({{0.0, zero}, {0.9, zero}}), "rows to 0.9");
  refused(with_rows({{0.0, zero}, {0.5, zero}, {0.5, zero}, {1.0, zero}}), "rows that do not rise");
  refused(with_rows({{0.0, zero}, {1.0, nan}}), "an offset that is not finite");
  refused(with_rows(kRows, false), "offsets of no hull");
  refused(with_rows({{0.0, zero}, {1.0, Vector3d(0, 0, 0.02)}}), "an offset that moves a corner out of the capsule");
}

// Below `below`, each value is that of the hull. From there up, it is at least `below` and at most the hull value.
void check_values_reads_the_hull_only_below_the_distance_that_the_caller_gives() {
  const Guard guard(model_with_moving_hull(), fr3::box());
  Guard::Scratch scratch;
  std::vector<double> values;
  std::mt19937 rng(29);
  int below_it = 0, capsules = 0;
  for (int trial = 0; trial < 200; ++trial) {
    const VectorXd q = fr3::random_q(rng);
    const std::vector<double> hulls = guard.check_values(q, {}, 0.3);
    guard.check_values(q, scratch, values, {}, 0.3, 0.1);
    for (std::size_t k = guard.model().self.pairs.size(); k < hulls.size(); ++k) {
      below_it += values[k] < 0.1;
      capsules += values[k] != hulls[k];
      check(values[k] == hulls[k] || (values[k] >= 0.1 && values[k] < hulls[k]), "a value is not its hull or capsule");
    }
  }
  check(below_it > 0 && capsules > 0, "the poses reach one kind of value only");
}

// After a first call, a Scratch call with hull offsets takes no heap memory, also when the range holds more rows than
// before, and gives the bits of its value call.
void a_scratch_call_with_hull_offsets_takes_no_heap_memory() {
  const Guard guard(model_with_moving_hull(), fr3::box());
  Guard::Scratch scratch;
  shared_kinematics::Distances rows;
  std::vector<double> values;
  std::mt19937 rng(23);
  std::vector<VectorXd> qs;
  for (int i = 0; i < 50; ++i) qs.push_back(fr3::random_q(rng));
  const VectorXd dq = VectorXd::Constant(7, 0.0005);
  const auto call = [&](const VectorXd& q, const Opening& opening) {
    guard.distances(q, scratch, rows, {}, opening);
    guard.check_values(q, scratch, values, {}, opening);
    guard.speed_scale(q, dq, 0.001, scratch, {}, opening);
  };
  call(qs.front(), 0.5);
  const std::vector<Opening> openings = {Opening(0.0, 1.0), 0.3, Opening(0.9, 0.1), Opening()};
  const long before = heap_allocations;
  for (const VectorXd& q : qs)
    for (const Opening& opening : openings) call(q, opening);
  const long made = heap_allocations - before;
  check(made == 0, "Scratch calls with hull offsets make " + std::to_string(made) + " heap allocations");
  for (const VectorXd& q : qs)
    for (const Opening& opening : openings) {
      call(q, opening);
      check(values == guard.check_values(q, {}, opening), "check_values differs from its value call");
      const auto value_rows = guard.distances(q, {}, opening).planes;
      for (std::size_t k = 0; k < value_rows.size(); ++k)
        check(rows.planes[k].distance == value_rows[k].distance, "distances differs from its value call");
      check(guard.speed_scale(q, dq, 0.001, scratch, {}, opening).s == guard.speed_scale(q, dq, 0.001, {}, opening).s,
            "speed_scale differs from its value call");
    }
}

}  // namespace

int main() {
  const std::vector<std::pair<const char*, std::function<void()>>> tests = {
      {"at_one_opening_a_side_meets_the_lowest_corner_at_its_offset",
       at_one_opening_a_side_meets_the_lowest_corner_at_its_offset},
      {"over_an_opening_range_a_side_meets_the_lowest_corner_of_the_range",
       over_an_opening_range_a_side_meets_the_lowest_corner_of_the_range},
      {"clip_stops_the_lowest_corner_at_the_given_opening_at_its_floor",
       clip_stops_the_lowest_corner_at_the_given_opening_at_its_floor},
      {"speed_scale_holds_each_corner_at_its_offset_or_at_the_worst_offset_of_the_range",
       speed_scale_holds_each_corner_at_its_offset_or_at_the_worst_offset_of_the_range},
      {"an_opening_outside_0_to_1_is_refused", an_opening_outside_0_to_1_is_refused},
      {"hull_offsets_that_do_not_rise_from_0_to_1_or_leave_the_capsule_are_refused",
       hull_offsets_that_do_not_rise_from_0_to_1_or_leave_the_capsule_are_refused},
      {"check_values_reads_the_hull_only_below_the_distance_that_the_caller_gives",
       check_values_reads_the_hull_only_below_the_distance_that_the_caller_gives},
      {"a_scratch_call_with_hull_offsets_takes_no_heap_memory", a_scratch_call_with_hull_offsets_takes_no_heap_memory},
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
