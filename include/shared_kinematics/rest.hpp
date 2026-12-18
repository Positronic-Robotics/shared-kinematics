#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#include <Eigen/Core>

#include "checks.hpp"

namespace shared_kinematics {

// The rest test of an arm: `readings` readings in a row find every joint slower than `max_speed`, rad/s. A wait reads
// the joint speeds every `period` s, and gives up `timeout` s after it starts. Each arm sets its own values.
struct RestRule {
  double max_speed;
  int readings;
  double period;
  double timeout;

  // Refuses a rule that has no meaning.
  void check() const {
    require::positive(max_speed, "RestRule.max_speed");
    require::at_least(readings, 1, "RestRule.readings");
    require::nonnegative(period, "RestRule.period");
    require::nonnegative(timeout, "RestRule.timeout");
  }
};

// What a wait for rest read. The top speed of a reading is the speed of its fastest joint, rad/s, or NaN when a speed is
// not finite. A reading is slow when its top speed is below `max_speed`.
struct RestWait {
  bool at_rest = false;
  int readings = 0;
  int slow = 0;
  int longest_run = 0;  // the most slow readings in a row
  double last = 0.0;    // the top speed of the last reading
  double lowest = std::numeric_limits<double>::infinity();  // of the finite top speeds
  double highest = 0.0;                                     // of the finite top speeds
};

// Reads the joint speeds, rad/s, with `read` until `rule.readings` readings in a row are slow, or until `rule.timeout` s
// of `now` pass after the first call of `now`. It checks the timeout after each reading, then calls `sleep(rule.period)`.
// An exception of a callback leaves the wait.
template <class Read, class Now, class Sleep>
RestWait wait_for_rest(const RestRule& rule, Read&& read, Now&& now, Sleep&& sleep) {
  rule.check();
  const double started = now();
  RestWait out;
  int run = 0;
  while (true) {
    const Eigen::VectorXd speeds = read();
    if (speeds.size() == 0) throw std::invalid_argument("a reading has no joint speeds");
    out.last = speeds.allFinite() ? speeds.cwiseAbs().maxCoeff() : std::numeric_limits<double>::quiet_NaN();
    ++out.readings;
    if (!std::isnan(out.last)) {
      out.lowest = std::min(out.lowest, out.last);
      out.highest = std::max(out.highest, out.last);
    }
    if (out.last < rule.max_speed) {
      ++out.slow;
      out.longest_run = std::max(out.longest_run, ++run);
      if (run >= rule.readings) {
        out.at_rest = true;
        return out;
      }
    } else {
      run = 0;
    }
    if (now() - started >= rule.timeout) return out;
    sleep(rule.period);
  }
}

}  // namespace shared_kinematics
