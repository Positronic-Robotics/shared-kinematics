// Checks the wait for rest in include/shared_kinematics/rest.hpp. Needs only Eigen.

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "shared_kinematics/rest.hpp"

namespace {

using Eigen::VectorXd;
using shared_kinematics::RestRule;
using shared_kinematics::RestWait;
using shared_kinematics::wait_for_rest;

struct Failure {
  std::string what;
};

void check(bool ok, const std::string& what) {
  if (!ok) throw Failure{what};
}

// Each reading has one fastest joint at `tops[n]`, then at the last top. The clock counts whole microseconds.
struct FakeArm {
  explicit FakeArm(std::vector<double> tops_, long read_us_ = 0) : tops(std::move(tops_)), read_us(read_us_) {}

  std::vector<double> tops;
  long read_us;
  long t_us = 0;
  int reads = 0;
  std::vector<double> sleeps;

  VectorXd read() {
    const double top = tops[std::min<size_t>(reads, tops.size() - 1)];
    ++reads;
    t_us += read_us;
    VectorXd speeds = VectorXd::Constant(7, std::isfinite(top) ? 0.25 * top : 0.0);
    speeds(3) = -top;
    return speeds;
  }

  double now() const { return 1e-6 * static_cast<double>(t_us); }

  RestWait wait(const RestRule& rule) {
    return wait_for_rest(
        rule, [this] { return read(); }, [this] { return now(); },
        [this](double s) {
          sleeps.push_back(s);
          t_us += std::lround(s * 1e6);
        });
  }
};

const RestRule kFranka{0.005, 20, 0.001, 1.0};

void the_wait_ends_at_rest_at_the_last_slow_reading_of_the_run() {
  FakeArm arm{std::vector<double>(30, 0.002)};
  const RestWait out = arm.wait(kFranka);
  check(out.at_rest, "the arm is at rest");
  check(out.readings == 20 && arm.reads == 20, "the wait reads 20 times: " + std::to_string(out.readings));
  check(arm.sleeps == std::vector<double>(19, 0.001), "the wait sleeps one period between two readings");
  check(out.slow == 20 && out.longest_run == 20, "each reading is slow");
}

void a_reading_at_the_speed_limit_or_faster_starts_the_run_again() {
  std::vector<double> tops(10, 0.002);
  tops.push_back(0.005);
  tops.resize(40, 0.002);
  FakeArm arm{tops};
  const RestWait out = arm.wait(kFranka);
  check(out.at_rest && out.readings == 31, "the run starts after the 11th reading: " + std::to_string(out.readings));
  check(out.slow == 30 && out.longest_run == 20, "10 and 20 slow readings in a row");
  check(out.lowest == 0.002 && out.highest == 0.005, "the wait gives the lowest and the highest top speed");
}

void an_arm_that_still_moves_at_the_timeout_is_not_at_rest() {
  std::vector<double> tops;
  for (int i = 0; i < 2000; ++i) tops.push_back(i % 10 == 9 ? 0.03 : 0.003);
  FakeArm arm{tops};
  const RestWait out = arm.wait(kFranka);
  check(!out.at_rest, "the arm is not at rest");
  check(out.readings == 1001 && arm.now() == 1.0, "the wait reads until 1 s passed: " + std::to_string(out.readings));
  check(out.longest_run == 9 && out.slow == 901, "the wait counts the slow readings and the longest run");
  check(out.last == 0.003 && out.lowest == 0.003 && out.highest == 0.03, "the wait gives the speeds that it read");
}

void the_timeout_counts_the_time_of_the_reads() {
  FakeArm arm{std::vector<double>(10, 0.01), 50000};
  const RestWait out = arm.wait(RestRule{0.02, 3, 0.01, 2.0});
  check(out.at_rest && out.readings == 3, "three slow readings, 60 ms apart");

  FakeArm moving{std::vector<double>(100, 0.03), 50000};
  const RestWait late = moving.wait(RestRule{0.02, 3, 0.01, 2.0});
  check(!late.at_rest && late.readings == 34, "the reading that ends past 2 s is the last: " +
                                                  std::to_string(late.readings));
}

void a_timeout_of_zero_takes_one_reading() {
  FakeArm arm({0.03});
  const RestWait out = arm.wait(RestRule{0.005, 20, 0.001, 0.0});
  check(!out.at_rest && out.readings == 1 && arm.sleeps.empty(), "one reading and no sleep");
  FakeArm still({0.001});
  check(still.wait(RestRule{0.005, 1, 0.001, 0.0}).at_rest, "one slow reading is a run of one");
}

void a_reading_with_a_speed_that_is_not_finite_is_not_slow() {
  for (const double bad : {std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity()}) {
    FakeArm arm({0.001, bad, 0.001, bad, 0.001, bad, 0.001, bad, 0.001, bad});
    const RestWait out = arm.wait(RestRule{0.005, 2, 0.001, 0.009});
    check(!out.at_rest && out.readings == 10, "the wait reads until the timeout");
    check(out.slow == 5 && out.longest_run == 1, "a reading that is not finite breaks each run");
    check(std::isnan(out.last), "the top speed of such a reading is NaN");
    check(out.lowest == 0.001 && out.highest == 0.001, "the lowest and the highest skip such a reading");
  }
}

void an_exception_of_a_read_leaves_the_wait() {
  int reads = 0;
  bool left = false;
  try {
    wait_for_rest(
        kFranka,
        [&]() -> VectorXd {
          if (++reads == 3) throw std::runtime_error("lost read");
          return VectorXd::Constant(7, 0.03);
        },
        [] { return 0.0; }, [](double) {});
  } catch (const std::runtime_error& e) {
    left = std::string(e.what()) == "lost read";
  }
  check(left && reads == 3, "the failure of the third read leaves the wait");
}

void each_rule_or_reading_with_no_meaning_is_refused() {
  FakeArm arm({0.001});
  for (const RestRule& bad : {RestRule{0.0, 20, 0.001, 1.0}, RestRule{std::nan(""), 20, 0.001, 1.0},
                              RestRule{0.005, 0, 0.001, 1.0}, RestRule{0.005, 20, -0.001, 1.0},
                              RestRule{0.005, 20, 0.001, std::numeric_limits<double>::infinity()}}) {
    bool refused = false;
    try {
      arm.wait(bad);
    } catch (const std::invalid_argument&) {
      refused = true;
    }
    check(refused && arm.reads == 0, "a rule with no meaning is refused before a read");
  }
  bool refused = false;
  try {
    wait_for_rest(kFranka, [] { return VectorXd(); }, [] { return 0.0; }, [](double) {});
  } catch (const std::invalid_argument&) {
    refused = true;
  }
  check(refused, "a reading with no joint speeds is refused");
}

}  // namespace

int main() {
  const std::vector<std::pair<const char*, std::function<void()>>> tests = {
      {"the_wait_ends_at_rest_at_the_last_slow_reading_of_the_run",
       the_wait_ends_at_rest_at_the_last_slow_reading_of_the_run},
      {"a_reading_at_the_speed_limit_or_faster_starts_the_run_again",
       a_reading_at_the_speed_limit_or_faster_starts_the_run_again},
      {"an_arm_that_still_moves_at_the_timeout_is_not_at_rest", an_arm_that_still_moves_at_the_timeout_is_not_at_rest},
      {"the_timeout_counts_the_time_of_the_reads", the_timeout_counts_the_time_of_the_reads},
      {"a_timeout_of_zero_takes_one_reading", a_timeout_of_zero_takes_one_reading},
      {"a_reading_with_a_speed_that_is_not_finite_is_not_slow", a_reading_with_a_speed_that_is_not_finite_is_not_slow},
      {"an_exception_of_a_read_leaves_the_wait", an_exception_of_a_read_leaves_the_wait},
      {"each_rule_or_reading_with_no_meaning_is_refused", each_rule_or_reading_with_no_meaning_is_refused},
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
