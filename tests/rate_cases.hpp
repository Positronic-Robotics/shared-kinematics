// The text format of tests/rate_cases.txt: one RateLimiter step per line, its input and the result of the C++ core.
// Each line: label dt max_dt n, then max_speed max_accel lower upper q dq goal (n numbers each), then the result:
// q dq (n numbers each), accel_bound (0 or 1), the count of joint_limit, and its joints.

#pragma once

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <ostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "shared_kinematics/rate_limiter.hpp"

namespace rate_cases {

struct RateCase {
  std::string label;
  shared_kinematics::RateLimits limits;
  Eigen::VectorXd q, dq, goal;
  double dt = 0.0;
  shared_kinematics::RateStep result;
};

inline void write_number(std::ostream& out, double x) { out << ' ' << std::setprecision(17) << x; }

inline void write_vector(std::ostream& out, const Eigen::VectorXd& x) {
  for (double v : x) write_number(out, v);
}

inline void write_case(std::ostream& out, const RateCase& c) {
  out << c.label;
  write_number(out, c.dt);
  write_number(out, c.limits.caps.max_dt);
  out << ' ' << c.q.size();
  for (const Eigen::VectorXd* x : {&c.limits.caps.max_speed, &c.limits.caps.max_accel, &c.limits.lower,
                                   &c.limits.upper, &c.q, &c.dq, &c.goal, &c.result.q, &c.result.dq})
    write_vector(out, *x);
  out << ' ' << int(c.result.accel_bound) << ' ' << c.result.joint_limit.size();
  for (int j : c.result.joint_limit) out << ' ' << j;
  out << '\n';
}

// strtod reads "inf" and "-inf"; operator>> does not.
inline double read_number(std::istream& in) {
  std::string token;
  if (!(in >> token)) throw std::runtime_error("a case line ends early");
  char* end = nullptr;
  const double x = std::strtod(token.c_str(), &end);
  if (end != token.c_str() + token.size()) throw std::runtime_error("not a number: " + token);
  return x;
}

inline Eigen::VectorXd read_vector(std::istream& in, int n) {
  Eigen::VectorXd x(n);
  for (int i = 0; i < n; ++i) x(i) = read_number(in);
  return x;
}

inline std::vector<RateCase> read_cases(const std::filesystem::path& path) {
  std::ifstream file(path);
  if (!file) throw std::runtime_error("cannot read " + path.string());
  std::vector<RateCase> cases;
  std::string line;
  while (std::getline(file, line)) {
    std::istringstream in(line);
    RateCase c;
    in >> c.label;
    c.dt = read_number(in);
    c.limits.caps.max_dt = read_number(in);
    const int n = static_cast<int>(read_number(in));
    for (Eigen::VectorXd* x : {&c.limits.caps.max_speed, &c.limits.caps.max_accel, &c.limits.lower,
                               &c.limits.upper, &c.q, &c.dq, &c.goal, &c.result.q, &c.result.dq})
      *x = read_vector(in, n);
    c.result.accel_bound = read_number(in) != 0.0;
    const int limited = static_cast<int>(read_number(in));
    for (int i = 0; i < limited; ++i) c.result.joint_limit.push_back(static_cast<int>(read_number(in)));
    cases.push_back(std::move(c));
  }
  return cases;
}

}  // namespace rate_cases
