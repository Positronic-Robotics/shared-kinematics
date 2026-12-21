#pragma once

#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>

#include <Eigen/Core>

// The checks of each numeric input of the public API. Each throws std::invalid_argument that names the input. A check
// that passes builds no message, so it takes no heap memory.
namespace shared_kinematics::require {

inline void finite(double x, std::string_view what) {
  if (!std::isfinite(x)) throw std::invalid_argument(std::string(what) + " is not finite");
}

template <typename Derived>
void finite(const Eigen::MatrixBase<Derived>& x, std::string_view what) {
  if (!x.allFinite()) throw std::invalid_argument(std::string(what) + " is not finite");
}

// A length, a speed or a gain: finite, 0 or more.
inline void nonnegative(double x, std::string_view what) {
  if (!(std::isfinite(x) && x >= 0)) throw std::invalid_argument(std::string(what) + " is not finite and 0 or more");
}

inline void positive(double x, std::string_view what) {
  if (!(std::isfinite(x) && x > 0)) throw std::invalid_argument(std::string(what) + " is not finite and above 0");
}

// A cap: above 0, and +inf is no cap.
inline void cap(double x, std::string_view what) {
  if (!(x > 0)) throw std::invalid_argument(std::string(what) + " is not above 0");
}

// Any number but NaN: an infinite value or a value below 0 has a meaning.
inline void not_nan(double x, std::string_view what) {
  if (std::isnan(x)) throw std::invalid_argument(std::string(what) + " is NaN");
}

// A part of a whole: in [0, 1].
inline void fraction(double x, std::string_view what) {
  if (!(x >= 0 && x <= 1)) throw std::invalid_argument(std::string(what) + " is not in [0, 1]");
}

inline void at_least(int x, int least, std::string_view what) {
  if (x < least) throw std::invalid_argument(std::string(what) + " is less than " + std::to_string(least));
}

// An index into `count` items: 0 .. count-1.
inline void index(int i, int count, std::string_view what) {
  if (i < 0 || i >= count)
    throw std::invalid_argument(std::string(what) + " is not in 0 .. " + std::to_string(count - 1));
}

// A direction: finite and not zero. Returns its length, which does not overflow for a large finite vector.
inline double direction(const Eigen::Vector3d& v, std::string_view what) {
  const double norm = v.allFinite() ? v.stableNorm() : std::numeric_limits<double>::quiet_NaN();
  if (!(std::isfinite(norm) && norm > 1e-9))
    throw std::invalid_argument(std::string(what) + " is not a finite direction");
  return norm;
}

// A joint range: lower <= upper, no NaN; an infinite bound is no limit on that side.
inline void joint_range(double lower, double upper, std::string_view what) {
  constexpr double inf = std::numeric_limits<double>::infinity();
  if (std::isnan(lower) || std::isnan(upper) || lower == inf || upper == -inf || !(lower <= upper))
    throw std::invalid_argument(std::string(what) + " lower and upper are not a joint range");
}

// A rigid transform: finite, a homogeneous last row, and a rotation that is orthonormal with determinant +1.
inline void rigid(const Eigen::Matrix4d& m, std::string_view what) {
  if (!m.allFinite() || (m.row(3) - Eigen::RowVector4d(0, 0, 0, 1)).cwiseAbs().maxCoeff() > 1e-9)
    throw std::invalid_argument(std::string(what) + " is not a finite 4x4 homogeneous transform");
  const Eigen::Matrix3d r = m.topLeftCorner<3, 3>();
  if ((r.transpose() * r - Eigen::Matrix3d::Identity()).cwiseAbs().maxCoeff() > 1e-6 || r.determinant() <= 0)
    throw std::invalid_argument(std::string(what) + " has a rotation that is not orthonormal with determinant +1");
}

}  // namespace shared_kinematics::require
