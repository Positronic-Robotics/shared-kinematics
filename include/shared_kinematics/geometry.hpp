#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Geometry>

#include "checks.hpp"

namespace shared_kinematics {

// Row-major arrays matching numpy (N, 3) point clouds and (N, 7) capsule sets [ax, ay, az, bx, by, bz, radius].
using PointRows = Eigen::Matrix<double, Eigen::Dynamic, 3, Eigen::RowMajor>;
using CapsuleRows = Eigen::Matrix<double, Eigen::Dynamic, 7, Eigen::RowMajor>;

// When two segment axes count as parallel.
enum class ParallelTest {
  kAngle,     // the squared sine of the angle between the axes is below 1e-12
  kFranka32,  // a * e - b * b <= 1e-12, as positronic-franka#32 tests it; the FR3 self pairs keep it
};
inline constexpr double kParallelBelow = 1e-12;  // the limit of both tests

// The closest points of segments [p1, q1] and [p2, q2] (Ericson, Real-Time Collision Detection, 5.1.9).
// A segment of zero length is a point.
inline std::pair<Eigen::Vector3d, Eigen::Vector3d> closest_points_of_segments(
    const Eigen::Vector3d& p1, const Eigen::Vector3d& q1, const Eigen::Vector3d& p2, const Eigen::Vector3d& q2,
    ParallelTest parallel = ParallelTest::kAngle) {
  constexpr double kPoint = 1e-24;  // m^2: a segment this short is a point
  const Eigen::Vector3d d1 = q1 - p1, d2 = q2 - p2, r = p1 - p2;
  const double a = d1.dot(d1), e = d2.dot(d2), f = d2.dot(r);
  if (a <= kPoint && e <= kPoint) return {p1, p2};
  if (a <= kPoint) return {p1, p2 + std::clamp(f / e, 0.0, 1.0) * d2};
  const double c = d1.dot(r);
  if (e <= kPoint) return {p1 + std::clamp(-c / a, 0.0, 1.0) * d1, p2};
  const double b = d1.dot(d2);
  const double denom = a * e - b * b;
  const double parallel_below = parallel == ParallelTest::kAngle ? kParallelBelow * a * e : kParallelBelow;
  double s = denom > parallel_below ? std::clamp((b * f - c * e) / denom, 0.0, 1.0) : 0.0;
  double t = (b * s + f) / e;
  if (t < 0.0) {
    t = 0.0;
    s = std::clamp(-c / a, 0.0, 1.0);
  } else if (t > 1.0) {
    t = 1.0;
    s = std::clamp((b - c) / a, 0.0, 1.0);
  }
  return {p1 + s * d1, p2 + t * d2};
}

// The most that the distance between closest_points_of_segments exceeds the least distance, for segments of these
// lengths. Axes that count as parallel give one point of the segments, which the angle between them can put too far.
inline double closest_points_excess(double length1, double length2, ParallelTest parallel = ParallelTest::kAngle) {
  const double least_sine = std::sqrt(kParallelBelow);
  const double sine = parallel == ParallelTest::kAngle ? least_sine : least_sine / (length1 * length2);
  return 2.0 * std::max(length1, length2) * std::min(sine, 1.0);
}

// Squared distance from point p to segment [a, b], with no fixed length tolerance.
inline double point_to_segment_distance_sq(const Eigen::Vector3d& p, const Eigen::Vector3d& a,
                                           const Eigen::Vector3d& b) {
  const Eigen::Vector3d d = b - a;
  const double dd = d.squaredNorm();
  const double t = dd > 0.0 ? std::clamp((p - a).dot(d) / dd, 0.0, 1.0) : 0.0;
  return (p - a - t * d).squaredNorm();
}

// Squared least distance between segments [p0, p1] and [q0, q1], with no fixed length tolerance.
inline double segment_distance_sq(const Eigen::Vector3d& p0, const Eigen::Vector3d& p1, const Eigen::Vector3d& q0,
                                  const Eigen::Vector3d& q1) {
  const Eigen::Vector3d d0 = p1 - p0;
  const Eigen::Vector3d d1 = q1 - q0;
  const Eigen::Vector3d r = p0 - q0;
  double best = std::min({
      point_to_segment_distance_sq(p0, q0, q1),
      point_to_segment_distance_sq(p1, q0, q1),
      point_to_segment_distance_sq(q0, p0, p1),
      point_to_segment_distance_sq(q1, p0, p1),
  });
  // Lagrange's identity avoids catastrophic cancellation in (a * e - b * b) for nearly-parallel crossing segments.
  const Eigen::Vector3d n = d0.cross(d1);
  const double denom = n.squaredNorm();
  if (denom > 0.0) {
    const double s = std::clamp(n.dot(d1.cross(r)) / denom, 0.0, 1.0);
    const double t = std::clamp(n.dot(d0.cross(r)) / denom, 0.0, 1.0);
    const double inside = (r + s * d0 - t * d1).squaredNorm();
    if (inside < best) best = inside;
  }
  return best;
}

namespace detail {

inline void check_capsules(const Eigen::Ref<const CapsuleRows>& capsules, std::string_view name) {
  require::finite(capsules, name);
  for (Eigen::Index i = 0; i < capsules.rows(); ++i) {
    if (capsules(i, 6) < 0.0) {
      throw std::invalid_argument(std::string(name) + " has a negative capsule radius");
    }
  }
}

struct CapsuleBound {
  Eigen::Vector3d a;
  Eigen::Vector3d b;
  Eigen::Vector3d center;
  double radius;
  double bound_radius;
};

inline std::vector<CapsuleBound> build_capsule_bounds(const Eigen::Ref<const CapsuleRows>& capsules) {
  std::vector<CapsuleBound> out;
  out.reserve(static_cast<std::size_t>(capsules.rows()));
  for (Eigen::Index i = 0; i < capsules.rows(); ++i) {
    const Eigen::Vector3d a(capsules(i, 0), capsules(i, 1), capsules(i, 2));
    const Eigen::Vector3d b(capsules(i, 3), capsules(i, 4), capsules(i, 5));
    const double radius = capsules(i, 6);
    out.push_back({a, b, 0.5 * (a + b), radius, 0.5 * (b - a).norm() + radius});
  }
  return out;
}

inline bool capsule_pair_touches(const CapsuleBound& first, const CapsuleBound& second) {
  const double bound = first.bound_radius + second.bound_radius;
  const double limit = bound + 1e-12 * (bound + first.center.norm() + second.center.norm());
  if ((first.center - second.center).squaredNorm() >= limit * limit) return false;
  return std::sqrt(segment_distance_sq(first.a, first.b, second.a, second.b)) < first.radius + second.radius;
}

struct Simplex {
  std::array<Eigen::Vector3d, 4> pts{{
      Eigen::Vector3d::Zero(),
      Eigen::Vector3d::Zero(),
      Eigen::Vector3d::Zero(),
      Eigen::Vector3d::Zero(),
  }};
  int size = 0;

  static Simplex of(const Eigen::Vector3d& a) {
    Simplex s;
    s.pts[0] = a;
    s.size = 1;
    return s;
  }

  static Simplex of(const Eigen::Vector3d& a, const Eigen::Vector3d& b) {
    Simplex s;
    s.pts[0] = a;
    s.pts[1] = b;
    s.size = 2;
    return s;
  }

  static Simplex of(const Eigen::Vector3d& a, const Eigen::Vector3d& b, const Eigen::Vector3d& c) {
    Simplex s;
    s.pts[0] = a;
    s.pts[1] = b;
    s.pts[2] = c;
    s.size = 3;
    return s;
  }
};

inline std::pair<Eigen::Vector3d, Simplex> nearest_on_segment(const Eigen::Vector3d& a, const Eigen::Vector3d& b) {
  const Eigen::Vector3d ab = b - a;
  const double dd = ab.squaredNorm();
  if (dd <= 0.0) {
    return a.squaredNorm() <= b.squaredNorm() ? std::pair{a, Simplex::of(a)} : std::pair{b, Simplex::of(b)};
  }
  const double t = std::clamp(-a.dot(ab) / dd, 0.0, 1.0);
  if (t == 0.0) return {a, Simplex::of(a)};
  if (t == 1.0) return {b, Simplex::of(b)};
  return {a + t * ab, Simplex::of(a, b)};
}

// The point of triangle [a, b, c] nearest to the origin, and the minimal subset of corners holding it
// (Ericson, Real-Time Collision Detection, 5.1.5).
inline std::pair<Eigen::Vector3d, Simplex> nearest_on_triangle(const Eigen::Vector3d& a, const Eigen::Vector3d& b,
                                                               const Eigen::Vector3d& c) {
  const Eigen::Vector3d ab = b - a;
  const Eigen::Vector3d ac = c - a;
  const double d1 = -ab.dot(a);
  const double d2 = -ac.dot(a);
  if (d1 <= 0.0 && d2 <= 0.0) return {a, Simplex::of(a)};

  const double d3 = -ab.dot(b);
  const double d4 = -ac.dot(b);
  if (d3 >= 0.0 && d4 <= d3) return {b, Simplex::of(b)};

  const double vc = d1 * d4 - d3 * d2;
  if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) {
    const double denom = d1 - d3;
    if (denom > 0.0) return {a + (d1 / denom) * ab, Simplex::of(a, b)};
    return nearest_on_segment(a, b);
  }

  const double d5 = -ab.dot(c);
  const double d6 = -ac.dot(c);
  if (d6 >= 0.0 && d5 <= d6) return {c, Simplex::of(c)};

  const double vb = d5 * d2 - d1 * d6;
  if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) {
    const double denom = d2 - d6;
    if (denom > 0.0) return {a + (d2 / denom) * ac, Simplex::of(a, c)};
    return nearest_on_segment(a, c);
  }

  const double va = d3 * d6 - d5 * d4;
  if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0) {
    const double denom = (d4 - d3) + (d5 - d6);
    if (denom > 0.0) return {b + ((d4 - d3) / denom) * (c - b), Simplex::of(b, c)};
    return nearest_on_segment(b, c);
  }

  const double total = va + vb + vc;
  if (total <= 0.0) {
    // Degenerate zero-area triangle: return the closest point across its three edges.
    auto best = nearest_on_segment(a, b);
    const auto cand_ac = nearest_on_segment(a, c);
    if (cand_ac.first.squaredNorm() < best.first.squaredNorm()) best = cand_ac;
    const auto cand_bc = nearest_on_segment(b, c);
    if (cand_bc.first.squaredNorm() < best.first.squaredNorm()) best = cand_bc;
    return best;
  }
  return {a + ab * (vb / total) + ac * (vc / total), Simplex::of(a, b, c)};
}

// The point of the convex hull of simplex (1 to 4 points) nearest to the origin.
// Reduces simplex in place to the minimal subset of corners holding that point.
inline Eigen::Vector3d nearest_on_simplex(Simplex& s) {
  constexpr double kFlatSimplexRel = 1e-12;
  if (s.size == 1) return s.pts[0];
  if (s.size == 2) {
    auto [nearest, reduced] = nearest_on_segment(s.pts[0], s.pts[1]);
    s = reduced;
    return nearest;
  }
  if (s.size == 3) {
    auto [nearest, reduced] = nearest_on_triangle(s.pts[0], s.pts[1], s.pts[2]);
    s = reduced;
    return nearest;
  }

  // Check flatness across the tetrahedron as a whole: if any face is degenerate/flat, inspect all 4 faces
  // so a thin tetrahedron never evaluates only a non-closest subset of faces.
  struct FaceData {
    Eigen::Vector3d v[3];
    Eigen::Vector3d normal;
    double corner_side;
  };
  FaceData faces[4];
  bool is_flat = false;
  for (int k = 0; k < 4; ++k) {
    int idx = 0;
    for (int i = 0; i < 4; ++i) {
      if (i != k) faces[k].v[idx++] = s.pts[i];
    }
    faces[k].normal = (faces[k].v[1] - faces[k].v[0]).cross(faces[k].v[2] - faces[k].v[0]);
    const Eigen::Vector3d to_corner = s.pts[k] - faces[k].v[0];
    faces[k].corner_side = faces[k].normal.dot(to_corner);
    if (std::abs(faces[k].corner_side) <= kFlatSimplexRel * faces[k].normal.norm() * to_corner.norm()) {
      is_flat = true;
    }
  }

  bool found_face = false;
  Eigen::Vector3d best_point = Eigen::Vector3d::Zero();
  double best_dist_sq = 0.0;
  Simplex best_simplex = s;
  for (int k = 0; k < 4; ++k) {
    if (is_flat || faces[k].normal.dot(-faces[k].v[0]) * faces[k].corner_side < 0.0) {
      auto [point, reduced] = nearest_on_triangle(faces[k].v[0], faces[k].v[1], faces[k].v[2]);
      const double dist_sq = point.squaredNorm();
      if (!found_face || dist_sq < best_dist_sq) {
        found_face = true;
        best_point = point;
        best_dist_sq = dist_sq;
        best_simplex = reduced;
      }
    }
  }
  if (!found_face) return Eigen::Vector3d::Zero();
  s = best_simplex;
  return best_point;
}

}  // namespace detail

// For each capsule of first, whether it touches any capsule of second (distance strictly below sum of radii).
inline std::vector<std::uint8_t> capsules_touching(const Eigen::Ref<const CapsuleRows>& first,
                                                   const Eigen::Ref<const CapsuleRows>& second) {
  detail::check_capsules(first, "first");
  detail::check_capsules(second, "second");
  std::vector<std::uint8_t> touches(static_cast<std::size_t>(first.rows()), 0);
  if (first.rows() == 0 || second.rows() == 0) return touches;
  const auto a = detail::build_capsule_bounds(first);
  const auto b = detail::build_capsule_bounds(second);
  for (std::size_t i = 0; i < a.size(); ++i) {
    for (std::size_t j = 0; j < b.size(); ++j) {
      if (detail::capsule_pair_touches(a[i], b[j])) {
        touches[i] = 1;
        break;
      }
    }
  }
  return touches;
}

// Whether any capsule of first touches any capsule of second.
inline bool capsules_overlap(const Eigen::Ref<const CapsuleRows>& first, const Eigen::Ref<const CapsuleRows>& second) {
  detail::check_capsules(first, "first");
  detail::check_capsules(second, "second");
  if (first.rows() == 0 || second.rows() == 0) return false;
  const auto a = detail::build_capsule_bounds(first);
  const auto b = detail::build_capsule_bounds(second);
  for (std::size_t i = 0; i < a.size(); ++i) {
    for (std::size_t j = 0; j < b.size(); ++j) {
      if (detail::capsule_pair_touches(a[i], b[j])) return true;
    }
  }
  return false;
}

// Whether each capsule of inner lies inside one capsule of outer.
inline bool capsules_lie_inside(const Eigen::Ref<const CapsuleRows>& inner,
                                const Eigen::Ref<const CapsuleRows>& outer) {
  detail::check_capsules(inner, "inner");
  detail::check_capsules(outer, "outer");
  if (inner.rows() == 0) return true;
  if (outer.rows() == 0) return false;

  struct OuterSegment {
    Eigen::Vector3d a;
    Eigen::Vector3d d;
    double dd;
    double radius;
    double max_abs;
  };
  std::vector<OuterSegment> segments;
  segments.reserve(static_cast<std::size_t>(outer.rows()));
  for (Eigen::Index j = 0; j < outer.rows(); ++j) {
    const Eigen::Vector3d oa(outer(j, 0), outer(j, 1), outer(j, 2));
    const Eigen::Vector3d ob(outer(j, 3), outer(j, 4), outer(j, 5));
    const Eigen::Vector3d od = ob - oa;
    const double max_abs = outer.row(j).cwiseAbs().maxCoeff();
    segments.push_back({oa, od, od.squaredNorm(), outer(j, 6), max_abs});
  }

  for (Eigen::Index i = 0; i < inner.rows(); ++i) {
    const Eigen::Vector3d ia(inner(i, 0), inner(i, 1), inner(i, 2));
    const Eigen::Vector3d ib(inner(i, 3), inner(i, 4), inner(i, 5));
    const double irad = inner(i, 6);
    const double inner_max_abs = inner.row(i).cwiseAbs().maxCoeff();
    bool held = false;
    for (const auto& seg : segments) {
      // Scale roundoff to this pair alone so an unrelated distant capsule cannot loosen containment.
      const double roundoff = 1e-12 * std::max(inner_max_abs, seg.max_abs);
      const double room = seg.radius - irad + roundoff;
      if (room < 0.0) continue;
      const double ta = seg.dd > 0.0 ? std::clamp((ia - seg.a).dot(seg.d) / seg.dd, 0.0, 1.0) : 0.0;
      if ((ia - seg.a - ta * seg.d).norm() > room) continue;
      const double tb = seg.dd > 0.0 ? std::clamp((ib - seg.a).dot(seg.d) / seg.dd, 0.0, 1.0) : 0.0;
      if ((ib - seg.a - tb * seg.d).norm() <= room) {
        held = true;
        break;
      }
    }
    if (!held) return false;
  }
  return true;
}

// Least distance between the convex hulls of two non-empty point sets (GJK), or 0 where the hulls meet.
inline double hull_distance(const Eigen::Ref<const PointRows>& first, const Eigen::Ref<const PointRows>& second) {
  if (first.rows() == 0) throw std::invalid_argument("first has no points");
  if (second.rows() == 0) throw std::invalid_argument("second has no points");
  require::finite(first, "first");
  require::finite(second, "second");

  constexpr double kGjkRelTol = 1e-12;
  constexpr double kOriginRelTolSq = 1e-24;
  constexpr int kMaxIterations = 128;

  Eigen::Vector3d v = first.row(0).transpose() - second.row(0).transpose();
  if (v.squaredNorm() == 0.0) return 0.0;

  detail::Simplex simplex = detail::Simplex::of(v);
  for (int iter = 0; iter < kMaxIterations; ++iter) {
    Eigen::Index min_i = 0;
    double min_dot = first.row(0).dot(v);
    for (Eigen::Index i = 1; i < first.rows(); ++i) {
      const double d = first.row(i).dot(v);
      if (d < min_dot) {
        min_dot = d;
        min_i = i;
      }
    }

    Eigen::Index max_j = 0;
    double max_dot = second.row(0).dot(v);
    for (Eigen::Index j = 1; j < second.rows(); ++j) {
      const double d = second.row(j).dot(v);
      if (d > max_dot) {
        max_dot = d;
        max_j = j;
      }
    }

    const Eigen::Vector3d w = first.row(min_i).transpose() - second.row(max_j).transpose();
    const double v_sq = v.squaredNorm();
    if (v_sq - v.dot(w) <= kGjkRelTol * v_sq) break;
    bool duplicate = false;
    for (int k = 0; k < simplex.size; ++k) {
      if (simplex.pts[k] == w) {
        duplicate = true;
        break;
      }
    }
    if (duplicate) break;
    simplex.pts[simplex.size++] = w;
    v = detail::nearest_on_simplex(simplex);
    double max_vertex_sq = 0.0;
    for (int k = 0; k < simplex.size; ++k) {
      max_vertex_sq = std::max(max_vertex_sq, simplex.pts[k].squaredNorm());
    }
    if (v.squaredNorm() <= kOriginRelTolSq * max_vertex_sq || simplex.size == 4) return 0.0;
  }
  return v.norm();
}

}  // namespace shared_kinematics
