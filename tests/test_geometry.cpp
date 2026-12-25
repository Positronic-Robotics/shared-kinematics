// Checks capsule set predicates, segment distances, and GJK convex-hull distance in geometry.hpp.

#include <cmath>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "shared_kinematics/geometry.hpp"

namespace {

using Eigen::Vector3d;
namespace sk = shared_kinematics;

struct Failure {
  std::string what;
};

void check(bool ok, const std::string& what) {
  if (!ok) throw Failure{what};
}

sk::CapsuleRows one_capsule(const Vector3d& a, const Vector3d& b, double r) {
  sk::CapsuleRows c(1, 7);
  c << a.x(), a.y(), a.z(), b.x(), b.y(), b.z(), r;
  return c;
}

void test_segment_distances() {
  // Zero-length segments.
  check(std::abs(sk::point_to_segment_distance_sq({3, 4, 0}, {0, 0, 0}, {0, 0, 0}) - 25.0) < 1e-12,
        "point to point distance");
  check(std::abs(sk::segment_distance_sq({0, 0, 0}, {0, 0, 0}, {3, 4, 0}, {3, 4, 0}) - 25.0) < 1e-12,
        "point-point segment distance");

  // 3D skew segments with interior closest points at (0.5, 0.5, 0) and (0.5, 0.5, 2).
  const double skew_sq = sk::segment_distance_sq({0, 0.5, 0}, {1, 0.5, 0}, {0.5, 0, 2}, {0.5, 1, 2});
  check(std::abs(skew_sq - 4.0) < 1e-12, "3D skew interior distance is 2.0");

  // Parallel collinear separated segments.
  const double para_sq = sk::segment_distance_sq({0, 0, 0}, {1, 0, 0}, {3, 0, 0}, {4, 0, 0});
  check(std::abs(para_sq - 4.0) < 1e-12, "collinear separated segments distance is 2.0");

  // Nearly-parallel crossing segments (angle ~6e-9 rad): must detect interior crossing at (500, 0, 0).
  const double cross_sq = sk::segment_distance_sq({0, 0, 0}, {1000, 0, 0}, {0, -3e-6, 0}, {1000, 3e-6, 0});
  check(cross_sq < 1e-20, "nearly-parallel crossing segments have ~0 distance");
}

// closest_points_of_segments takes one end for axes that count as parallel. Its distance stays within
// closest_points_excess of the least distance.
void test_closest_points_excess() {
  std::mt19937 rng(5);
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  const auto vector = [&] { return Vector3d(u(rng), u(rng), u(rng)); };
  for (sk::ParallelTest parallel : {sk::ParallelTest::kAngle, sk::ParallelTest::kFranka32}) {
    double most = 0.0;
    for (int trial = 0; trial < 200000; ++trial) {
      const double length1 = 0.3 * std::pow(10.0, u(rng) - 1.0), length2 = 0.3 * std::pow(10.0, u(rng) - 1.0);
      const Vector3d p1 = 0.2 * vector(), p2 = 0.2 * vector(), way = vector().normalized();
      const Vector3d turned = (way + std::pow(10.0, 4.0 * u(rng) - 5.0) * vector()).normalized();
      const Vector3d q1 = p1 + length1 * way, q2 = p2 + (trial % 2 ? length2 : -length2) * turned;
      const auto [a, b] = sk::closest_points_of_segments(p1, q1, p2, q2, parallel);
      const double over = (a - b).norm() - std::sqrt(sk::segment_distance_sq(p1, q1, p2, q2));
      const double bound = sk::closest_points_excess(length1, length2, parallel);
      check(over > -1e-9 && over < bound + 1e-9, "closest_points_of_segments stays within its excess");
      most = std::max(most, over / bound);
    }
    check(most > 0.1, "the axes seldom count as parallel");
  }
}

void test_capsule_overlap_and_touching() {
  const auto rod = one_capsule({0, 0, 0}, {1, 0, 0}, 0.05);
  check(sk::capsules_overlap(rod, one_capsule({0.5, 0.09, 0}, {0.5, 0.09, 0}, 0.05)), "close point overlaps rod");
  check(!sk::capsules_overlap(rod, one_capsule({0.5, 0.11, 0}, {0.5, 0.11, 0}, 0.05)), "far point clears rod");
  check(!sk::capsules_overlap(rod, one_capsule({0.5, 0.10, 0}, {0.5, 0.10, 0}, 0.05)), "exact tangency is false");
  check(!sk::capsules_overlap(one_capsule({0, 0, 0}, {1, 0, 0}, 0.0), one_capsule({0.5, 0, 0}, {0.5, 0, 0}, 0.0)),
        "zero-radius touching is false (strict <)");
  check(sk::capsules_overlap(one_capsule({1.09, 0, 0}, {1.09, 0, 0}, 0.05), rod), "end cap overlaps");
  check(!sk::capsules_overlap(one_capsule({1.11, 0, 0}, {1.11, 0, 0}, 0.05), rod), "beyond end cap clears");

  // Nearly-parallel crossing capsules at kilometer scale.
  check(sk::capsules_overlap(one_capsule({0, 0, 0}, {1000, 0, 0}, 1e-6),
                             one_capsule({0, -3e-6, 0}, {1000, 3e-6, 0}, 1e-6)),
        "nearly-parallel crossing capsules overlap");

  // Short crossing capsules (sub-millimeter scale, no fixed tolerance).
  const auto short_a = one_capsule({0, 0, 0}, {0.0005, 0, 0}, 0.0001);
  const auto short_b = one_capsule({0.00025, -0.00025, 0}, {0.00025, 0.00025, 0}, 0.0001);
  check(sk::capsules_overlap(short_a, short_b), "short crossing capsules overlap");

  // Grazing collinear capsules right inside sum of radii (tests broad-phase safety padding).
  std::mt19937 rng(7);
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  for (int i = 0; i < 500; ++i) {
    const Vector3d dir = Vector3d(u(rng), u(rng), u(rng)).normalized();
    const Vector3d p0(u(rng), u(rng), u(rng));
    const Vector3d p1 = p0 + dir * 0.7;
    const double r = 0.05;
    const Vector3d q0 = p1 + dir * (2.0 * r - 1e-13);
    const Vector3d q1 = q0 + dir * 0.6;
    check(sk::capsules_overlap(one_capsule(p0, p1, r), one_capsule(q0, q1, r)), "grazing collinear pair overlaps");
  }

  // Empty sets.
  const sk::CapsuleRows empty(0, 7);
  check(!sk::capsules_overlap(rod, empty), "overlap with empty second is false");
  check(!sk::capsules_overlap(empty, rod), "overlap with empty first is false");
  check(sk::capsules_touching(empty, rod).empty(), "touching with empty first is empty");
  const auto none_touch = sk::capsules_touching(rod, empty);
  check(none_touch.size() == 1 && none_touch[0] == 0, "touching with empty second returns zeros");

  // Per-row touching mask.
  sk::CapsuleRows many(3, 7);
  many << 0.5, 0.09, 0, 0.5, 0.09, 0, 0.05,  // touches
      0.5, 0.25, 0, 0.5, 0.25, 0, 0.05,      // clear
      1.05, 0, 0, 1.5, 0, 0, 0.05;           // touches end cap
  const auto mask = sk::capsules_touching(many, rod);
  check(mask.size() == 3 && mask[0] == 1 && mask[1] == 0 && mask[2] == 1, "touching mask matches each row");
}

void test_capsules_lie_inside() {
  const auto rod = one_capsule({0, 0, 0}, {1, 0, 0}, 0.1);
  check(sk::capsules_lie_inside(one_capsule({0.2, 0, 0}, {0.8, 0.04, 0}, 0.05), rod), "inner rod fits inside");
  check(!sk::capsules_lie_inside(one_capsule({0.2, 0, 0}, {0.8, 0.06, 0}, 0.05), rod), "protruding end fails");
  check(!sk::capsules_lie_inside(one_capsule({0.2, 0, 0}, {1.2, 0, 0}, 0.05), rod), "past end cap fails");

  // Inner capsule spanning two overlapping outer capsules must return false (must fit inside ONE outer capsule).
  sk::CapsuleRows two_outer(2, 7);
  two_outer << 0, 0, 0, 1, 0, 0, 0.1, 0.8, 0, 0, 2, 0, 0, 0.1;
  check(!sk::capsules_lie_inside(one_capsule({0.2, 0, 0}, {1.8, 0, 0}, 0.05), two_outer),
        "inner spanning two outer capsules fails");

  // An unrelated distant outer capsule must not loosen containment roundoff.
  sk::CapsuleRows with_far(2, 7);
  with_far << 0, 0, 0, 1, 0, 0, 0.1, 1e6, 0, 0, 1e6 + 1, 0, 0, 0.1;
  check(!sk::capsules_lie_inside(one_capsule({0, 0, 0}, {1, 0, 0}, 0.1000005), with_far),
        "distant outer capsule does not inflate roundoff");

  // Point capsules at the origin with equal radius.
  const auto origin_sphere = one_capsule({0, 0, 0}, {0, 0, 0}, 0.1);
  check(sk::capsules_lie_inside(origin_sphere, origin_sphere), "origin sphere lies inside itself");

  const sk::CapsuleRows empty(0, 7);
  check(sk::capsules_lie_inside(empty, empty), "empty inner lies inside empty outer");
  check(!sk::capsules_lie_inside(rod, empty), "non-empty inner fails empty outer");

  // Self-containment across scales with equal radii (tests roundoff term).
  std::mt19937 rng(42);
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  for (const double scale : {1e-6, 1e-3, 1.0, 1e3}) {
    for (int i = 0; i < 50; ++i) {
      const Vector3d a(scale * u(rng), scale * u(rng), scale * u(rng));
      const Vector3d b(scale * u(rng), scale * u(rng), scale * u(rng));
      const auto own = one_capsule(a, b, 0.05 * scale);
      check(sk::capsules_lie_inside(own, own), "capsule lies inside itself");
    }
  }
}

sk::PointRows make_cube(double origin_x, double origin_y, double origin_z, double side) {
  sk::PointRows c(8, 3);
  int idx = 0;
  for (int x : {0, 1}) {
    for (int y : {0, 1}) {
      for (int z : {0, 1}) {
        c.row(idx++) << origin_x + x * side, origin_y + y * side, origin_z + z * side;
      }
    }
  }
  return c;
}

void test_hull_distance() {
  // Separated, overlapping, touching, and diagonal cubes across scales (nm to km).
  for (const double s : {1e-9, 1e-6, 1.0, 1e3}) {
    const auto a = make_cube(0, 0, 0, s);
    const auto sep = make_cube(1.5 * s, 0, 0, s);
    const double gap = sk::hull_distance(a, sep);
    check(std::abs(gap - 0.5 * s) <= 1e-9 * s, "separated cubes gap mismatch at scale " + std::to_string(s));
    check(std::abs(sk::hull_distance(sep, a) - gap) <= 1e-12 * s, "hull_distance is symmetric");

    const auto overlap = make_cube(0.5 * s, 0, 0, s);
    check(sk::hull_distance(a, overlap) == 0.0, "overlapping cubes have distance 0");

    const auto corner = make_cube(s, s, s, s);
    check(sk::hull_distance(a, corner) == 0.0, "corner-touching cubes have distance 0");

    const auto diag = make_cube(2.0 * s, 2.0 * s, 2.0 * s, s);
    check(std::abs(sk::hull_distance(a, diag) - std::sqrt(3.0) * s) <= 1e-9 * s, "diagonal cubes distance");
  }

  // Vertex-order invariance on sub-micron touching/overlapping/separated hulls.
  sk::PointRows seg_fwd(2, 3), seg_rev(2, 3), pt(1, 3);
  pt << 0.0, 0.0, 0.0;
  seg_fwd << 5e-7, 0.0, 0.0, -1e-7, 0.0, 0.0;
  seg_rev << -1e-7, 0.0, 0.0, 5e-7, 0.0, 0.0;
  check(sk::hull_distance(seg_fwd, pt) == 0.0 && sk::hull_distance(seg_rev, pt) == 0.0,
        "overlapping sub-micron segment contains origin regardless of vertex order");

  seg_fwd << 5e-7, 0.0, 0.0, 1.0, 0.0, 0.0;
  seg_rev << 1.0, 0.0, 0.0, 5e-7, 0.0, 0.0;
  check(std::abs(sk::hull_distance(seg_fwd, pt) - 5e-7) < 1e-15 &&
            std::abs(sk::hull_distance(seg_rev, pt) - 5e-7) < 1e-15,
        "separated sub-micron hull distance is independent of vertex order");

  // 3D edge-to-edge closest feature (two skew segments).
  sk::PointRows e1(2, 3), e2(2, 3);
  e1 << 0, 0.5, 0, 1, 0.5, 0;
  e2 << 0.5, 0, 0.75, 0.5, 1, 0.75;
  check(std::abs(sk::hull_distance(e1, e2) - 0.75) < 1e-12, "3D edge-to-edge distance is 0.75");

  // Coplanar overlapping 4-point squares (degenerate flat 4-simplices).
  sk::PointRows sq1(4, 3), sq2(4, 3);
  sq1 << 0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0;
  sq2 << 0.5, 0.5, 0, 1.5, 0.5, 0, 1.5, 1.5, 0, 0.5, 1.5, 0;
  check(sk::hull_distance(sq1, sq2) == 0.0, "overlapping coplanar squares have distance 0");

  // Duplicate and 1-ULP near-duplicate vertices must never produce NaN.
  sk::PointRows dup(3, 3);
  dup << 1.0, 1.0, 0.0, 1.0 + 2.220446049250313e-16, 1.0 - 2.220446049250313e-16, 0.0, 2.0, 2.0, 0.0;
  const double d_dup = sk::hull_distance(dup, pt);
  check(std::isfinite(d_dup) && std::abs(d_dup - std::sqrt(2.0)) < 1e-12, "near-duplicate vertices avoid NaN");

  // Collinear degenerate points (all 4-simplices zero-normal): must not falsely return 0.
  sk::PointRows col1(5, 3), col2(5, 3);
  col1 << 0, 0, 0, 1, 0, 0, 2, 0, 0, 3, 0, 0, 4, 0, 0;
  col2 << 0, 2, 0, 1, 2, 0, 2, 2, 0, 3, 2, 0, 4, 2, 0;
  check(std::abs(sk::hull_distance(col1, col2) - 2.0) < 1e-12, "parallel collinear point sets have distance 2.0");

  // Single points and identical single points.
  sk::PointRows p1(1, 3), p2(1, 3);
  p1 << 1.0, 2.0, 3.0;
  p2 << 1.0, 2.0, 3.0;
  check(sk::hull_distance(p1, p2) == 0.0, "identical points have distance 0");
  p2 << 4.0, 6.0, 3.0;
  check(std::abs(sk::hull_distance(p1, p2) - 5.0) < 1e-12, "two points have Euclidean distance");

  // Direct tests of degenerate 3- and 4-simplices in detail::nearest_on_triangle / nearest_on_simplex.
  {
    const Vector3d a(1.0, 1.0, 0.0);
    const Vector3d b(1.0 + 2.220446049250313e-16, 1.0 - 2.220446049250313e-16, 0.0);
    const Vector3d c(2.0, 2.0, 0.0);
    const auto [pt_tri, tri_s] = sk::detail::nearest_on_triangle(a, b, c);
    check(pt_tri.allFinite() && std::abs(pt_tri.norm() - std::sqrt(2.0)) < 1e-12 && tri_s.size >= 1,
          "nearest_on_triangle handles 1-ULP near-duplicate corners without NaN");

    // Collinear triangle straddling the nearest point (0, 1, 0) on edge [a, b].
    const auto [pt_col, col_s] = sk::detail::nearest_on_triangle({-1.0, 1.0, 0.0}, {1.0, 1.0, 0.0}, {0.5, 1.0, 0.0});
    check(pt_col.allFinite() && std::abs(pt_col.norm() - 1.0) < 1e-12 && col_s.size == 2,
          "nearest_on_triangle projects collinear triangle onto closest edge");

    // All-4-collinear zero-normal 4-simplex at y = 2 must return distance 2 (not 0).
    sk::detail::Simplex s_col;
    s_col.pts = {{{-1.0, 2.0, 0.0}, {1.0, 2.0, 0.0}, {2.0, 2.0, 0.0}, {3.0, 2.0, 0.0}}};
    s_col.size = 4;
    const Vector3d v_col = sk::detail::nearest_on_simplex(s_col);
    check(std::abs(v_col.norm() - 2.0) < 1e-12 && s_col.size <= 2,
          "4-collinear zero-normal simplex returns true edge distance 2.0");

    // Coplanar 4-simplex containing the origin in the z = 0 plane returns ~0.
    sk::detail::Simplex s_coplanar;
    s_coplanar.pts = {{{-1.0, -1.0, 0.0}, {1.0, -1.0, 0.0}, {1.0, 1.0, 0.0}, {-1.0, 1.0, 0.0}}};
    s_coplanar.size = 4;
    const Vector3d v_cop = sk::detail::nearest_on_simplex(s_coplanar);
    check(v_cop.norm() < 1e-12, "coplanar 4-simplex containing origin returns 0");

    // Coplanar 4-simplex separated at z = 0.5 returns 0.5 (origin projects onto the square's diagonal -> 2-point simplex).
    sk::detail::Simplex s_sep;
    s_sep.pts = {{{-1.0, -1.0, 0.5}, {1.0, -1.0, 0.5}, {1.0, 1.0, 0.5}, {-1.0, 1.0, 0.5}}};
    s_sep.size = 4;
    const Vector3d v_sep = sk::detail::nearest_on_simplex(s_sep);
    check(std::abs(v_sep.norm() - 0.5) < 1e-12 && s_sep.size <= 3, "coplanar separated 4-simplex returns 0.5");

    // Thin origin-containing tetrahedron near flatness threshold inspects all faces and returns ~0.
    sk::detail::Simplex s_thin;
    s_thin.pts = {{{-1.0, -1.0, -1e-13}, {1.0, -1.0, -1e-13}, {0.0, 1.0, -1e-13}, {0.0, 0.0, 1e-13}}};
    s_thin.size = 4;
    const Vector3d v_thin = sk::detail::nearest_on_simplex(s_thin);
    check(v_thin.norm() <= 1e-12, "thin origin-containing tetrahedron returns <= 1e-12");
  }
}

void test_input_validation() {
  const auto valid_cap = one_capsule({0, 0, 0}, {1, 0, 0}, 0.05);
  const auto neg_cap = one_capsule({0, 0, 0}, {1, 0, 0}, -0.01);
  const auto nan_cap = one_capsule({std::numeric_limits<double>::quiet_NaN(), 0, 0}, {1, 0, 0}, 0.05);
  const sk::CapsuleRows empty_cap(0, 7);

  auto expect_throws = [](auto fn, const std::string& label) {
    bool threw = false;
    try {
      fn();
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    check(threw, label);
  };

  expect_throws([&] { (void)sk::capsules_overlap(neg_cap, valid_cap); }, "overlap negative first radius throws");
  expect_throws([&] { (void)sk::capsules_overlap(empty_cap, neg_cap); }, "overlap empty first invalid second throws");
  expect_throws([&] { (void)sk::capsules_touching(valid_cap, nan_cap); }, "touching NaN second throws");
  expect_throws([&] { (void)sk::capsules_touching(empty_cap, neg_cap); }, "touching empty first invalid second throws");
  expect_throws([&] { (void)sk::capsules_lie_inside(valid_cap, nan_cap); }, "lie_inside NaN second throws");
  expect_throws([&] { (void)sk::capsules_lie_inside(empty_cap, neg_cap); }, "lie_inside empty first invalid second");

  sk::PointRows empty_pts(0, 3), one_pt(1, 3), inf_pt(1, 3);
  one_pt << 0, 0, 0;
  inf_pt << std::numeric_limits<double>::infinity(), 0, 0;
  expect_throws([&] { (void)sk::hull_distance(empty_pts, one_pt); }, "empty first point set throws");
  expect_throws([&] { (void)sk::hull_distance(one_pt, empty_pts); }, "empty second point set throws");
  expect_throws([&] { (void)sk::hull_distance(one_pt, inf_pt); }, "non-finite second point throws");
}

}  // namespace

int main() {
  try {
    test_segment_distances();
    test_closest_points_excess();
    test_capsule_overlap_and_touching();
    test_capsules_lie_inside();
    test_hull_distance();
    test_input_validation();
  } catch (const Failure& f) {
    std::cerr << "FAIL: " << f.what << "\n";
    return 1;
  }
  std::cout << "test_geometry: all checks passed\n";
  return 0;
}
