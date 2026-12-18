// Checks capsule set predicates and GJK convex-hull distance in include/shared_kinematics/geometry.hpp.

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

void test_capsule_overlap_and_touching() {
  const auto rod = one_capsule({0, 0, 0}, {1, 0, 0}, 0.05);
  check(sk::capsules_overlap(rod, one_capsule({0.5, 0.09, 0}, {0.5, 0.09, 0}, 0.05)), "close point overlaps rod");
  check(!sk::capsules_overlap(rod, one_capsule({0.5, 0.11, 0}, {0.5, 0.11, 0}, 0.05)), "far point clears rod");
  check(sk::capsules_overlap(one_capsule({1.09, 0, 0}, {1.09, 0, 0}, 0.05), rod), "end cap overlaps");
  check(!sk::capsules_overlap(one_capsule({1.11, 0, 0}, {1.11, 0, 0}, 0.05), rod), "beyond end cap clears");

  // Short crossing capsules (sub-millimeter scale, no fixed tolerance).
  const auto short_a = one_capsule({0, 0, 0}, {0.0005, 0, 0}, 0.0001);
  const auto short_b = one_capsule({0.00025, -0.00025, 0}, {0.00025, 0.00025, 0}, 0.0001);
  check(sk::capsules_overlap(short_a, short_b), "short crossing capsules overlap");

  // Empty sets.
  const sk::CapsuleRows empty(0, 7);
  check(!sk::capsules_overlap(rod, empty), "overlap with empty second is false");
  check(!sk::capsules_overlap(empty, rod), "overlap with empty first is false");
  check(sk::capsules_touching(empty, rod).empty(), "touching with empty first is empty");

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

void test_hull_distance() {
  // Two unit cubes separated along x by 0.5 m.
  sk::PointRows cube_a(8, 3), cube_b(8, 3);
  int idx = 0;
  for (int x : {0, 1}) {
    for (int y : {0, 1}) {
      for (int z : {0, 1}) {
        cube_a.row(idx) << x, y, z;
        cube_b.row(idx) << x + 1.5, y, z;
        ++idx;
      }
    }
  }
  const double gap = sk::hull_distance(cube_a, cube_b);
  check(std::abs(gap - 0.5) < 1e-9, "separated cubes have distance 0.5, got " + std::to_string(gap));

  // Overlapping cubes have distance 0.
  sk::PointRows cube_overlap = cube_a;
  cube_overlap.col(0).array() += 0.5;
  check(sk::hull_distance(cube_a, cube_overlap) == 0.0, "overlapping cubes have distance 0");

  // Touching corner-to-corner cubes.
  sk::PointRows cube_corner = cube_a;
  cube_corner.array() += 1.0;
  check(sk::hull_distance(cube_a, cube_corner) == 0.0, "corner-touching cubes have distance 0");

  // Diagonal separation between two cubes: nearest corners (1, 1, 1) and (2, 2, 2), distance sqrt(3).
  sk::PointRows cube_diag = cube_a;
  cube_diag.array() += 2.0;
  const double diag = sk::hull_distance(cube_a, cube_diag);
  check(std::abs(diag - std::sqrt(3.0)) < 1e-9, "diagonal cubes have distance sqrt(3)");

  // Single points and identical single points.
  sk::PointRows p1(1, 3), p2(1, 3);
  p1 << 1.0, 2.0, 3.0;
  p2 << 1.0, 2.0, 3.0;
  check(sk::hull_distance(p1, p2) == 0.0, "identical points have distance 0");
  p2 << 4.0, 6.0, 3.0;
  check(std::abs(sk::hull_distance(p1, p2) - 5.0) < 1e-12, "two points have Euclidean distance");

  // Flat coplanar tetrahedron / triangle distance.
  sk::PointRows tri_a(3, 3), tri_b(3, 3);
  tri_a << 0, 0, 0, 1, 0, 0, 0, 1, 0;
  tri_b << 0, 0, 0.25, 1, 0, 0.25, 0, 1, 0.25;
  check(std::abs(sk::hull_distance(tri_a, tri_b) - 0.25) < 1e-9, "parallel triangles have distance 0.25");
}

void test_input_validation() {
  const auto valid_cap = one_capsule({0, 0, 0}, {1, 0, 0}, 0.05);
  const auto neg_cap = one_capsule({0, 0, 0}, {1, 0, 0}, -0.01);
  const auto nan_cap = one_capsule({std::numeric_limits<double>::quiet_NaN(), 0, 0}, {1, 0, 0}, 0.05);

  bool threw = false;
  try {
    (void)sk::capsules_overlap(neg_cap, valid_cap);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  check(threw, "negative capsule radius throws");

  threw = false;
  try {
    (void)sk::capsules_lie_inside(valid_cap, nan_cap);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  check(threw, "NaN capsule coordinate throws");

  sk::PointRows empty_pts(0, 3), one_pt(1, 3);
  one_pt << 0, 0, 0;
  threw = false;
  try {
    (void)sk::hull_distance(empty_pts, one_pt);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  check(threw, "empty point set throws");

  sk::PointRows inf_pt(1, 3);
  inf_pt << std::numeric_limits<double>::infinity(), 0, 0;
  threw = false;
  try {
    (void)sk::hull_distance(one_pt, inf_pt);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  check(threw, "non-finite point throws");
}

}  // namespace

int main() {
  try {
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
