#pragma once

#include <cmath>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Geometry>

#include "chain.hpp"
#include "checks.hpp"
#include "geometry.hpp"

namespace shared_kinematics {

// A capsule fixed to a link: the segment [a, b] in link axes, grown by `radius`. a == b gives a sphere.
struct Capsule {
  std::string name;
  int link = 0;
  Eigen::Vector3d a = Eigen::Vector3d::Zero();
  Eigen::Vector3d b = Eigen::Vector3d::Zero();
  double radius = 0.0;
};

// A pad may go past a side by its allowance; a rigid part keeps a margin.
enum class Role { kPad, kRigid };

// Where a hull sits at one gripper opening: each corner moves by `offset`, m, in capsule.link axes. The opening goes
// from 0 (closed) to 1 (open).
struct HullOffset {
  double opening = 0.0;
  Eigen::Vector3d offset = Eigen::Vector3d::Zero();
};

// A part of the arm that the box and the other bodies bound.
struct Body {
  Capsule capsule;
  Role role = Role::kRigid;
  bool in_planes = true;  // false for a part that sits on the arm mount and cannot leave its place
  // Convex hull corners in capsule.link axes, inside the capsule; a side meets the lowest one. Empty: the capsule.
  PointRows hull = {};
  // The offset of the hull by rising opening, from 0 to 1, linear between two rows. Empty: the hull does not move.
  std::vector<HullOffset> hull_offsets = {};
};

// Calls visit(offset) with the offset of each row of hull_offsets of `body`, or with 0 for a hull that does not move.
template <typename Visit>
void for_each_hull_offset(const Body& body, Visit visit) {
  if (body.hull_offsets.empty()) visit(Eigen::Vector3d::Zero());
  for (const HullOffset& row : body.hull_offsets) visit(row.offset);
}

// A pair of capsule groups that keep the self-collision clearance. The indices point into SelfCollision::capsules.
struct SelfPair {
  std::string name;
  std::vector<int> a;
  std::vector<int> b;
  ParallelTest parallel = ParallelTest::kAngle;
  bool gripper = false;  // a pair of the gripper and an arm link: it keeps GuardParams::gripper_clearance
  std::optional<double> clearance = std::nullopt;  // m, the pair's own least clearance; none: SelfCollision::clearance
};

// The self-collision model: its own capsules, the checked pairs, and the least clearance.
struct SelfCollision {
  std::vector<Capsule> capsules;
  std::vector<SelfPair> pairs;
  double clearance = 0.0;  // m
};

// One arm: its chain, the bounded bodies, the self-collision model, and its base pose in the rig frame.
struct ArmModel {
  Chain chain;
  std::vector<Body> bodies;
  SelfCollision self;
  Eigen::Isometry3d base_pose = Eigen::Isometry3d::Identity();  // T_rig_base

  void validate() const {
    const auto check_capsule = [&](const Capsule& c) {
      require::index(c.link, chain.link_count(), "the link of capsule " + c.name);
      require::finite(c.a, "point a of capsule " + c.name);
      require::finite(c.b, "point b of capsule " + c.name);
      require::nonnegative(c.radius, "the radius of capsule " + c.name);
    };
    for (const Body& body : bodies) {
      check_capsule(body.capsule);
      check_hull(body);
    }
    for (const Capsule& c : self.capsules) check_capsule(c);
    const int n = static_cast<int>(self.capsules.size());
    for (const SelfPair& pair : self.pairs) {
      for (const auto* side : {&pair.a, &pair.b}) {
        if (side->empty()) throw std::invalid_argument("self pair " + pair.name + " has an empty side");
        for (int i : *side) require::index(i, n, "a capsule index of self pair " + pair.name);
      }
      if (!pair.clearance) continue;
      require::nonnegative(*pair.clearance, "the clearance of self pair " + pair.name);
      if (pair.gripper)
        throw std::invalid_argument("self pair " + pair.name + " is a gripper pair and has its own clearance");
    }
    require::nonnegative(self.clearance, "the self-collision clearance");
    require::rigid(base_pose.matrix(), "the base_pose");
  }

 private:
  // Each hull corner is finite and inside the capsule at each offset, so the capsule distance to a side is a lower
  // bound of the hull's. The capsule is convex, so it also holds a corner between two offsets.
  static void check_hull(const Body& body) {
    const Capsule& c = body.capsule;
    require::finite(body.hull, "the hull of body " + c.name);
    check_hull_offsets(body);
    for_each_hull_offset(body, [&](const Eigen::Vector3d& offset) {
      for (Eigen::Index k = 0; k < body.hull.rows(); ++k) {
        const Eigen::Vector3d corner = body.hull.row(k).transpose() + offset;
        if ((corner - closest_points_of_segments(corner, corner, c.a, c.b).second).norm() > c.radius)
          throw std::invalid_argument("a hull corner of body " + c.name + " is outside its capsule");
      }
    });
  }

  // The offsets of a hull are finite and their openings rise from 0 to 1.
  static void check_hull_offsets(const Body& body) {
    const std::vector<HullOffset>& rows = body.hull_offsets;
    const std::string what = "the hull offsets of body " + body.capsule.name;
    if (rows.empty()) return;
    if (body.hull.rows() == 0) throw std::invalid_argument(what + " move no hull");
    if (rows.size() < 2 || rows.front().opening != 0.0 || rows.back().opening != 1.0)
      throw std::invalid_argument(what + " do not go from opening 0 to opening 1");
    for (std::size_t i = 0; i < rows.size(); ++i) {
      require::finite(rows[i].offset, what);
      if (i > 0 && !(rows[i].opening > rows[i - 1].opening))
        throw std::invalid_argument(what + " do not rise in opening");
    }
  }
};

}  // namespace shared_kinematics
