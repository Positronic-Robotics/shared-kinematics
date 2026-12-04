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

// A part of the arm that the box and the other bodies bound.
struct Body {
  Capsule capsule;
  Role role = Role::kRigid;
  bool in_planes = true;  // false for a part that sits on the arm mount and cannot leave its place
};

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
    for (const Body& body : bodies) check_capsule(body.capsule);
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
};

}  // namespace shared_kinematics
