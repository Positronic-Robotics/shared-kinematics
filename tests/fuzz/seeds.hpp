// The seed corpus of the clip fuzz target: the box and two-arm cases of tests/test_guard.cpp, a rig box, and the
// edge modes of the target.
#pragma once

#include <string>
#include <utility>
#include <vector>

#include "clip_case.hpp"

namespace clip_fuzz {

// Joints that move the pad by `dx` in the base frame to first order, from q.
inline VectorXd move_pad(const VectorXd& q, const Vector3d& dx) {
  const shared_kinematics::Chain chain = fr3::chain();
  const auto f = chain.frames(q);
  const Vector3d p = f[fr3::kFlange] * fr3::kPadPoint;
  Eigen::Matrix<double, 3, 7> jacobian;
  for (int j = 0; j < 7; ++j) jacobian.col(j) = chain.point_velocity(f, fr3::kFlange, p, VectorXd::Unit(7, j));
  return q + jacobian.transpose() * (jacobian * jacobian.transpose()).ldlt().solve(dx);
}

inline Vector3d low_pad() { return fr3::chain().frames(fr3::low())[fr3::kFlange] * fr3::kPadPoint; }

// A side through `through` with inward normal `n`, a pad allowance of 0 and a margin of 5 mm.
inline PlaneSpec side(const Vector3d& n, const Vector3d& through) {
  const Vector3d u = n.normalized();
  return {std::acos(u.z()), std::atan2(u.y(), u.x()), -u.dot(through), 1, 0.0, -0.005};
}

inline Case far_case(const VectorXd& to) {
  Case c;
  c.q_from = fr3::low();
  c.target = kFar;
  c.values = to;
  return c;
}

inline Case boxed(Case c, std::vector<PlaneSpec> planes) {
  c.box = kPlanes;
  c.planes = std::move(planes);
  return c;
}

inline std::vector<std::pair<std::string, Case>> seed_cases() {
  const VectorXd low = fr3::low();
  const Vector3d pad = low_pad();
  std::vector<std::pair<std::string, Case>> out;
  VectorXd far(7);
  far << 1.0, -0.5, 0.8, -1.2, 0.6, 1.8, -1.0;
  out.emplace_back("self_only_far", far_case(far));
  out.emplace_back("wall_in_front", boxed(far_case(move_pad(low, Vector3d(0.14, 0, 0))),
                                          {side(Vector3d(-1, 0, 0), pad + Vector3d(0.08, 0, 0))}));
  out.emplace_back("start_below_the_desk", boxed(far_case(move_pad(low, Vector3d(0, 0, -0.05))),
                                                 {side(Vector3d(0, 0, 1), pad + Vector3d(0, 0, 0.02))}));
  out.emplace_back("slide_along_the_desk", boxed(far_case(move_pad(low, Vector3d(0, 0.10, -0.08))),
                                                 {side(Vector3d(0, 0, 1), pad - Vector3d(0, 0, 0.03))}));
  out.emplace_back("corner", boxed(far_case(move_pad(low, Vector3d(0.08, 0, -0.08))),
                                   {side(Vector3d(0, 0, 1), pad - Vector3d(0, 0, 0.03)),
                                    side(Vector3d(-1, 0, 0), pad + Vector3d(0.03, 0, 0))}));
  {
    Case c = far_case(move_pad(low, Vector3d(0.30, 0, 0)));
    OtherSpec arm;
    arm.swept = 1;
    arm.x = 1.4;
    arm.yaw = kPi;
    arm.q_a = low;
    arm.q_b = move_pad(low, Vector3d(0.10, 0, 0));
    c.others = {arm};
    out.emplace_back("other_arm_crosses", c);
  }
  {
    Case c = far_case(move_pad(low, Vector3d(0.10, 0.05, 0)));
    OtherSpec block;
    block.capsules = {{pad + Vector3d(0.12, -0.1, 0), pad + Vector3d(0.12, 0.1, 0), 0.02},
                      {pad + Vector3d(0.0, 0.0, 0.3), pad + Vector3d(0.0, 0.0, 0.3), 0.05}};
    c.others = {block};
    out.emplace_back("capsules_ahead", c);
  }
  {
    Case c = far_case(move_pad(low, Vector3d(0.0, 0.0, -0.3)));
    c.box = kRigBox;
    out.emplace_back("rig_box_down", c);
  }
  {
    Case c = far_case(low);
    c.target = kPastLimit;
    c.joint = 3;
    c.upper_side = 1;
    c.past_by = 0.1;
    out.emplace_back("past_a_joint_limit", c);
    c.tuned = 1;
    c.joint_limit_margin = 0.05;
    c.gripper_clearance = 0.02;
    c.approach_gain = 1.0;
    c.touch_speed = 0.02;
    out.emplace_back("tuned_past_a_joint_limit", c);
  }
  {
    Case c = far_case(VectorXd::Zero(7));
    c.target = kNear;
    c.values << 0.01, -0.02, 0.0, 0.03, 0.0, -0.01, 0.05;
    c.box = kRigBox;
    out.emplace_back("near_step_in_the_rig_box", c);
  }
  return out;
}

}  // namespace clip_fuzz
