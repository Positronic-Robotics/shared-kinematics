// Written by tests/gen_fr3_speed_limits.py from python/shared_kinematics/arms/fr3.json. Do not edit.
#pragma once

#include <Eigen/Core>

#include "shared_kinematics/speed_limits.hpp"

// libfranka 0.15.3 include/franka/rate_limiting.h computeUpper/LowerLimitsJointVelocity
inline shared_kinematics::JointSpeedLimits fr3_speed_limits() {
  return {(Eigen::VectorXd(7) << 2.62, 2.62, 2.62, 2.62, 5.26, 4.18, 5.26).finished(),
          {(Eigen::VectorXd(7) << 6.0, 2.585, 3.5, 4.0, 17.0, 5.5, 17.0).finished(),
           (Eigen::VectorXd(7) << 0.3, 0.2, 0.2, 0.3, 0.35, 0.35, 0.35).finished()},
          0.001,
          (Eigen::VectorXd(7) << -2.7501, -1.7918, -2.9065, -3.0481, -2.8101, 0.54092, -3.0196).finished(),
          (Eigen::VectorXd(7) << 2.7501, 1.7918, 2.9065, -0.1458, 2.8101, 4.5205, 3.0196).finished()};
}
