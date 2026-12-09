// The live-command IK of positronic-franka 0.12.7 (adb06f4), the reference of the ReachSolver parity tests.
// Copied from src/pose_ik.hpp, src/fr3_arm.hpp, src/self_collision.hpp and tests/fr3_flange.hpp of that commit
// (Apache License 2.0). The copy leaves out the parts that the parity tests do not call.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Eigenvalues>
#include <Eigen/Geometry>

#include "shared_kinematics/shared_kinematics.hpp"

namespace positronic_franka_0_12_7 {

namespace sk = shared_kinematics;

using Vector7d = Eigen::Matrix<double, 7, 1>;
using Matrix7d = Eigen::Matrix<double, 7, 7>;

// FR3 joint position limits (rad), as in the FR3 URDF that the robot reports.
constexpr std::array<double, 7> FR3_JOINT_LOWER_LIMITS = {
    -2.7437, -1.7837, -2.9007, -3.0421, -2.8065, 0.5445, -3.0159};
constexpr std::array<double, 7> FR3_JOINT_UPPER_LIMITS = {
    2.7437, 1.7837, 2.9007, -0.1518, 2.8065, 4.5169, 3.0159};

constexpr double IK_SELF_COLLISION_CLEARANCE = 0.09;

using Vector6d = Eigen::Matrix<double, 6, 1>;
using SpatialJacobian = Eigen::Matrix<double, 6, 7>;

// The live IK keeps joint 4 at or below -0.7 rad. From a straighter elbow, the IK pushes joint 4 into its
// limit and cannot fold the arm back to a lower target. The bound costs 0.5 cm of reach.
constexpr std::array<double, 7> IK_JOINT_UPPER_LIMITS = {
    2.7437, 1.7837, 2.9007, -0.7, 2.8065, 4.5169, 3.0159};

// The IK damps the move when the smallest singular value of the tool Jacobian is below this value.
// The rotation rows count 1 m per rad.
constexpr double IK_DAMPING_SINGULAR_VALUE = 0.1;
// Each joint moves at most this far from the measured joints per command, rad, so the answer stays on the
// current IK branch.
constexpr double IK_MAX_JOINT_STEP = 0.5;
// Joints that the move pulls towards along the null space of the tool Jacobian.
constexpr std::array<double, 7> IK_POSTURE_JOINTS = {0.0, -0.31, 0.0, -1.65, 0.0, 1.522, 0.0};
// Part of the null-space offset from IK_POSTURE_JOINTS that one command removes.
constexpr double IK_POSTURE_PULL_PER_COMMAND = 0.02;
// Below this clearance between two checked links, the IK pushes them apart. It is above
// IK_SELF_COLLISION_CLEARANCE, so the soft push holds the answer clear of the hard floor.
constexpr double IK_SELF_COLLISION_PUSH_CLEARANCE = 0.10;
// Within this distance above its floor at a side, the IK pushes a bounded part away from the side.
constexpr double IK_PLANE_PUSH_BAND = 0.01;

// The tool pose (4x4, base frame) and its zero Jacobian (6x7, linear rows first) at one q.
struct ToolKinematics {
  Eigen::Matrix4d pose;
  SpatialJacobian jacobian;
};

// Position error, then rotation error as an angle-axis vector in the base frame. J dq moves it.
inline Vector6d pose_error(const Eigen::Matrix4d& T_cur, const Eigen::Vector3d& t_tgt,
                           const Eigen::Matrix3d& R_tgt) {
  const Eigen::Matrix3d R_cur = T_cur.block<3, 3>(0, 0);
  const Eigen::AngleAxisd aa(R_cur.transpose() * R_tgt);
  Vector6d e;
  e << T_cur.block<3, 1>(0, 3) - t_tgt, -R_cur * (aa.angle() * aa.axis());
  return e;
}

// Where minimize_on_box holds each joint: free, at its lower or upper bound, or fixed by a zero-width box.
enum class BoxHold { kFree, kLower, kUpper, kFixed };
using BoxHolds = std::array<BoxHold, 7>;

// argmin 0.5 d^T H d + g^T d over the free joints, with every other joint held at its value in d.
inline Vector7d newton_point_on_free_joints(const Matrix7d& H, const Vector7d& g, const Vector7d& d,
                                            const BoxHolds& hold) {
  std::array<int, 7> free_index{};
  int n_free = 0;
  for (int i = 0; i < 7; ++i)
    if (hold[i] == BoxHold::kFree) free_index[n_free++] = i;
  Vector7d p = d;
  if (n_free == 0) return p;
  Eigen::MatrixXd H_ff(n_free, n_free);
  Eigen::VectorXd rhs(n_free);
  for (int a = 0; a < n_free; ++a) {
    const int i = free_index[a];
    rhs(a) = -g(i);
    for (int j = 0; j < 7; ++j)
      if (hold[j] != BoxHold::kFree) rhs(a) -= H(i, j) * d(j);
    for (int b = 0; b < n_free; ++b) H_ff(a, b) = H(i, free_index[b]);
  }
  const Eigen::VectorXd x = H_ff.llt().solve(rhs);
  for (int a = 0; a < n_free; ++a) p(free_index[a]) = x(a);
  return p;
}

// The free joint whose bound the move from d to p meets first, and the part of the move that reaches it.
struct FirstBound {
  int joint = -1;  // -1: the move stays inside the box
  double fraction = 1.0;
};

inline FirstBound first_bound_on_the_move(const Vector7d& d, const Vector7d& p, const Vector7d& lo,
                                          const Vector7d& hi, const BoxHolds& hold) {
  FirstBound first;
  for (int i = 0; i < 7; ++i) {
    if (hold[i] != BoxHold::kFree) continue;
    const double edge = p(i) < lo(i) ? lo(i) : p(i) > hi(i) ? hi(i) : p(i);
    if (edge == p(i)) continue;
    const double fraction = (edge - d(i)) / (p(i) - d(i));
    if (fraction < first.fraction) first = {i, fraction};
  }
  return first;
}

// The held joint whose move into the box lowers the cost most, or -1 when no move does.
inline int joint_to_release(const Vector7d& grad, const BoxHolds& hold) {
  int release = -1;
  double strongest = 1e-12;
  for (int i = 0; i < 7; ++i) {
    const double pull = hold[i] == BoxHold::kLower ? -grad(i) : hold[i] == BoxHold::kUpper ? grad(i) : 0.0;
    if (pull > strongest) {
      strongest = pull;
      release = i;
    }
  }
  return release;
}

// argmin 0.5 d^T H d + g^T d subject to lo <= d <= hi, by a primal active set.
// H must be positive definite, and lo <= 0 <= hi, so that d = 0 is a feasible start.
inline Vector7d minimize_on_box(const Matrix7d& H, const Vector7d& g, const Vector7d& lo, const Vector7d& hi) {
  BoxHolds hold{};
  Vector7d d = Vector7d::Zero();
  for (int i = 0; i < 7; ++i)
    if (lo(i) >= hi(i)) {
      hold[i] = BoxHold::kFixed;
      d(i) = lo(i);
    }
  // Each pass either holds a joint at a bound or frees one, so a few passes per joint are enough.
  for (int pass = 0; pass < 64; ++pass) {
    const Vector7d p = newton_point_on_free_joints(H, g, d, hold);
    const FirstBound first = first_bound_on_the_move(d, p, lo, hi, hold);
    if (first.joint >= 0) {
      d += first.fraction * (p - d);
      const bool at_lower = p(first.joint) < lo(first.joint);
      d(first.joint) = at_lower ? lo(first.joint) : hi(first.joint);
      hold[first.joint] = at_lower ? BoxHold::kLower : BoxHold::kUpper;
      continue;
    }
    d = p;
    const int release = joint_to_release(H * d + g, hold);
    if (release < 0) return d;
    hold[release] = BoxHold::kFree;
  }
  return d;
}

// The IK pushes self pair `k` of `guard` apart below this clearance: 1 cm above its limit for a gripper pair or a pair
// with its own clearance, and IK_SELF_COLLISION_PUSH_CLEARANCE for any other pair.
inline double self_pair_push_clearance(const sk::Guard& guard, std::size_t k) {
  const sk::SelfPair& pair = guard.model().self.pairs[k];
  if (!pair.gripper && !pair.clearance) return IK_SELF_COLLISION_PUSH_CLEARANCE;
  return guard.self_pair_limit(static_cast<int>(k)) + (IK_SELF_COLLISION_PUSH_CLEARANCE - IK_SELF_COLLISION_CLEARANCE);
}

// Joints that put the tool as close as the bounds allow to `target_pose_wxyz` (tx, ty, tz, qw, qx, qy, qz).
// Each joint stays within the FR3 limits and within `max_step` of q0; near a singularity the move q - q0 is damped.
// The solve pushes the self pairs and the bounded parts of `guard` away from their floors. Then the move from q0, or
// from its nearest point within the FR3 limits, stops at the clip of `guard`.
template <typename Kinematics>
Vector7d solve_pose_ik(const Kinematics& kinematics, const Eigen::Ref<const Vector7d>& target_pose_wxyz,
                       const Eigen::Ref<const Vector7d>& q0, double max_step, const sk::Guard& guard) {
  constexpr int kMaxIterations = 60;
  constexpr double kStepTolerance = 1e-9;  // rad
  // Keeps each Gauss-Newton step finite at an exact singularity; it vanishes at the fixed point.
  constexpr double kLevenberg = 1e-4;

  const Eigen::Vector3d t_tgt = target_pose_wxyz.head<3>();
  const Eigen::Matrix3d R_tgt =
      Eigen::Quaterniond(target_pose_wxyz(3), target_pose_wxyz(4), target_pose_wxyz(5), target_pose_wxyz(6))
          .normalized()
          .toRotationMatrix();

  // Eigenvalues of J^T J ascend: the first is the null space, the second is s_min squared.
  const SpatialJacobian J0 = kinematics(Vector7d(q0)).jacobian;
  const Eigen::SelfAdjointEigenSolver<Matrix7d> eig(J0.transpose() * J0);
  const double s_min = std::sqrt(std::max(0.0, eig.eigenvalues()(1)));
  const Vector7d null_direction = eig.eigenvectors().col(0);
  // Chiaverini's law; mu_max = S0 / sqrt(2) keeps the weak-direction gain s / (s^2 + mu^2) at or below 1 / S0.
  const double S0 = IK_DAMPING_SINGULAR_VALUE;
  const double mu_sq = s_min < S0 ? 0.5 * S0 * S0 * (1.0 - (s_min / S0) * (s_min / S0)) : 0.0;

  const Vector7d posture = Eigen::Map<const Vector7d>(IK_POSTURE_JOINTS.data());
  const double posture_target = -IK_POSTURE_PULL_PER_COMMAND * null_direction.dot(q0 - posture);
  constexpr double kPostureWeight = 0.1;
  const double w_sq = kPostureWeight * kPostureWeight;
  // 1 cm inside IK_SELF_COLLISION_PUSH_CLEARANCE costs as much as 20 cm of tool error.
  constexpr double kCollisionWeight = 20.0;
  constexpr double kCollisionWeightSq = kCollisionWeight * kCollisionWeight;

  Vector7d lower, upper;
  for (int i = 0; i < 7; ++i) {
    // The step term goes first: std::max and std::min return their first argument when the other is NaN.
    lower(i) = std::max(q0(i) - max_step, FR3_JOINT_LOWER_LIMITS[i]);
    upper(i) = std::min(q0(i) + max_step, FR3_JOINT_UPPER_LIMITS[i]);
    // A joint above its IK bound moves back towards it by up to max_step per command.
    upper(i) = std::min(upper(i), std::max(IK_JOINT_UPPER_LIMITS[i], lower(i)));
  }
  // minimize_on_box needs a box that holds a point. NaN fails the comparison too.
  if (!(lower.array() <= upper.array()).all())
    throw std::invalid_argument("no joints are within max_step of q0 and inside the FR3 limits");
  const Vector7d start = q0.cwiseMax(lower).cwiseMin(upper);

  // One push term: how far a check is inside its push band (negative) and its gradient in the joints.
  struct Push {
    double inside;
    Vector7d gradient;
  };
  // One iterate: its kinematics, its push terms, and the cost that the Gauss-Newton step models.
  struct Iterate {
    Vector7d q;
    ToolKinematics k;
    Vector6d e;
    std::vector<Push> pushes;
    double posture_residual;
    double cost;
  };
  const auto pushes_at = [&](const Vector7d& q) {
    const sk::Distances rows = guard.distances(q);
    std::vector<Push> pushes;
    for (std::size_t k = 0; k < rows.pairs.size(); ++k) {
      const double push = self_pair_push_clearance(guard, k);
      if (rows.pairs[k].clearance < push) pushes.push_back({rows.pairs[k].clearance - push, rows.pairs[k].gradient});
    }
    for (const sk::PlaneDistance& plane : rows.planes)
      if (plane.distance < plane.floor + IK_PLANE_PUSH_BAND)
        pushes.push_back({plane.distance - plane.floor - IK_PLANE_PUSH_BAND, plane.gradient});
    return pushes;
  };
  const auto iterate_at = [&](const Vector7d& q) {
    Iterate x{q, kinematics(q), Vector6d::Zero(), pushes_at(q), 0.0, 0.0};
    x.e = pose_error(x.k.pose, t_tgt, R_tgt);
    x.posture_residual = null_direction.dot(q - q0) - posture_target;
    x.cost = 0.5 * (x.e.squaredNorm() + mu_sq * (q - q0).squaredNorm() +
                    w_sq * x.posture_residual * x.posture_residual);
    for (const Push& push : x.pushes) x.cost += 0.5 * kCollisionWeightSq * push.inside * push.inside;
    return x;
  };
  // A backtracking step lowers the cost by at least kSufficientDecrease of the slope's prediction, in at most
  // kLineSearchSteps trials.
  constexpr int kLineSearchSteps = 10;
  constexpr double kSufficientDecrease = 1e-4;
  struct Descent {
    Vector7d q;
    bool settled;
  };
  // Gauss-Newton from the start. With `backtrack`, each step is halved until the cost falls enough.
  const auto descend = [&](bool backtrack) {
    Iterate at = iterate_at(start);
    for (int it = 0; it < kMaxIterations; ++it) {
      const SpatialJacobian& J = at.k.jacobian;
      Matrix7d H = J.transpose() * J + (mu_sq + kLevenberg) * Matrix7d::Identity() +
                   w_sq * null_direction * null_direction.transpose();
      Vector7d g = J.transpose() * at.e + mu_sq * (at.q - q0) + w_sq * at.posture_residual * null_direction;
      for (const Push& push : at.pushes) {
        H += kCollisionWeightSq * push.gradient * push.gradient.transpose();
        g += kCollisionWeightSq * push.inside * push.gradient;
      }
      const Vector7d d = minimize_on_box(H, g, lower - at.q, upper - at.q);
      if (d.norm() < kStepTolerance) return Descent{(at.q + d).cwiseMax(lower).cwiseMin(upper), true};
      double part = 1.0;
      Iterate next = iterate_at((at.q + d).cwiseMax(lower).cwiseMin(upper));
      const auto too_high = [&] { return backtrack && next.cost > at.cost + kSufficientDecrease * part * g.dot(d); };
      for (int ls = 1; ls < kLineSearchSteps && too_high(); ++ls) {
        part *= 0.5;
        next = iterate_at((at.q + part * d).cwiseMax(lower).cwiseMin(upper));
      }
      if (too_high()) return Descent{at.q, true};  // no step lowers the cost
      at = next;
    }
    return Descent{at.q, false};
  };
  // Full steps can overshoot the push and cycle without settling; the backtracking descent then gives the answer.
  Descent answer = descend(false);
  if (!answer.settled) answer = descend(true);
  return guard.clip(start, answer.q).q;
}

// The FR3 flange (link8, the robot's kFlange) and the zero Jacobian there, from Franka's modified DH parameters.
inline ToolKinematics fr3_flange(const Vector7d& q) {
  constexpr double kPi = 3.14159265358979323846;
  const std::array<double, 8> a = {0, 0, 0, 0.0825, -0.0825, 0, 0.088, 0};
  const std::array<double, 8> d = {0.333, 0, 0.316, 0, 0.384, 0, 0, 0.107};
  const std::array<double, 8> alpha = {0, -kPi / 2, kPi / 2, kPi / 2, -kPi / 2, kPi / 2, kPi / 2, 0};
  Eigen::Isometry3d T = Eigen::Isometry3d::Identity();
  std::array<Eigen::Vector3d, 7> axis, origin;
  for (int i = 0; i < 8; ++i) {
    T = T * Eigen::AngleAxisd(alpha[i], Eigen::Vector3d::UnitX()) * Eigen::Translation3d(a[i], 0, 0) *
        Eigen::AngleAxisd(i < 7 ? q(i) : 0.0, Eigen::Vector3d::UnitZ()) * Eigen::Translation3d(0, 0, d[i]);
    if (i < 7) {
      axis[i] = T.linear().col(2);
      origin[i] = T.translation();
    }
  }
  ToolKinematics k{T.matrix(), SpatialJacobian::Zero()};
  for (int i = 0; i < 7; ++i) {
    k.jacobian.block<3, 1>(0, i) = axis[i].cross(T.translation() - origin[i]);
    k.jacobian.block<3, 1>(3, i) = axis[i];
  }
  return k;
}

// The pose of T as (tx, ty, tz, qw, qx, qy, qz).
inline Vector7d pose_wxyz(const Eigen::Matrix4d& T) {
  const Eigen::Quaterniond quat(Eigen::Matrix3d(T.block<3, 3>(0, 0)));
  Vector7d pose;
  pose << T.block<3, 1>(0, 3), quat.w(), quat.x(), quat.y(), quat.z();
  return pose;
}

}  // namespace positronic_franka_0_12_7
